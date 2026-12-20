#pragma once

#include <algorithm>
#include <cmath>
#include <execution>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <thread>

#include "sycl_points/algorithms/common/filter_by_flags.hpp"
#include "sycl_points/algorithms/common/transform.hpp"
#include "sycl_points/algorithms/knn/knn.hpp"
#include "sycl_points/algorithms/knn/result.hpp"
#include "sycl_points/points/point_cloud.hpp"
#include "sycl_points/utils/eigen_utils.hpp"

namespace sycl_points {

namespace algorithms {

namespace knn {

namespace {

// Node structure for KD-Tree (ignoring w component)
//
// Two roles share this struct:
//   - Internal node: `pt`/`idx` hold the split point, `left`/`right` are child node
//     indices, `axis` is the split axis.
//   - Leaf descriptor (is_leaf == 1): holds no point of its own. `left` is the start
//     index of a contiguous block of leaf-point nodes, `right` is the number of points
//     in that block, and `idx` is -1 so remove_nodes_by_flags() skips the descriptor.
//     The leaf-point nodes themselves are plain entries (valid `pt`/`idx`) that are only
//     ever read by scanning the block, never reached via child pointers.
struct FlatKDNode {
    PointType pt;
    int32_t idx;         // Point index (internal/leaf-point), or -1 for a leaf descriptor
    int32_t left = -1;   // Internal: left child; leaf descriptor: leaf block start index
    int32_t right = -1;  // Internal: right child; leaf descriptor: leaf block point count
    uint8_t axis;        // Split axis (0=x, 1=y, 2=z) - unused for leaf nodes
    uint8_t is_leaf;     // 1 if leaf descriptor, 0 if internal node
    uint8_t valid = 1;   // 0 is removed node, 1 is valid
    uint8_t pad;         // Padding for alignment (1 bytes)

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};  // Total: 32 bytes

// Data structure for non-recursive KD-tree construction
struct BuildTask {
    uint32_t nodeIdx;   // Node index in the tree
    uint32_t startIdx;  // global indices start index
    uint32_t endIdx;    // global indices end index
    BuildTask(uint32_t node, uint32_t start, uint32_t end) : nodeIdx(node), startIdx(start), endIdx(end) {}
};

// Stack to track nodes that need to be explored
struct NodeEntry {
    int32_t nodeIdx;  // node index
    float dist_sq;    // squared distance to splitting plane
};

// Compact host-side point record for contiguous KD-tree construction
struct BuildPoint {
    float coords[3];
    uint32_t idx;
};

inline bool is_identity_transform(const TransformMatrix& transT) {
    return transT == TransformMatrix::Identity();
}

SYCL_EXTERNAL inline void extract_query_xyz(const PointType& p, float& qx, float& qy, float& qz) {
    qx = p[0];
    qy = p[1];
    qz = p[2];
}

// Note: eigen_utils::to_sycl_vec(Matrix4f) stores rows in vecs[0..3].
SYCL_EXTERNAL inline void transform_query_xyz(const PointType& p, const std::array<sycl::float4, 4>& trans_vec,
                                              float& qx, float& qy, float& qz) {
    const float px = p[0];
    const float py = p[1];
    const float pz = p[2];
    const float pw = p[3];
    const auto& r0 = trans_vec[0];
    const auto& r1 = trans_vec[1];
    const auto& r2 = trans_vec[2];
    qx = sycl::fma(r0.x(), px, sycl::fma(r0.y(), py, sycl::fma(r0.z(), pz, r0.w() * pw)));
    qy = sycl::fma(r1.x(), px, sycl::fma(r1.y(), py, sycl::fma(r1.z(), pz, r1.w() * pw)));
    qz = sycl::fma(r2.x(), px, sycl::fma(r2.y(), py, sycl::fma(r2.z(), pz, r2.w() * pw)));
}

// Helper function to compute the exact FlatKDNode count produced by median-split construction in O(log n)
inline size_t count_kd_nodes(size_t n, size_t leaf_threshold) {
    if (n == 0) return 0;
    const size_t L = std::max<size_t>(1, leaf_threshold);
    size_t s = n;
    size_t c0 = 1;
    size_t c1 = 0;
    size_t total = 0;

    while (c0 > 0 || c1 > 0) {
        if (c0 > 0 && s <= L) {
            total += c0 * (1 + s);
            c0 = 0;
        }
        if (c1 > 0 && s + 1 <= L) {
            total += c1 * (1 + s + 1);
            c1 = 0;
        }
        if (c0 == 0 && c1 == 0) break;

        size_t next_s = 0;
        size_t next_c0 = 0;
        size_t next_c1 = 0;
        auto add_size = [&](size_t sz, size_t cnt) {
            if (sz == 0 || cnt == 0) return;
            if (next_c0 == 0 && next_c1 == 0) {
                next_s = sz;
                next_c0 = cnt;
            } else if (sz == next_s) {
                next_c0 += cnt;
            } else if (sz == next_s + 1) {
                next_c1 += cnt;
            } else if (sz + 1 == next_s) {
                next_c1 = next_c0;
                next_c0 = cnt;
                next_s = sz;
            } else {
                throw std::logic_error("[KDTree::count_kd_nodes] unexpected subtree size invariant violation.");
            }
        };

        if (c0 > 0) {
            total += c0;
            const size_t left = s / 2;
            const size_t right = s - 1 - left;
            add_size(left, c0);
            add_size(right, c0);
        }
        if (c1 > 0) {
            total += c1;
            const size_t s1 = s + 1;
            const size_t left = s1 / 2;
            const size_t right = s1 - 1 - left;
            add_size(left, c1);
            add_size(right, c1);
        }

        s = next_s;
        c0 = next_c0;
        c1 = next_c1;
    }
    return total;
}

// Helper function to find best split axis based on range (contiguous BuildPoint buffer)
inline uint8_t find_axis_range(const BuildPoint* points, uint32_t start, uint32_t end) {
    const int64_t size = static_cast<int64_t>(end) - static_cast<int64_t>(start) + 1;
    if (size <= 1) return 0;

    float min_x = std::numeric_limits<float>::max();
    float min_y = std::numeric_limits<float>::max();
    float min_z = std::numeric_limits<float>::max();
    float max_x = std::numeric_limits<float>::lowest();
    float max_y = std::numeric_limits<float>::lowest();
    float max_z = std::numeric_limits<float>::lowest();

    const size_t step = static_cast<size_t>(std::max(size / 100, static_cast<int64_t>(1)));
    for (size_t i = start; i <= end; i += step) {
        const auto& bp = points[i];
        min_x = std::min(min_x, bp.coords[0]);
        max_x = std::max(max_x, bp.coords[0]);
        min_y = std::min(min_y, bp.coords[1]);
        max_y = std::max(max_y, bp.coords[1]);
        min_z = std::min(min_z, bp.coords[2]);
        max_z = std::max(max_z, bp.coords[2]);
    }

    const float rx = max_x - min_x;
    const float ry = max_y - min_y;
    const float rz = max_z - min_z;
    if (rx >= ry && rx >= rz) return 0;
    if (ry >= rx && ry >= rz) return 1;
    return 2;
}

inline void build_subtree_iterative(BuildPoint* build_points, FlatKDNode* tree_ptr, uint32_t node_offset,
                                    uint32_t start, uint32_t end, size_t leaf_threshold) {
    std::vector<BuildTask> taskStack;
    taskStack.reserve(std::min<size_t>(static_cast<size_t>(end - start + 1), 1024));
    taskStack.emplace_back(node_offset, start, end);

    uint32_t nextNodeIdx = node_offset + 1;

    while (!taskStack.empty()) {
        const BuildTask task = taskStack.back();
        taskStack.pop_back();

        const auto nodeIdx = task.nodeIdx;
        const auto startIdx = task.startIdx;
        const auto endIdx = task.endIdx;
        const auto indices_size = endIdx - startIdx + 1;

        if (startIdx > endIdx || indices_size == 0) continue;

        auto& node = tree_ptr[nodeIdx];

        if (indices_size <= leaf_threshold) {
            const uint32_t leafStart = nextNodeIdx;
            nextNodeIdx += static_cast<uint32_t>(indices_size);

            for (size_t i = 0; i < indices_size; ++i) {
                const auto& bp = build_points[startIdx + i];
                auto& member = tree_ptr[leafStart + i];

                member.pt = PointType(bp.coords[0], bp.coords[1], bp.coords[2], 1.0f);
                member.idx = static_cast<int32_t>(bp.idx);
                member.is_leaf = 1;
                member.axis = 0;
                member.left = -1;
                member.right = -1;
                member.valid = 1;
                member.pad = 0;
            }

            // Leaf descriptor (holds no point of its own).
            node.pt = PointType(0.0f, 0.0f, 0.0f, 0.0f);
            node.is_leaf = 1;
            node.valid = 1;
            node.idx = -1;  // sentinel so remove_nodes_by_flags() skips the descriptor
            node.axis = 0;
            node.left = static_cast<int32_t>(leafStart);      // leaf block start index
            node.right = static_cast<int32_t>(indices_size);  // leaf block point count
            node.pad = 0;
            continue;
        }

        const auto axis = find_axis_range(build_points, startIdx, endIdx);
        const uint32_t medianIdx = startIdx + indices_size / 2;
        std::nth_element(build_points + startIdx, build_points + medianIdx, build_points + endIdx + 1,
                         [axis](const BuildPoint& a, const BuildPoint& b) { return a.coords[axis] < b.coords[axis]; });

        const auto& median_bp = build_points[medianIdx];

        node.pt = PointType(median_bp.coords[0], median_bp.coords[1], median_bp.coords[2], 1.0f);
        node.idx = static_cast<int32_t>(median_bp.idx);
        node.axis = axis;
        node.is_leaf = 0;
        node.valid = 1;
        node.left = -1;
        node.right = -1;
        node.pad = 0;

        if (startIdx < medianIdx) {
            const auto leftNodeIdx = nextNodeIdx++;
            node.left = static_cast<int32_t>(leftNodeIdx);
            taskStack.emplace_back(leftNodeIdx, startIdx, medianIdx - 1);
        }

        if (medianIdx < endIdx) {
            const auto rightNodeIdx = nextNodeIdx++;
            node.right = static_cast<int32_t>(rightNodeIdx);
            taskStack.emplace_back(rightNodeIdx, medianIdx + 1, endIdx);
        }
    }
}

inline void build_subtree_fork_join(BuildPoint* build_points, FlatKDNode* tree_ptr, uint32_t node_offset,
                                    uint32_t startIdx, uint32_t endIdx, size_t leaf_threshold, int remaining_depth) {
    if (startIdx > endIdx) return;
    const uint32_t indices_size = endIdx - startIdx + 1;
    if (remaining_depth <= 0 || indices_size <= leaf_threshold) {
        build_subtree_iterative(build_points, tree_ptr, node_offset, startIdx, endIdx, leaf_threshold);
        return;
    }

    auto& node = tree_ptr[node_offset];
    const auto axis = find_axis_range(build_points, startIdx, endIdx);
    const uint32_t medianIdx = startIdx + indices_size / 2;
    std::nth_element(build_points + startIdx, build_points + medianIdx, build_points + endIdx + 1,
                     [axis](const BuildPoint& a, const BuildPoint& b) { return a.coords[axis] < b.coords[axis]; });

    const auto& median_bp = build_points[medianIdx];
    node.pt = PointType(median_bp.coords[0], median_bp.coords[1], median_bp.coords[2], 1.0f);
    node.idx = static_cast<int32_t>(median_bp.idx);
    node.axis = axis;
    node.is_leaf = 0;
    node.valid = 1;
    node.pad = 0;

    const bool has_left = (startIdx < medianIdx);
    const bool has_right = (medianIdx < endIdx);
    const uint32_t left_size = has_left ? (medianIdx - startIdx) : 0;
    const uint32_t left_nodes = has_left ? static_cast<uint32_t>(count_kd_nodes(left_size, leaf_threshold)) : 0;

    const uint32_t left_offset = node_offset + 1;
    const uint32_t right_offset = left_offset + left_nodes;
    node.left = has_left ? static_cast<int32_t>(left_offset) : -1;
    node.right = has_right ? static_cast<int32_t>(right_offset) : -1;

    if (has_left && has_right) {
        std::thread left_thread([&]() {
            build_subtree_fork_join(build_points, tree_ptr, left_offset, startIdx, medianIdx - 1, leaf_threshold,
                                    remaining_depth - 1);
        });
        try {
            build_subtree_fork_join(build_points, tree_ptr, right_offset, medianIdx + 1, endIdx, leaf_threshold,
                                    remaining_depth - 1);
        } catch (...) {
            left_thread.join();
            throw;
        }
        left_thread.join();
    } else if (has_left) {
        build_subtree_fork_join(build_points, tree_ptr, left_offset, startIdx, medianIdx - 1, leaf_threshold,
                                remaining_depth - 1);
    } else if (has_right) {
        build_subtree_fork_join(build_points, tree_ptr, right_offset, medianIdx + 1, endIdx, leaf_threshold,
                                remaining_depth - 1);
    }
}

// Helper function to find best split axis based on range
template <typename ALLOCATOR>
inline uint8_t find_axis_range(const std::vector<PointType, ALLOCATOR>& points, const std::vector<uint32_t>& indices,
                               uint32_t start, uint32_t end) {
    const int64_t size = end - start + 1;
    if (size <= 1) return 0;

    // Find approximate min/max for each axis
    sycl::float3 min_vals = {std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
                             std::numeric_limits<float>::max()};
    sycl::float3 max_vals = {std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest(),
                             std::numeric_limits<float>::lowest()};

    const size_t step = static_cast<size_t>(std::max(size / 100, (int64_t)1));
    for (size_t i = start; i <= end; i += step) {
        const auto idx = indices[i];
#pragma unroll 3
        for (size_t axis = 0; axis < 3; ++axis) {
            min_vals[axis] = std::min(min_vals[axis], points[idx](axis));
            max_vals[axis] = std::max(max_vals[axis], points[idx](axis));
        }
    }

    // Find the axis with largest range
    const sycl::float3 ranges = max_vals - min_vals;

    // Return the axis with the largest range
    if (ranges[0] >= ranges[1] && ranges[0] >= ranges[2]) return 0;
    if (ranges[1] >= ranges[0] && ranges[1] >= ranges[2]) return 1;
    return 2;
}

// Helper function to find best split axis based on variance
template <typename ALLOCATOR>
inline uint8_t find_axis_variance(const std::vector<PointType, ALLOCATOR>& points, const std::vector<uint32_t>& indices,
                                  uint32_t start, uint32_t end) {
    const int64_t size = end - start + 1;
    if (size <= 1) return 0;

    // Find approximate min/max for each axis
    PointType sum = PointType::Zero();
    PointType sum_sq = PointType::Zero();

    const size_t step = static_cast<size_t>(std::max(size / 100, (int64_t)1));
    for (size_t i = start; i <= end; i += step) {
        const PointType& pt = points[indices[i]];
        sum += pt;
        sum_sq += pt.cwiseProduct(pt);
    }

    const PointType variance = (sum_sq - (sum / sum.w()).cwiseProduct(sum));

    // Return the axis with the largest variance
    if (variance[0] >= variance[1] && variance[0] >= variance[2]) return 0;
    if (variance[1] >= variance[0] && variance[1] >= variance[2]) return 1;
    return 2;
}

inline void insert_to_bestK_fast(NodeEntry* bestK, float dist_sq, int32_t nodeIdx, size_t k, size_t found_num) {
    size_t insert_pos = std::min(found_num, k - 1);
    while (insert_pos > 0 && dist_sq < bestK[insert_pos - 1].dist_sq) {
        bestK[insert_pos] = bestK[insert_pos - 1];
        --insert_pos;
    }
    bestK[insert_pos] = {nodeIdx, dist_sq};
}

template <size_t MAX_K>
void insert_to_bestK(NodeEntry* bestK, float dist_sq, int32_t nodeIdx, size_t k, size_t found_num) {
    if constexpr (MAX_K == 1) {
        bestK[0].nodeIdx = dist_sq < bestK[0].dist_sq ? nodeIdx : bestK[0].nodeIdx;
        bestK[0].dist_sq = dist_sq < bestK[0].dist_sq ? dist_sq : bestK[0].dist_sq;
        return;
    }

    if (dist_sq >= bestK[k - 1].dist_sq) return;

    size_t insert_pos = std::min(found_num - 1, k - 1);
    while (insert_pos > 0 && dist_sq < bestK[insert_pos - 1].dist_sq) {
        bestK[insert_pos].nodeIdx = bestK[insert_pos - 1].nodeIdx;
        bestK[insert_pos].dist_sq = bestK[insert_pos - 1].dist_sq;
        --insert_pos;
    }
    bestK[insert_pos].nodeIdx = nodeIdx;
    bestK[insert_pos].dist_sq = dist_sq;
}

}  // namespace

/// @brief KDTree with SYCL implementation
class KDTree : public KNNBase {
private:
    using FlatKDNodeVector = shared_vector<FlatKDNode>;
    std::shared_ptr<FlatKDNodeVector> tree_;

public:
    using Ptr = std::shared_ptr<KDTree>;
    sycl_utils::DeviceQueue queue;

    /// @brief Constructor
    /// @param q SYCL queue
    KDTree(const sycl_utils::DeviceQueue& q) : queue(q) {
        tree_ = std::make_shared<FlatKDNodeVector>(0, *this->queue.ptr);
    }

    /// @brief Destructor
    ~KDTree() {}

    /// @brief Build KDTree
    /// @param q SYCL queue
    /// @param points Point Container
    /// @param leaf_threshold The maximum number of points in a leaf node.
    /// @return KDTree shared_ptr
    static KDTree::Ptr build(const sycl_utils::DeviceQueue& q, const PointContainerShared& points,
                             size_t leaf_threshold = 16) {
        return KDTree::build_impl(q, points, leaf_threshold);
    }

    /// @brief Build KDTree
    /// @param q SYCL queue
    /// @param cloud Point Cloud
    /// @param leaf_threshold The maximum number of points in a leaf node.
    /// @return KDTree shared_ptr
    static KDTree::Ptr build(const sycl_utils::DeviceQueue& q, const PointCloudShared& cloud,
                             size_t leaf_threshold = 16) {
        return KDTree::build_impl(q, *cloud.points, leaf_threshold);
    }

    /// @brief async kNN search
    /// @tparam MAX_K maximum of k
    /// @tparam MAX_DEPTH maximum of search depth
    /// @param queries query points
    /// @param query_size query num
    /// @param k number of nearest neighbors to search
    /// @param result Search result
    /// @param depends depends sycl events
    /// @return knn search event
    template <size_t MAX_K = 20, size_t MAX_DEPTH = 32>
    sycl_utils::events knn_search_async(const PointType* queries, const size_t query_size, const size_t k,
                                        KNNResult& result,
                                        const std::vector<sycl::event>& depends = std::vector<sycl::event>(),
                                        const TransformMatrix& transT = TransformMatrix::Identity()) const {
        return knn_search_async_impl<MAX_K, MAX_DEPTH>(queries, query_size, k, result, depends, transT);
    }

    /// @brief async kNN search
    /// @param queries query points
    /// @param k number of nearest neighbors to search
    /// @param result Search result
    /// @param depends depends sycl events
    /// @return knn search event
    sycl_utils::events knn_search_async(const PointCloudShared& queries, const size_t k, KNNResult& result,
                                        const std::vector<sycl::event>& depends = std::vector<sycl::event>(),
                                        const TransformMatrix& transT = TransformMatrix::Identity()) const override {
        constexpr size_t MAX_DEPTH = 20;
        if (k == 1) {
            return knn_search_async<1, MAX_DEPTH>(queries.points_ptr(), queries.size(), k, result, depends, transT);
        } else if (k <= 10) {
            return knn_search_async<10, MAX_DEPTH>(queries.points_ptr(), queries.size(), k, result, depends, transT);
        } else if (k <= 20) {
            return knn_search_async<20, MAX_DEPTH>(queries.points_ptr(), queries.size(), k, result, depends, transT);
        } else if (k <= 30) {
            return knn_search_async<30, MAX_DEPTH>(queries.points_ptr(), queries.size(), k, result, depends, transT);
        } else if (k <= 40) {
            return knn_search_async<40, MAX_DEPTH>(queries.points_ptr(), queries.size(), k, result, depends, transT);
        } else if (k <= 50) {
            return knn_search_async<50, MAX_DEPTH>(queries.points_ptr(), queries.size(), k, result, depends, transT);
        } else if (k <= 100) {
            return knn_search_async<100, MAX_DEPTH>(queries.points_ptr(), queries.size(), k, result, depends, transT);
        } else {
            throw std::runtime_error("[KDTree::knn_search_async] `k` is too large. not support.");
        }
    }

    /// @brief async radius search
    /// @tparam MAX_K maximum of k
    /// @tparam MAX_DEPTH maximum of search depth
    /// @param queries query points
    /// @param query_size query num
    /// @param max_k maximum number of neighbors to search
    /// @param radius search radius
    /// @param result Search result
    /// @param depends depends sycl events
    /// @return radius search event
    template <size_t MAX_K = 20, size_t MAX_DEPTH = 32>
    sycl_utils::events radius_search_async(const PointType* queries, const size_t query_size, const size_t max_k,
                                           const float radius, KNNResult& result,
                                           const std::vector<sycl::event>& depends = std::vector<sycl::event>(),
                                           const TransformMatrix& transT = TransformMatrix::Identity()) const {
        return radius_search_async_impl<MAX_K, MAX_DEPTH>(queries, query_size, max_k, radius, result, depends, transT);
    }

    /// @brief async radius search
    /// @param queries query points
    /// @param max_k maximum number of neighbors to search
    /// @param radius search radius
    /// @param result Search result
    /// @param depends depends sycl events
    /// @return radius search event
    sycl_utils::events radius_search_async(const PointCloudShared& queries, const size_t max_k, const float radius,
                                           KNNResult& result,
                                           const std::vector<sycl::event>& depends = std::vector<sycl::event>(),
                                           const TransformMatrix& transT = TransformMatrix::Identity()) const {
        constexpr size_t MAX_DEPTH = 20;
        if (max_k == 1) {
            return radius_search_async<1, MAX_DEPTH>(queries.points_ptr(), queries.size(), max_k, radius, result,
                                                     depends, transT);
        } else if (max_k <= 10) {
            return radius_search_async<10, MAX_DEPTH>(queries.points_ptr(), queries.size(), max_k, radius, result,
                                                      depends, transT);
        } else if (max_k <= 20) {
            return radius_search_async<20, MAX_DEPTH>(queries.points_ptr(), queries.size(), max_k, radius, result,
                                                      depends, transT);
        } else if (max_k <= 30) {
            return radius_search_async<30, MAX_DEPTH>(queries.points_ptr(), queries.size(), max_k, radius, result,
                                                      depends, transT);
        } else if (max_k <= 40) {
            return radius_search_async<40, MAX_DEPTH>(queries.points_ptr(), queries.size(), max_k, radius, result,
                                                      depends, transT);
        } else if (max_k <= 50) {
            return radius_search_async<50, MAX_DEPTH>(queries.points_ptr(), queries.size(), max_k, radius, result,
                                                      depends, transT);
        } else if (max_k <= 100) {
            return radius_search_async<100, MAX_DEPTH>(queries.points_ptr(), queries.size(), max_k, radius, result,
                                                       depends, transT);
        } else {
            throw std::runtime_error("[KDTree::radius_search_async] `max_k` is too large. not support.");
        }
    }

    using KNNBase::nearest_neighbor_search;

    /// @brief async nearest neighbor search with optional distance bound
    /// @param queries query points
    /// @param result Search result
    /// @param depends depends sycl events
    /// @param transT Transform matrix applied to query points
    /// @param max_distance Optional maximum search distance (infinity/negative for unbounded search)
    /// @return knn search event
    sycl_utils::events nearest_neighbor_search_async(
        const PointCloudShared& queries, KNNResult& result,
        const std::vector<sycl::event>& depends = std::vector<sycl::event>(),
        const TransformMatrix& transT = TransformMatrix::Identity(),
        float max_distance = std::numeric_limits<float>::infinity()) const override {
        constexpr size_t MAX_DEPTH = 20;
        if (max_distance >= 0.0f && std::isfinite(max_distance)) {
            const float max_dist_sq = max_distance * max_distance;
            if (max_dist_sq < std::numeric_limits<float>::max()) {
                return radius_search_async<1, MAX_DEPTH>(queries.points_ptr(), queries.size(), 1, max_distance, result,
                                                         depends, transT);
            }
        }
        return knn_search_async<1, MAX_DEPTH>(queries.points_ptr(), queries.size(), 1, result, depends, transT);
    }

    void remove_nodes_by_flags(const shared_vector<uint8_t>& flags, const shared_vector<int32_t>& indices) {
        this->remove_nodes_by_flags_impl(flags, indices);
    }

private:
    size_t get_search_work_group_size(size_t gpu_wg_cap = 128) const {
        if (this->queue.is_cpu()) {
            return this->queue.get_work_group_size();
        }
        const size_t max_wg = this->queue.get_device().get_info<sycl::info::device::max_work_group_size>();
        const size_t sub_group_size = std::max<size_t>(1UL, this->queue.get_max_sub_group_size());
        size_t wg_size = std::min(max_wg, gpu_wg_cap);
        if (wg_size >= sub_group_size) {
            wg_size -= wg_size % sub_group_size;
        } else {
            wg_size = std::min(max_wg, sub_group_size);
        }
        return std::max<size_t>(1UL, wg_size);
    }

    /// @brief Build KDTree
    /// @param q SYCL queue
    /// @param points Point Container
    /// @param leaf_threshold The maximum number of points in a leaf node.
    /// @return KDTree shared_ptr
    static KDTree::Ptr build_impl(const sycl_utils::DeviceQueue& q, const PointContainerShared& points,
                                  size_t leaf_threshold = 16) {
        const size_t n = points.size();

        if (n == 0) {
            KDTree::Ptr flatTree = std::make_shared<KDTree>(q);
            flatTree->tree_->resize(0);
            return flatTree;
        }

        const size_t effective_leaf_threshold = std::max<size_t>(1, leaf_threshold);
        const size_t total_nodes = count_kd_nodes(n, effective_leaf_threshold);

        // One-pass contiguous host copy without zero-initialization to avoid random USM shared reads in nth_element
        std::unique_ptr<BuildPoint[]> build_points(new BuildPoint[n]);
        for (size_t i = 0; i < n; ++i) {
            const PointType& pt = points[i];
            build_points[i].coords[0] = pt[0];
            build_points[i].coords[1] = pt[1];
            build_points[i].coords[2] = pt[2];
            build_points[i].idx = static_cast<uint32_t>(i);
        }

        // Allocate exact node count directly in USM shared memory (no host tree copy or 2x over-allocation)
        KDTree::Ptr flatTree = std::make_shared<KDTree>(q);
        flatTree->tree_->resize(total_nodes);

        // Select fork-join parallelism depth based on point count and available hardware threads
        const unsigned int hw_threads = std::thread::hardware_concurrency();
        int split_depth = 0;
        if (n >= 16384 && hw_threads >= 8) {
            split_depth = 3;  // 8-way parallel
        } else if (n >= 2048 && hw_threads >= 4) {
            split_depth = 2;  // 4-way parallel
        } else if (n >= 2048 && hw_threads >= 2) {
            split_depth = 1;  // 2-way parallel
        }

        build_subtree_fork_join(build_points.get(), flatTree->tree_->data(), 0, 0, static_cast<uint32_t>(n - 1),
                                effective_leaf_threshold, split_depth);
        return flatTree;
    }

    template <size_t MAX_K, size_t MAX_DEPTH, bool ApplyTransform>
    sycl_utils::events knn_search_async_kernel(const PointType* queries, const size_t query_size, const size_t k,
                                               KNNResult& result, const std::vector<sycl::event>& depends,
                                               const TransformMatrix& transT) const {
        const size_t treeSize = this->tree_->size();
        const size_t work_group_size = this->get_search_work_group_size();
        const size_t global_size = sycl_utils::get_global_size(query_size, work_group_size);

        auto search_task = [&](sycl::handler& h) {
            const auto query_ptr = queries;
            const auto distance_ptr = result.distances->data();
            const auto index_ptr = result.indices->data();
            const auto tree_ptr = (*this->tree_).data();
            const auto trans_vec = eigen_utils::to_sycl_vec(transT);

            h.parallel_for(sycl::nd_range<1>(global_size, work_group_size), [=](sycl::nd_item<1> item) {
                const size_t queryIdx = item.get_global_id(0);
                if (queryIdx >= query_size) return;

                float qx, qy, qz;
                if constexpr (ApplyTransform) {
                    transform_query_xyz(query_ptr[queryIdx], trans_vec, qx, qy, qz);
                } else {
                    extract_query_xyz(query_ptr[queryIdx], qx, qy, qz);
                }

                // Single far-side traversal stack
                NodeEntry farStack[MAX_DEPTH];
                int32_t farStackPtr = 0;

                if constexpr (MAX_K == 1) {
                    float best_dist_sq = std::numeric_limits<float>::max();
                    int32_t best_idx = -1;

                    int32_t nodeIdx = (treeSize > 0) ? 0 : -1;
                    while (nodeIdx >= 0) {
                        const auto node = tree_ptr[nodeIdx];

                        if (node.is_leaf != 0) {
                            const int32_t leafStart = node.left;
                            const int32_t leafCount = node.right;
                            for (int32_t li = 0; li < leafCount; ++li) {
                                const auto member = tree_ptr[leafStart + li];
                                if (member.valid == filter::INCLUDE_FLAG) {
                                    const float dx = qx - member.pt[0];
                                    const float dy = qy - member.pt[1];
                                    const float dz = qz - member.pt[2];
                                    const float dist_sq = sycl::fma(dz, dz, sycl::fma(dy, dy, dx * dx));
                                    if (dist_sq < best_dist_sq) {
                                        best_dist_sq = dist_sq;
                                        best_idx = member.idx;
                                    }
                                }
                            }
                            nodeIdx = -1;
                        } else {
                            const float dx = qx - node.pt[0];
                            const float dy = qy - node.pt[1];
                            const float dz = qz - node.pt[2];
                            if (node.valid == filter::INCLUDE_FLAG) {
                                const float dist_sq = sycl::fma(dz, dz, sycl::fma(dy, dy, dx * dx));
                                if (dist_sq < best_dist_sq) {
                                    best_dist_sq = dist_sq;
                                    best_idx = node.idx;
                                }
                            }

                            const float axisDistance = (node.axis == 0) ? dx : ((node.axis == 1) ? dy : dz);
                            const int32_t nearerNode = (axisDistance <= 0.0f) ? node.left : node.right;
                            const int32_t furtherNode = (axisDistance <= 0.0f) ? node.right : node.left;
                            const float splitDistSq = axisDistance * axisDistance;

                            if (splitDistSq < best_dist_sq && furtherNode >= 0 &&
                                static_cast<size_t>(furtherNode) < treeSize &&
                                farStackPtr < static_cast<int32_t>(MAX_DEPTH)) {
                                farStack[farStackPtr++] = {furtherNode, splitDistSq};
                            }

                            nodeIdx = (nearerNode >= 0 && static_cast<size_t>(nearerNode) < treeSize) ? nearerNode : -1;
                        }

                        while (nodeIdx < 0 && farStackPtr > 0) {
                            const NodeEntry next = farStack[--farStackPtr];
                            if (next.dist_sq < best_dist_sq) {
                                nodeIdx = next.nodeIdx;
                            }
                        }
                    }

                    distance_ptr[queryIdx] = best_dist_sq;
                    index_ptr[queryIdx] = best_idx;
                } else {
                    NodeEntry bestK[MAX_K];
                    std::fill(bestK, bestK + MAX_K, NodeEntry{-1, std::numeric_limits<float>::max()});

                    float kth_dist_sq = std::numeric_limits<float>::max();
                    size_t found_num = 0;

                    int32_t nodeIdx = (treeSize > 0) ? 0 : -1;
                    while (nodeIdx >= 0) {
                        const auto node = tree_ptr[nodeIdx];

                        if (node.is_leaf != 0) {
                            const int32_t leafStart = node.left;
                            const int32_t leafCount = node.right;
                            for (int32_t li = 0; li < leafCount; ++li) {
                                const auto member = tree_ptr[leafStart + li];
                                if (member.valid == filter::INCLUDE_FLAG) {
                                    const float dx = qx - member.pt[0];
                                    const float dy = qy - member.pt[1];
                                    const float dz = qz - member.pt[2];
                                    const float dist_sq = sycl::fma(dz, dz, sycl::fma(dy, dy, dx * dx));
                                    if (dist_sq < kth_dist_sq) {
                                        insert_to_bestK_fast(bestK, dist_sq, member.idx, k, found_num);
                                        if (found_num < k) ++found_num;
                                        if (found_num == k) kth_dist_sq = bestK[k - 1].dist_sq;
                                    }
                                }
                            }
                            nodeIdx = -1;
                        } else {
                            const float dx = qx - node.pt[0];
                            const float dy = qy - node.pt[1];
                            const float dz = qz - node.pt[2];
                            if (node.valid == filter::INCLUDE_FLAG) {
                                const float dist_sq = sycl::fma(dz, dz, sycl::fma(dy, dy, dx * dx));
                                if (dist_sq < kth_dist_sq) {
                                    insert_to_bestK_fast(bestK, dist_sq, node.idx, k, found_num);
                                    if (found_num < k) ++found_num;
                                    if (found_num == k) kth_dist_sq = bestK[k - 1].dist_sq;
                                }
                            }

                            const float axisDistance = (node.axis == 0) ? dx : ((node.axis == 1) ? dy : dz);
                            const int32_t nearerNode = (axisDistance <= 0.0f) ? node.left : node.right;
                            const int32_t furtherNode = (axisDistance <= 0.0f) ? node.right : node.left;
                            const float splitDistSq = axisDistance * axisDistance;

                            if (splitDistSq < kth_dist_sq && furtherNode >= 0 &&
                                static_cast<size_t>(furtherNode) < treeSize &&
                                farStackPtr < static_cast<int32_t>(MAX_DEPTH)) {
                                farStack[farStackPtr++] = {furtherNode, splitDistSq};
                            }

                            nodeIdx = (nearerNode >= 0 && static_cast<size_t>(nearerNode) < treeSize) ? nearerNode : -1;
                        }

                        while (nodeIdx < 0 && farStackPtr > 0) {
                            const NodeEntry next = farStack[--farStackPtr];
                            if (next.dist_sq < kth_dist_sq) {
                                nodeIdx = next.nodeIdx;
                            }
                        }
                    }

                    for (size_t i = 0; i < k; ++i) {
                        distance_ptr[queryIdx * k + i] = bestK[i].dist_sq;
                        index_ptr[queryIdx * k + i] = bestK[i].nodeIdx;
                    }
                }
            });
        };

        sycl_utils::events events;
        events += this->queue.ptr->submit([&](sycl::handler& h) {
            h.depends_on(depends);
            search_task(h);
        });
        return events;
    }

    /// @brief async kNN search
    /// @tparam MAX_K maximum of k
    /// @tparam MAX_DEPTH maximum of search depth
    /// @param queries query points
    /// @param query_size query num
    /// @param k number of nearest neighbors to search
    /// @param result Search result
    /// @param depends depends sycl events
    /// @return knn search event
    template <size_t MAX_K = 20, size_t MAX_DEPTH = 32>
    sycl_utils::events knn_search_async_impl(const PointType* queries, const size_t query_size, const size_t k,
                                             KNNResult& result,
                                             const std::vector<sycl::event>& depends = std::vector<sycl::event>(),
                                             const TransformMatrix& transT = TransformMatrix::Identity()) const {
        if (query_size == 0 || k == 0) {
            if (result.indices == nullptr || result.distances == nullptr) {
                result.allocate(this->queue, 0, 0);
            } else {
                result.resize(0, 0);
            }
            return sycl_utils::events();
        }
        if (MAX_K < k) {
            throw std::runtime_error("[KDTree::knn_search_async] template arg `MAX_K` must be larger than `k`.");
        }

        // Initialize result structure
        if (result.indices == nullptr || result.distances == nullptr) {
            result.allocate(this->queue, query_size, k);
        } else {
            result.resize(query_size, k);
        }

        if (is_identity_transform(transT)) {
            return knn_search_async_kernel<MAX_K, MAX_DEPTH, false>(queries, query_size, k, result, depends, transT);
        }
        return knn_search_async_kernel<MAX_K, MAX_DEPTH, true>(queries, query_size, k, result, depends, transT);
    }

    template <size_t MAX_K, size_t MAX_DEPTH, bool ApplyTransform>
    sycl_utils::events radius_search_async_kernel(const PointType* queries, const size_t query_size, const size_t max_k,
                                                  const float radius, KNNResult& result,
                                                  const std::vector<sycl::event>& depends,
                                                  const TransformMatrix& transT) const {
        const size_t treeSize = this->tree_->size();
        const size_t work_group_size = this->get_search_work_group_size();
        const size_t global_size = sycl_utils::get_global_size(query_size, work_group_size);

        auto search_task = [&](sycl::handler& h) {
            const auto query_ptr = queries;
            const auto distance_ptr = result.distances->data();
            const auto index_ptr = result.indices->data();
            const auto tree_ptr = (*this->tree_).data();
            const auto trans_vec = eigen_utils::to_sycl_vec(transT);
            const float radius_sq = radius * radius;

            h.parallel_for(sycl::nd_range<1>(global_size, work_group_size), [=](sycl::nd_item<1> item) {
                const size_t queryIdx = item.get_global_id(0);
                if (queryIdx >= query_size) return;

                float qx, qy, qz;
                if constexpr (ApplyTransform) {
                    transform_query_xyz(query_ptr[queryIdx], trans_vec, qx, qy, qz);
                } else {
                    extract_query_xyz(query_ptr[queryIdx], qx, qy, qz);
                }

                // Single far-side traversal stack
                NodeEntry farStack[MAX_DEPTH];
                int32_t farStackPtr = 0;

                if constexpr (MAX_K == 1) {
                    float best_dist_sq = std::numeric_limits<float>::max();
                    int32_t best_idx = -1;
                    float limit_dist_sq = radius_sq;

                    int32_t nodeIdx = (treeSize > 0) ? 0 : -1;
                    while (nodeIdx >= 0) {
                        const auto node = tree_ptr[nodeIdx];

                        if (node.is_leaf != 0) {
                            const int32_t leafStart = node.left;
                            const int32_t leafCount = node.right;
                            for (int32_t li = 0; li < leafCount; ++li) {
                                const auto member = tree_ptr[leafStart + li];
                                if (member.valid == filter::INCLUDE_FLAG) {
                                    const float dx = qx - member.pt[0];
                                    const float dy = qy - member.pt[1];
                                    const float dz = qz - member.pt[2];
                                    const float dist_sq = sycl::fma(dz, dz, sycl::fma(dy, dy, dx * dx));
                                    if (dist_sq <= limit_dist_sq && (dist_sq < best_dist_sq || best_idx < 0)) {
                                        best_dist_sq = dist_sq;
                                        best_idx = member.idx;
                                        limit_dist_sq = dist_sq;
                                    }
                                }
                            }
                            nodeIdx = -1;
                        } else {
                            const float dx = qx - node.pt[0];
                            const float dy = qy - node.pt[1];
                            const float dz = qz - node.pt[2];
                            if (node.valid == filter::INCLUDE_FLAG) {
                                const float dist_sq = sycl::fma(dz, dz, sycl::fma(dy, dy, dx * dx));
                                if (dist_sq <= limit_dist_sq && (dist_sq < best_dist_sq || best_idx < 0)) {
                                    best_dist_sq = dist_sq;
                                    best_idx = node.idx;
                                    limit_dist_sq = dist_sq;
                                }
                            }

                            const float axisDistance = (node.axis == 0) ? dx : ((node.axis == 1) ? dy : dz);
                            const int32_t nearerNode = (axisDistance <= 0.0f) ? node.left : node.right;
                            const int32_t furtherNode = (axisDistance <= 0.0f) ? node.right : node.left;
                            const float splitDistSq = axisDistance * axisDistance;

                            const bool searchFurther =
                                (best_idx >= 0) ? (splitDistSq < limit_dist_sq) : (splitDistSq <= limit_dist_sq);
                            if (searchFurther && furtherNode >= 0 &&
                                static_cast<size_t>(furtherNode) < treeSize &&
                                farStackPtr < static_cast<int32_t>(MAX_DEPTH)) {
                                farStack[farStackPtr++] = {furtherNode, splitDistSq};
                            }

                            nodeIdx = (nearerNode >= 0 && static_cast<size_t>(nearerNode) < treeSize) ? nearerNode : -1;
                        }

                        while (nodeIdx < 0 && farStackPtr > 0) {
                            const NodeEntry next = farStack[--farStackPtr];
                            if ((best_idx >= 0) ? (next.dist_sq < limit_dist_sq) : (next.dist_sq <= limit_dist_sq)) {
                                nodeIdx = next.nodeIdx;
                            }
                        }
                    }

                    distance_ptr[queryIdx] = best_dist_sq;
                    index_ptr[queryIdx] = best_idx;
                } else {
                    NodeEntry bestK[MAX_K];
                    std::fill(bestK, bestK + MAX_K, NodeEntry{-1, std::numeric_limits<float>::max()});

                    float kth_dist_sq = std::numeric_limits<float>::max();
                    float limit_dist_sq = radius_sq;
                    size_t found_num = 0;

                    int32_t nodeIdx = (treeSize > 0) ? 0 : -1;
                    while (nodeIdx >= 0) {
                        const auto node = tree_ptr[nodeIdx];

                        if (node.is_leaf != 0) {
                            const int32_t leafStart = node.left;
                            const int32_t leafCount = node.right;
                            for (int32_t li = 0; li < leafCount; ++li) {
                                const auto member = tree_ptr[leafStart + li];
                                if (member.valid == filter::INCLUDE_FLAG) {
                                    const float dx = qx - member.pt[0];
                                    const float dy = qy - member.pt[1];
                                    const float dz = qz - member.pt[2];
                                    const float dist_sq = sycl::fma(dz, dz, sycl::fma(dy, dy, dx * dx));
                                    if (dist_sq <= limit_dist_sq && (found_num < max_k || dist_sq < kth_dist_sq)) {
                                        insert_to_bestK_fast(bestK, dist_sq, member.idx, max_k, found_num);
                                        if (found_num < max_k) ++found_num;
                                        if (found_num == max_k) {
                                            kth_dist_sq = bestK[max_k - 1].dist_sq;
                                            limit_dist_sq = sycl::fmin(kth_dist_sq, radius_sq);
                                        }
                                    }
                                }
                            }
                            nodeIdx = -1;
                        } else {
                            const float dx = qx - node.pt[0];
                            const float dy = qy - node.pt[1];
                            const float dz = qz - node.pt[2];
                            if (node.valid == filter::INCLUDE_FLAG) {
                                const float dist_sq = sycl::fma(dz, dz, sycl::fma(dy, dy, dx * dx));
                                if (dist_sq <= limit_dist_sq && (found_num < max_k || dist_sq < kth_dist_sq)) {
                                    insert_to_bestK_fast(bestK, dist_sq, node.idx, max_k, found_num);
                                    if (found_num < max_k) ++found_num;
                                    if (found_num == max_k) {
                                        kth_dist_sq = bestK[max_k - 1].dist_sq;
                                        limit_dist_sq = sycl::fmin(kth_dist_sq, radius_sq);
                                    }
                                }
                            }

                            const float axisDistance = (node.axis == 0) ? dx : ((node.axis == 1) ? dy : dz);
                            const int32_t nearerNode = (axisDistance <= 0.0f) ? node.left : node.right;
                            const int32_t furtherNode = (axisDistance <= 0.0f) ? node.right : node.left;
                            const float splitDistSq = axisDistance * axisDistance;

                            const bool searchFurther =
                                (found_num == max_k) ? (splitDistSq < limit_dist_sq) : (splitDistSq <= limit_dist_sq);
                            if (searchFurther && furtherNode >= 0 &&
                                static_cast<size_t>(furtherNode) < treeSize &&
                                farStackPtr < static_cast<int32_t>(MAX_DEPTH)) {
                                farStack[farStackPtr++] = {furtherNode, splitDistSq};
                            }

                            nodeIdx = (nearerNode >= 0 && static_cast<size_t>(nearerNode) < treeSize) ? nearerNode : -1;
                        }

                        while (nodeIdx < 0 && farStackPtr > 0) {
                            const NodeEntry next = farStack[--farStackPtr];
                            if ((found_num == max_k) ? (next.dist_sq < limit_dist_sq)
                                                     : (next.dist_sq <= limit_dist_sq)) {
                                nodeIdx = next.nodeIdx;
                            }
                        }
                    }

                    for (size_t i = 0; i < max_k; ++i) {
                        distance_ptr[queryIdx * max_k + i] = bestK[i].dist_sq;
                        index_ptr[queryIdx * max_k + i] = bestK[i].nodeIdx;
                    }
                }
            });
        };

        sycl_utils::events events;
        events += this->queue.ptr->submit([&](sycl::handler& h) {
            h.depends_on(depends);
            search_task(h);
        });
        return events;
    }

    /// @brief async radius search
    /// @tparam MAX_K maximum of k
    /// @tparam MAX_DEPTH maximum of search depth
    /// @param queries query points
    /// @param query_size query num
    /// @param max_k maximum number of neighbors to search
    /// @param radius search radius
    /// @param result Search result
    /// @param depends depends sycl events
    /// @return radius search event
    template <size_t MAX_K = 20, size_t MAX_DEPTH = 32>
    sycl_utils::events radius_search_async_impl(const PointType* queries, const size_t query_size, const size_t max_k,
                                                const float radius, KNNResult& result,
                                                const std::vector<sycl::event>& depends = std::vector<sycl::event>(),
                                                const TransformMatrix& transT = TransformMatrix::Identity()) const {
        if (query_size == 0 || max_k == 0) {
            if (result.indices == nullptr || result.distances == nullptr) {
                result.allocate(this->queue, 0, 0);
            } else {
                result.resize(0, 0);
            }
            return sycl_utils::events();
        }
        if (MAX_K < max_k) {
            throw std::runtime_error("[KDTree::radius_search_async] template arg `MAX_K` must be larger than `max_k`.");
        }

        // Initialize result structure
        if (result.indices == nullptr || result.distances == nullptr) {
            result.allocate(this->queue, query_size, max_k);
        } else {
            result.resize(query_size, max_k);
        }

        if (is_identity_transform(transT)) {
            return radius_search_async_kernel<MAX_K, MAX_DEPTH, false>(queries, query_size, max_k, radius, result,
                                                                       depends, transT);
        }
        return radius_search_async_kernel<MAX_K, MAX_DEPTH, true>(queries, query_size, max_k, radius, result, depends,
                                                                  transT);
    }

    void remove_nodes_by_flags_impl(const shared_vector<uint8_t>& flags, const shared_vector<int32_t>& indices) {
        const size_t N = this->tree_->size();
        if (flags.size() != indices.size()) {
            throw std::runtime_error("[KDTree::remove_nodes_by_flags_impl] flags and indices must have the same size.");
        }
        // mem_advise to device
        {
            this->queue.set_accessed_by_device(this->tree_->data(), N);
            this->queue.set_accessed_by_device(flags.data(), flags.size());
            this->queue.set_accessed_by_device(indices.data(), indices.size());
        }

        const size_t work_group_size = this->queue.get_work_group_size();
        const size_t global_size = this->queue.get_global_size(N);

        auto remove_task = [&](sycl::handler& h) {
            // Get pointers
            const auto tree_ptr = this->tree_->data();
            const auto flags_ptr = flags.data();
            const auto indices_ptr = indices.data();
            const size_t flags_size = flags.size();

            h.parallel_for(sycl::nd_range<1>(global_size, work_group_size), [=](sycl::nd_item<1> item) {
                const size_t idx = item.get_global_id(0);

                if (idx >= N) return;

                const auto point_idx = tree_ptr[idx].idx;
                if (point_idx < 0 || static_cast<size_t>(point_idx) >= flags_size) return;

                // Direct assignment: REMOVE_FLAG(0) -> invalid(0), INCLUDE_FLAG(1) -> valid(1)
                tree_ptr[idx].valid = flags_ptr[point_idx];
                tree_ptr[idx].idx = indices_ptr[point_idx];
            });
        };

        this->queue.ptr->submit([&](sycl::handler& h) { remove_task(h); }).wait_and_throw();

        // mem_advise clear
        {
            this->queue.clear_accessed_by_device(this->tree_->data(), N);
            this->queue.clear_accessed_by_device(flags.data(), flags.size());
            this->queue.clear_accessed_by_device(indices.data(), indices.size());
        }
    }
};

}  // namespace knn

}  // namespace algorithms

}  // namespace sycl_points
