#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "sycl_points/algorithms/common/transform.hpp"
#include "sycl_points/algorithms/knn/knn.hpp"
#include "sycl_points/algorithms/knn/result.hpp"
#include "sycl_points/points/point_cloud.hpp"
#include "sycl_points/utils/eigen_utils.hpp"
#include "sycl_points/utils/usm_buffer.hpp"

namespace sycl_points {

namespace algorithms {

namespace knn {

namespace detail {

inline constexpr uint32_t LEAF_TAG = 3U;

// 8-byte KD-tree node stored in DFS pre-order so left_child is implicitly nodeIdx + 1.
//   - Internal node (meta & 3 != LEAF_TAG): `split_val` holds the splitting plane coordinate,
//     `meta >> 2` is the right child node index, and `meta & 3` is the split axis (0=x, 1=y, 2=z).
//   - Leaf node (meta & 3 == LEAF_TAG): `leaf_start` is the start index in `points_`,
//     and `meta >> 2` is the contiguous point count in that leaf.
struct alignas(8) KDNode {
    union {
        float split_val;      // Internal: splitting plane coordinate
        uint32_t leaf_start;  // Leaf: start index in points_
    };
    uint32_t meta;
};  // Total: 8 bytes
static_assert(sizeof(KDNode) == 8);

// 16-byte leaf point record stored contiguously in leaf blocks.
struct alignas(16) KDLeafPoint {
    float x;
    float y;
    float z;
    int32_t idx;  // original point index in [0, n)
};  // Total: 16 bytes
static_assert(sizeof(KDLeafPoint) == 16);

// Stack entry to track far-side subtrees that need to be explored
struct NodeEntry {
    int32_t nodeIdx;  // node index
    float dist_sq;    // squared distance to splitting plane
};

inline bool is_identity_transform(const TransformMatrix& transT) {
    return transT == TransformMatrix::Identity();
}

inline void extract_query_xyz(const PointType& p, float& qx, float& qy, float& qz) {
    qx = p[0];
    qy = p[1];
    qz = p[2];
}

// Note: eigen_utils::to_sycl_vec(Matrix4f) stores rows in vecs[0..3].
inline void transform_query_xyz(const PointType& p, const std::array<sycl::float4, 4>& trans_vec, float& qx,
                                float& qy, float& qz) {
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

// Compute the exact KDNode count for split-layout median construction in O(log n).
// Splitting size `s` into `s/2` and `s - s/2` keeps subtree sizes within {s', s'+1} at every level.
inline size_t count_kd_nodes_split(size_t n, size_t leaf_threshold) {
    if (n == 0) return 0;
    const size_t L = std::max<size_t>(1, leaf_threshold);
    size_t s = n;
    size_t c0 = 1;
    size_t c1 = 0;
    size_t total = 0;

    while (c0 > 0 || c1 > 0) {
        if (c0 > 0 && s <= L) {
            total += c0;
            c0 = 0;
        }
        if (c1 > 0 && s + 1 <= L) {
            total += c1;
            c1 = 0;
        }
        if (c0 == 0 && c1 == 0) break;

        size_t next_s = 0;
        size_t next_c0 = 0;
        size_t next_c1 = 0;
        auto add_size = [&](size_t sz, size_t cnt) {
            if (cnt == 0) return;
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
                throw std::logic_error("[KDTree::count_kd_nodes_split] unexpected subtree size invariant violation.");
            }
        };

        if (c0 > 0) {
            total += c0;
            const size_t left = s / 2;
            const size_t right = s - left;
            add_size(left, c0);
            add_size(right, c0);
        }
        if (c1 > 0) {
            total += c1;
            const size_t s1 = s + 1;
            const size_t left = s1 / 2;
            const size_t right = s1 - left;
            add_size(left, c1);
            add_size(right, c1);
        }

        s = next_s;
        c0 = next_c0;
        c1 = next_c1;
    }
    return total;
}

inline size_t compute_kd_max_depth(size_t n, size_t leaf_threshold) {
    if (n == 0) return 0;
    const size_t L = std::max<size_t>(1, leaf_threshold);
    size_t s = n;
    size_t depth = 0;
    while (s > L) {
        // Larger half of split(s) is s - s / 2 = (s + 1) / 2
        s = s - (s / 2);
        ++depth;
    }
    return depth;
}

inline uint8_t find_axis_range_split(const KDLeafPoint* points, uint32_t start, uint32_t end) {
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
        const auto& p = points[i];
        min_x = std::min(min_x, p.x);
        max_x = std::max(max_x, p.x);
        min_y = std::min(min_y, p.y);
        max_y = std::max(max_y, p.y);
        min_z = std::min(min_z, p.z);
        max_z = std::max(max_z, p.z);
    }

    const float rx = max_x - min_x;
    const float ry = max_y - min_y;
    const float rz = max_z - min_z;
    if (rx >= ry && rx >= rz) return 0;
    if (ry >= rx && ry >= rz) return 1;
    return 2;
}

inline float leaf_coord(const KDLeafPoint& p, uint8_t axis) {
    return (axis == 0) ? p.x : ((axis == 1) ? p.y : p.z);
}

inline void partition_by_axis(KDLeafPoint* points, uint32_t start, uint32_t mid, uint32_t end, uint8_t axis) {
    if (axis == 0) {
        std::nth_element(points + start, points + mid, points + end + 1,
                         [](const KDLeafPoint& a, const KDLeafPoint& b) { return a.x < b.x; });
    } else if (axis == 1) {
        std::nth_element(points + start, points + mid, points + end + 1,
                         [](const KDLeafPoint& a, const KDLeafPoint& b) { return a.y < b.y; });
    } else {
        std::nth_element(points + start, points + mid, points + end + 1,
                         [](const KDLeafPoint& a, const KDLeafPoint& b) { return a.z < b.z; });
    }
}

struct BuildTask {
    uint32_t start;
    uint32_t end;
    uint32_t right_parent;
};

struct SubtreeTask {
    uint32_t node_idx;
    uint32_t start;
    uint32_t end;
};

// Build a subtree iteratively in strict DFS pre-order so left_child == my_idx + 1.
inline void build_subtree_iterative(KDLeafPoint* pts, KDNode* nodes, uint32_t root_idx, uint32_t start, uint32_t end,
                                    size_t leaf_threshold) {
    constexpr uint32_t NO_PARENT = std::numeric_limits<uint32_t>::max();
    // n < 2^30 with balanced index-median splitting bounds tree height to 30 (max stack usage <= 31).
    constexpr uint32_t MAX_BUILD_STACK_DEPTH = 64;
    BuildTask stack[MAX_BUILD_STACK_DEPTH];
    uint32_t sp = 0;
    uint32_t next_idx = root_idx;

    stack[sp++] = {start, end, NO_PARENT};

    while (sp > 0) {
        const BuildTask task = stack[--sp];
        const uint32_t my_idx = next_idx++;
        if (task.right_parent != NO_PARENT) {
            nodes[task.right_parent].meta |= (my_idx << 2);
        }

        const uint32_t size = task.end - task.start + 1;
        if (size <= leaf_threshold) {
            nodes[my_idx].leaf_start = task.start;
            nodes[my_idx].meta = (size << 2) | LEAF_TAG;
            continue;
        }

        const uint8_t axis = find_axis_range_split(pts, task.start, task.end);
        const uint32_t mid = task.start + size / 2;
        partition_by_axis(pts, task.start, mid, task.end, axis);

        nodes[my_idx].split_val = leaf_coord(pts[mid], axis);
        nodes[my_idx].meta = static_cast<uint32_t>(axis);

        if (sp + 2 > MAX_BUILD_STACK_DEPTH) {
            throw std::overflow_error("[KDTree::build_subtree_iterative] build stack depth overflow.");
        }

        // Push right child first so left child is popped and assigned my_idx + 1 immediately.
        stack[sp++] = {mid, task.end, my_idx};
        stack[sp++] = {task.start, mid - 1, NO_PARENT};
    }
}

inline size_t resolve_build_thread_count(size_t n, size_t leaf_threshold, size_t num_threads) {
    if (n <= leaf_threshold || n < 2048 || num_threads == 1) {
        return 1;
    }

    size_t target = num_threads;
    if (target == 0) {
        const unsigned int hw_threads = std::thread::hardware_concurrency();
        if (n >= 16384 && hw_threads >= 8) {
            target = 8;
        } else if (hw_threads >= 4) {
            target = 4;
        } else if (hw_threads >= 2) {
            target = 2;
        } else {
            return 1;
        }
    }

    constexpr size_t MIN_POINTS_PER_THREAD = 512;
    const size_t max_useful = std::max<size_t>(1, n / std::max<size_t>(MIN_POINTS_PER_THREAD, leaf_threshold * 2));
    return std::max<size_t>(1, std::min(target, max_useful));
}

inline void build_tree_iterative_parallel(KDLeafPoint* pts, KDNode* nodes, uint32_t n, size_t leaf_threshold,
                                          size_t worker_count) {
    if (worker_count <= 1) {
        build_subtree_iterative(pts, nodes, 0, 0, n - 1, leaf_threshold);
        return;
    }

    std::vector<SubtreeTask> tasks;
    tasks.reserve(worker_count * 2);
    tasks.push_back({0, 0, n - 1});

    size_t head = 0;
    while ((tasks.size() - head) < worker_count && head < tasks.size()) {
        const SubtreeTask task = tasks[head];
        const uint32_t size = task.end - task.start + 1;
        if (size <= leaf_threshold) {
            break;
        }
        ++head;

        const uint8_t axis = find_axis_range_split(pts, task.start, task.end);
        const uint32_t mid = task.start + size / 2;
        partition_by_axis(pts, task.start, mid, task.end, axis);
        const float split_val = leaf_coord(pts[mid], axis);

        const uint32_t left_size = mid - task.start;
        const uint32_t left_nodes = static_cast<uint32_t>(count_kd_nodes_split(left_size, leaf_threshold));
        const uint32_t left_idx = task.node_idx + 1;
        const uint32_t right_idx = left_idx + left_nodes;

        nodes[task.node_idx].split_val = split_val;
        nodes[task.node_idx].meta = (right_idx << 2) | static_cast<uint32_t>(axis);

        tasks.push_back({left_idx, task.start, mid - 1});
        tasks.push_back({right_idx, mid, task.end});
    }

    const size_t num_tasks = tasks.size() - head;
    if (num_tasks <= 1) {
        if (num_tasks == 1) {
            const SubtreeTask& t = tasks[head];
            build_subtree_iterative(pts, nodes, t.node_idx, t.start, t.end, leaf_threshold);
        }
        return;
    }

    std::exception_ptr worker_exception = nullptr;
    std::mutex exception_mutex;
    std::vector<std::jthread> workers;
    workers.reserve(num_tasks - 1);
    size_t fallback_start = num_tasks;

    for (size_t t = 1; t < num_tasks; ++t) {
        const SubtreeTask task = tasks[head + t];
        try {
            workers.emplace_back([pts, nodes, task, leaf_threshold, &worker_exception, &exception_mutex]() {
                try {
                    build_subtree_iterative(pts, nodes, task.node_idx, task.start, task.end, leaf_threshold);
                } catch (...) {
                    std::lock_guard<std::mutex> lock(exception_mutex);
                    if (!worker_exception) {
                        worker_exception = std::current_exception();
                    }
                }
            });
        } catch (const std::system_error&) {
            fallback_start = t;
            break;
        }
    }

    auto join_workers = [&]() {
        for (auto& w : workers) {
            if (w.joinable()) {
                w.join();
            }
        }
    };

    try {
        const SubtreeTask& main_task = tasks[head];
        build_subtree_iterative(pts, nodes, main_task.node_idx, main_task.start, main_task.end, leaf_threshold);
        for (size_t t = fallback_start; t < num_tasks; ++t) {
            const SubtreeTask& fb_task = tasks[head + t];
            build_subtree_iterative(pts, nodes, fb_task.node_idx, fb_task.start, fb_task.end, leaf_threshold);
        }
    } catch (...) {
        join_workers();
        throw;
    }
    join_workers();

    if (worker_exception) {
        std::rethrow_exception(worker_exception);
    }
}

inline void update_bestK_max(const NodeEntry* bestK, size_t k, size_t& max_pos, float& kth_dist_sq) {
    size_t mp = 0;
    float md = bestK[0].dist_sq;
    for (size_t i = 1; i < k; ++i) {
        if (bestK[i].dist_sq > md) {
            md = bestK[i].dist_sq;
            mp = i;
        }
    }
    max_pos = mp;
    kth_dist_sq = md;
}

inline void sort_bestK(NodeEntry* bestK, size_t count) {
    for (size_t i = 1; i < count; ++i) {
        const NodeEntry key = bestK[i];
        size_t j = i;
        while (j > 0 && bestK[j - 1].dist_sq > key.dist_sq) {
            bestK[j] = bestK[j - 1];
            --j;
        }
        bestK[j] = key;
    }
}

}  // namespace detail

/// @brief KDTree with SYCL implementation (split 8B implicit-left node / 16B leaf point layout)
class KDTree : public KNNBase {
private:
    sycl_utils::TransferBuffer<detail::KDNode> nodes_;
    sycl_utils::TransferBuffer<detail::KDLeafPoint> points_;
    mutable sycl_utils::events upload_events_;
    uintptr_t source_points_addr_ = 0;
    size_t max_depth_ = 0;
    size_t search_wg_size_ = 1;

public:
    using Ptr = std::shared_ptr<KDTree>;
    sycl_utils::DeviceQueue queue;

    /// @brief Constructor
    /// @param q SYCL queue
    KDTree(const sycl_utils::DeviceQueue& q) : nodes_(q), points_(q), queue(q) {
        this->search_wg_size_ = this->compute_search_work_group_size();
    }

    /// @brief Destructor
    ~KDTree() {
        if (!this->upload_events_.evs.empty()) {
            try {
                this->upload_events_.wait_and_throw();
            } catch (...) {
            }
        }
    }

    /// @brief Build KDTree
    /// @param q SYCL queue
    /// @param points Point Container
    /// @param leaf_threshold The maximum number of points in a leaf node.
    /// @param num_threads Maximum number of CPU threads for building (0 = auto)
    /// @return KDTree shared_ptr
    static KDTree::Ptr build(const sycl_utils::DeviceQueue& q, const PointContainerShared& points,
                             size_t leaf_threshold = 16, size_t num_threads = 0) {
        auto tree = std::make_shared<KDTree>(q);
        tree->rebuild(points, leaf_threshold, num_threads);
        return tree;
    }

    /// @brief Build KDTree
    /// @param q SYCL queue
    /// @param cloud Point Cloud
    /// @param leaf_threshold The maximum number of points in a leaf node.
    /// @param num_threads Maximum number of CPU threads for building (0 = auto)
    /// @return KDTree shared_ptr
    static KDTree::Ptr build(const sycl_utils::DeviceQueue& q, const PointCloudShared& cloud,
                             size_t leaf_threshold = 16, size_t num_threads = 0) {
        return KDTree::build(q, *cloud.points, leaf_threshold, num_threads);
    }

    /// @brief Rebuild KDTree reusing existing USM storage.
    /// @pre Wait for all searches on this tree to finish before calling this function.
    /// @param points Point Container
    /// @param leaf_threshold The maximum number of points in a leaf node.
    /// @param num_threads Maximum number of CPU threads for building (0 = auto)
    void rebuild(const PointContainerShared& points, size_t leaf_threshold = 16, size_t num_threads = 0) {
        this->rebuild_impl(points, leaf_threshold, num_threads);
    }

    /// @brief Rebuild KDTree reusing existing USM storage.
    /// @pre Wait for all searches on this tree to finish before calling this function.
    /// @param cloud Point Cloud
    /// @param leaf_threshold The maximum number of points in a leaf node.
    /// @param num_threads Maximum number of CPU threads for building (0 = auto)
    void rebuild(const PointCloudShared& cloud, size_t leaf_threshold = 16, size_t num_threads = 0) {
        this->rebuild_impl(*cloud.points, leaf_threshold, num_threads);
    }

    using KNNBase::knn_search;
    using KNNBase::knn_search_async;

    /// @brief async kNN search
    /// @tparam MAX_K maximum of k
    /// @tparam MAX_DEPTH maximum of search depth
    /// @param queries query points
    /// @param query_size query num
    /// @param k number of nearest neighbors to search
    /// @param result Search result
    /// @param depends depends sycl events
    /// @param transT Transform matrix applied to query points
    /// @param sorted whether to sort neighbors by ascending distance (default: false)
    /// @return knn search event
    template <size_t MAX_K = 20, size_t MAX_DEPTH = 32>
    sycl_utils::events knn_search_async(const PointType* queries, const size_t query_size, const size_t k,
                                        KNNResult& result,
                                        const std::vector<sycl::event>& depends = std::vector<sycl::event>(),
                                        const TransformMatrix& transT = TransformMatrix::Identity(),
                                        bool sorted = false) const {
        return knn_search_async_impl<MAX_K, MAX_DEPTH>(queries, query_size, k, result, depends, transT, sorted);
    }

    /// @brief async kNN search (defaults to unsorted for k > 1)
    /// @param queries query points
    /// @param k number of nearest neighbors to search
    /// @param result Search result
    /// @param depends depends sycl events
    /// @param transT Transform matrix applied to query points
    /// @param sorted whether to sort neighbors by ascending distance (default: false)
    /// @return knn search event
    sycl_utils::events knn_search_async(const PointCloudShared& queries, const size_t k, KNNResult& result,
                                        const std::vector<sycl::event>& depends = std::vector<sycl::event>(),
                                        const TransformMatrix& transT = TransformMatrix::Identity(),
                                        bool sorted = false) const override {
        if (this->max_depth_ <= 20) {
            return this->dispatch_knn_k<20>(queries, k, result, depends, transT, sorted);
        }
        return this->dispatch_knn_k<32>(queries, k, result, depends, transT, sorted);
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
    /// @param transT Transform matrix applied to query points
    /// @param sorted whether to sort neighbors by ascending distance (default: false)
    /// @return radius search event
    template <size_t MAX_K = 20, size_t MAX_DEPTH = 32>
    sycl_utils::events radius_search_async(const PointType* queries, const size_t query_size, const size_t max_k,
                                           const float radius, KNNResult& result,
                                           const std::vector<sycl::event>& depends = std::vector<sycl::event>(),
                                           const TransformMatrix& transT = TransformMatrix::Identity(),
                                           bool sorted = false) const {
        return radius_search_async_impl<MAX_K, MAX_DEPTH>(queries, query_size, max_k, radius, result, depends, transT,
                                                          sorted);
    }

    /// @brief async radius search with explicit sort option
    /// @param queries query points
    /// @param max_k maximum number of neighbors to search
    /// @param radius search radius
    /// @param result Search result
    /// @param sorted whether to sort neighbors by ascending distance
    /// @return radius search event
    sycl_utils::events radius_search_async(const PointCloudShared& queries, const size_t max_k, const float radius,
                                           KNNResult& result, bool sorted) const {
        return this->radius_search_async(queries, max_k, radius, result, std::vector<sycl::event>(),
                                         TransformMatrix::Identity(), sorted);
    }

    /// @brief async radius search
    /// @param queries query points
    /// @param max_k maximum number of neighbors to search
    /// @param radius search radius
    /// @param result Search result
    /// @param depends depends sycl events
    /// @param transT Transform matrix applied to query points
    /// @param sorted whether to sort neighbors by ascending distance (default: false)
    /// @return radius search event
    sycl_utils::events radius_search_async(const PointCloudShared& queries, const size_t max_k, const float radius,
                                           KNNResult& result,
                                           const std::vector<sycl::event>& depends = std::vector<sycl::event>(),
                                           const TransformMatrix& transT = TransformMatrix::Identity(),
                                           bool sorted = false) const {
        if (this->max_depth_ <= 20) {
            return this->dispatch_radius_k<20>(queries, max_k, radius, result, depends, transT, sorted);
        }
        return this->dispatch_radius_k<32>(queries, max_k, radius, result, depends, transT, sorted);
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
        if (max_distance >= 0.0f && std::isfinite(max_distance)) {
            const float max_dist_sq = max_distance * max_distance;
            if (max_dist_sq < std::numeric_limits<float>::max()) {
                if (this->max_depth_ <= 20) {
                    return radius_search_async<1, 20>(queries.points_ptr(), queries.size(), 1, max_distance, result,
                                                      depends, transT);
                }
                return radius_search_async<1, 32>(queries.points_ptr(), queries.size(), 1, max_distance, result,
                                                  depends, transT);
            }
        }
        if (this->max_depth_ <= 20) {
            return knn_search_async<1, 20>(queries.points_ptr(), queries.size(), 1, result, depends, transT);
        }
        return knn_search_async<1, 32>(queries.points_ptr(), queries.size(), 1, result, depends, transT);
    }

private:
    template <size_t MAX_DEPTH>
    sycl_utils::events dispatch_knn_k(const PointCloudShared& queries, const size_t k, KNNResult& result,
                                      const std::vector<sycl::event>& depends, const TransformMatrix& transT,
                                      bool sorted) const {
        if (k == 1) {
            return knn_search_async<1, MAX_DEPTH>(queries.points_ptr(), queries.size(), k, result, depends, transT,
                                                  sorted);
        } else if (k <= 10) {
            return knn_search_async<10, MAX_DEPTH>(queries.points_ptr(), queries.size(), k, result, depends, transT,
                                                   sorted);
        } else if (k <= 20) {
            return knn_search_async<20, MAX_DEPTH>(queries.points_ptr(), queries.size(), k, result, depends, transT,
                                                   sorted);
        } else if (k <= 30) {
            return knn_search_async<30, MAX_DEPTH>(queries.points_ptr(), queries.size(), k, result, depends, transT,
                                                   sorted);
        } else if (k <= 40) {
            return knn_search_async<40, MAX_DEPTH>(queries.points_ptr(), queries.size(), k, result, depends, transT,
                                                   sorted);
        } else if (k <= 50) {
            return knn_search_async<50, MAX_DEPTH>(queries.points_ptr(), queries.size(), k, result, depends, transT,
                                                   sorted);
        } else if (k <= 100) {
            return knn_search_async<100, MAX_DEPTH>(queries.points_ptr(), queries.size(), k, result, depends, transT,
                                                    sorted);
        } else {
            throw std::runtime_error("[KDTree::knn_search_async] `k` is too large. not support.");
        }
    }

    template <size_t MAX_DEPTH>
    sycl_utils::events dispatch_radius_k(const PointCloudShared& queries, const size_t max_k, const float radius,
                                         KNNResult& result, const std::vector<sycl::event>& depends,
                                         const TransformMatrix& transT, bool sorted) const {
        if (max_k == 1) {
            return radius_search_async<1, MAX_DEPTH>(queries.points_ptr(), queries.size(), max_k, radius, result,
                                                     depends, transT, sorted);
        } else if (max_k <= 10) {
            return radius_search_async<10, MAX_DEPTH>(queries.points_ptr(), queries.size(), max_k, radius, result,
                                                      depends, transT, sorted);
        } else if (max_k <= 20) {
            return radius_search_async<20, MAX_DEPTH>(queries.points_ptr(), queries.size(), max_k, radius, result,
                                                      depends, transT, sorted);
        } else if (max_k <= 30) {
            return radius_search_async<30, MAX_DEPTH>(queries.points_ptr(), queries.size(), max_k, radius, result,
                                                      depends, transT, sorted);
        } else if (max_k <= 40) {
            return radius_search_async<40, MAX_DEPTH>(queries.points_ptr(), queries.size(), max_k, radius, result,
                                                      depends, transT, sorted);
        } else if (max_k <= 50) {
            return radius_search_async<50, MAX_DEPTH>(queries.points_ptr(), queries.size(), max_k, radius, result,
                                                      depends, transT, sorted);
        } else if (max_k <= 100) {
            return radius_search_async<100, MAX_DEPTH>(queries.points_ptr(), queries.size(), max_k, radius, result,
                                                       depends, transT, sorted);
        } else {
            throw std::runtime_error("[KDTree::radius_search_async] `max_k` is too large. not support.");
        }
    }
    bool can_use_spatial_order(const PointType* queries, size_t query_size) const {
        return this->source_points_addr_ != 0 && query_size == this->points_.size() &&
               reinterpret_cast<uintptr_t>(queries) == this->source_points_addr_;
    }

    void prepare_result(KNNResult& result, size_t query_size, size_t k) const {
        if (result.indices == nullptr || result.distances == nullptr) {
            result.allocate(this->queue, query_size, k);
        } else {
            result.resize(query_size, k);
        }
    }

    size_t compute_search_work_group_size(size_t gpu_wg_cap = 128) const {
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

    size_t get_search_work_group_size() const { return this->search_wg_size_; }

    /// @brief Rebuild split-layout KDTree in TransferBuffer (pinned host / zero-copy) and async upload to device
    void rebuild_impl(const PointContainerShared& points, size_t leaf_threshold = 16, size_t num_threads = 0) {
        if (!this->upload_events_.evs.empty()) {
            this->upload_events_.wait_and_throw();
            this->upload_events_.evs.clear();
        }
        const size_t n = points.size();
        if (n == 0) {
            this->nodes_.clear();
            this->points_.clear();
            this->source_points_addr_ = 0;
            this->max_depth_ = 0;
            return;
        }
        if (n >= (1ULL << 30)) {
            throw std::overflow_error("[KDTree::rebuild_impl] point count exceeds 30-bit index capacity.");
        }

        const size_t effective_leaf_threshold = std::max<size_t>(1, leaf_threshold);
        const size_t total_nodes = detail::count_kd_nodes_split(n, effective_leaf_threshold);
        if (total_nodes >= (1ULL << 30)) {
            throw std::overflow_error("[KDTree::rebuild_impl] node count exceeds 30-bit index capacity.");
        }

        this->source_points_addr_ = 0;
        this->max_depth_ = detail::compute_kd_max_depth(n, effective_leaf_threshold);
        this->nodes_.resize(total_nodes);
        this->points_.resize(n);

        // Copy input points directly into the leaf point buffer (no temporary BuildPoint array)
        detail::KDLeafPoint* pts_ptr = this->points_.host_ptr();
        for (size_t i = 0; i < n; ++i) {
            const PointType& pt = points[i];
            pts_ptr[i] = detail::KDLeafPoint{pt[0], pt[1], pt[2], static_cast<int32_t>(i)};
        }

        const size_t worker_count = detail::resolve_build_thread_count(n, effective_leaf_threshold, num_threads);
        try {
            detail::build_tree_iterative_parallel(pts_ptr, this->nodes_.host_ptr(), static_cast<uint32_t>(n),
                                                  effective_leaf_threshold, worker_count);
        } catch (...) {
            this->nodes_.clear();
            this->points_.clear();
            this->source_points_addr_ = 0;
            this->max_depth_ = 0;
            throw;
        }
        this->upload_events_ += this->nodes_.sync_to_device_async();
        this->upload_events_ += this->points_.sync_to_device_async();
        this->source_points_addr_ = reinterpret_cast<uintptr_t>(points.data());
    }

    template <size_t MAX_K, size_t MAX_DEPTH, bool ApplyTransform, bool SpatialOrder = false, bool Sorted = false>
    sycl_utils::events knn_search_async_kernel(const PointType* queries, const size_t query_size, const size_t k,
                                               KNNResult& result, const std::vector<sycl::event>& depends,
                                               const TransformMatrix& transT) const {
        const size_t nodeCount = this->nodes_.size();
        const size_t work_group_size = this->get_search_work_group_size();
        const size_t global_size = sycl_utils::get_global_size(query_size, work_group_size);

        auto search_task = [&](sycl::handler& h) {
            const auto query_ptr = queries;
            const auto distance_ptr = result.distances->data();
            const auto index_ptr = result.indices->data();
            const auto nodes_ptr = this->nodes_.device_ptr();
            const auto points_ptr = this->points_.device_ptr();
            const auto trans_vec = eigen_utils::to_sycl_vec(transT);

            h.parallel_for(sycl::nd_range<1>(global_size, work_group_size), [=](sycl::nd_item<1> item) {
                const size_t tid = item.get_global_id(0);
                if (tid >= query_size) return;

                size_t queryIdx = tid;
                if constexpr (SpatialOrder) {
                    queryIdx = static_cast<size_t>(points_ptr[tid].idx);
                }

                float qx, qy, qz;
                if constexpr (ApplyTransform) {
                    detail::transform_query_xyz(query_ptr[queryIdx], trans_vec, qx, qy, qz);
                } else {
                    detail::extract_query_xyz(query_ptr[queryIdx], qx, qy, qz);
                }

                // Single far-side traversal stack
                detail::NodeEntry farStack[MAX_DEPTH];
                int32_t farStackPtr = 0;

                if constexpr (MAX_K == 1) {
                    float best_dist_sq = std::numeric_limits<float>::max();
                    int32_t best_idx = -1;

                    int32_t nodeIdx = (nodeCount > 0) ? 0 : -1;
                    while (nodeIdx >= 0) {
                        auto node = nodes_ptr[nodeIdx];
                        uint32_t tag = node.meta & 3U;
                        while (tag != detail::LEAF_TAG) {
                            const float q_coord = (tag == 0U) ? qx : ((tag == 1U) ? qy : qz);
                            const float diff = q_coord - node.split_val;
                            const int32_t leftNode = nodeIdx + 1;
                            const int32_t rightNode = static_cast<int32_t>(node.meta >> 2);
                            const int32_t nearerNode = (diff <= 0.0f) ? leftNode : rightNode;
                            const int32_t furtherNode = (diff <= 0.0f) ? rightNode : leftNode;
                            const float splitDistSq = diff * diff;

                            if (splitDistSq < best_dist_sq && farStackPtr < static_cast<int32_t>(MAX_DEPTH)) {
                                farStack[farStackPtr++] = {furtherNode, splitDistSq};
                            }
                            nodeIdx = nearerNode;
                            node = nodes_ptr[nodeIdx];
                            tag = node.meta & 3U;
                        }

                        const uint32_t leafStart = node.leaf_start;
                        const uint32_t leafCount = node.meta >> 2;
                        for (uint32_t li = 0; li < leafCount; ++li) {
                            const auto member = points_ptr[leafStart + li];
                            const float dx = qx - member.x;
                            const float dy = qy - member.y;
                            const float dz = qz - member.z;
                            const float dist_sq = sycl::fma(dz, dz, sycl::fma(dy, dy, dx * dx));
                            if (dist_sq < best_dist_sq) {
                                best_dist_sq = dist_sq;
                                best_idx = member.idx;
                            }
                        }

                        // Avoid `break` inside the pop loop to work around an AdaptiveCpp SSCP/NVPTX miscompile.
                        nodeIdx = -1;
                        while (nodeIdx < 0 && farStackPtr > 0) {
                            const detail::NodeEntry next = farStack[--farStackPtr];
                            if (next.dist_sq < best_dist_sq) {
                                nodeIdx = next.nodeIdx;
                            }
                        }
                    }

                    distance_ptr[queryIdx] = best_dist_sq;
                    index_ptr[queryIdx] = best_idx;
                } else {
                    detail::NodeEntry bestK[MAX_K];
                    std::fill(bestK, bestK + MAX_K, detail::NodeEntry{-1, std::numeric_limits<float>::max()});

                    float kth_dist_sq = std::numeric_limits<float>::max();
                    size_t found_num = 0;
                    size_t max_pos = 0;

                    int32_t nodeIdx = (nodeCount > 0) ? 0 : -1;
                    while (nodeIdx >= 0) {
                        auto node = nodes_ptr[nodeIdx];
                        uint32_t tag = node.meta & 3U;
                        while (tag != detail::LEAF_TAG) {
                            const float q_coord = (tag == 0U) ? qx : ((tag == 1U) ? qy : qz);
                            const float diff = q_coord - node.split_val;
                            const int32_t leftNode = nodeIdx + 1;
                            const int32_t rightNode = static_cast<int32_t>(node.meta >> 2);
                            const int32_t nearerNode = (diff <= 0.0f) ? leftNode : rightNode;
                            const int32_t furtherNode = (diff <= 0.0f) ? rightNode : leftNode;
                            const float splitDistSq = diff * diff;

                            if (splitDistSq < kth_dist_sq && farStackPtr < static_cast<int32_t>(MAX_DEPTH)) {
                                farStack[farStackPtr++] = {furtherNode, splitDistSq};
                            }
                            nodeIdx = nearerNode;
                            node = nodes_ptr[nodeIdx];
                            tag = node.meta & 3U;
                        }

                        const uint32_t leafStart = node.leaf_start;
                        const uint32_t leafCount = node.meta >> 2;
                        for (uint32_t li = 0; li < leafCount; ++li) {
                            const auto member = points_ptr[leafStart + li];
                            const float dx = qx - member.x;
                            const float dy = qy - member.y;
                            const float dz = qz - member.z;
                            const float dist_sq = sycl::fma(dz, dz, sycl::fma(dy, dy, dx * dx));
                            if (dist_sq < kth_dist_sq) {
                                if (found_num < k) {
                                    bestK[found_num++] = {member.idx, dist_sq};
                                    if (found_num == k) {
                                        detail::update_bestK_max(bestK, k, max_pos, kth_dist_sq);
                                    }
                                } else {
                                    bestK[max_pos] = {member.idx, dist_sq};
                                    detail::update_bestK_max(bestK, k, max_pos, kth_dist_sq);
                                }
                            }
                        }

                        // Avoid `break` inside the pop loop to work around an AdaptiveCpp SSCP/NVPTX miscompile.
                        nodeIdx = -1;
                        while (nodeIdx < 0 && farStackPtr > 0) {
                            const detail::NodeEntry next = farStack[--farStackPtr];
                            if (next.dist_sq < kth_dist_sq) {
                                nodeIdx = next.nodeIdx;
                            }
                        }
                    }

                    if constexpr (Sorted) {
                        detail::sort_bestK(bestK, found_num);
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
            if (!depends.empty()) {
                h.depends_on(depends);
            }
            if (!this->upload_events_.evs.empty()) {
                h.depends_on(this->upload_events_.evs);
            }
            search_task(h);
        });
        return events;
    }

    /// @brief async kNN search
    template <size_t MAX_K = 20, size_t MAX_DEPTH = 32>
    sycl_utils::events knn_search_async_impl(const PointType* queries, const size_t query_size, const size_t k,
                                             KNNResult& result,
                                             const std::vector<sycl::event>& depends = std::vector<sycl::event>(),
                                             const TransformMatrix& transT = TransformMatrix::Identity(),
                                             bool sorted = false) const {
        if (query_size == 0 || k == 0) {
            this->prepare_result(result, 0, 0);
            return sycl_utils::events();
        }
        if (MAX_K < k) {
            throw std::runtime_error("[KDTree::knn_search_async] template arg `MAX_K` must be larger than `k`.");
        }

        this->prepare_result(result, query_size, k);

        const bool apply_transform = !detail::is_identity_transform(transT);
        const bool spatial_order = !apply_transform && this->can_use_spatial_order(queries, query_size);
        if constexpr (MAX_K == 1) {
            if (apply_transform) {
                return knn_search_async_kernel<MAX_K, MAX_DEPTH, true, false, false>(queries, query_size, k, result,
                                                                                     depends, transT);
            }
            if (spatial_order) {
                return knn_search_async_kernel<MAX_K, MAX_DEPTH, false, true, false>(queries, query_size, k, result,
                                                                                     depends, transT);
            }
            return knn_search_async_kernel<MAX_K, MAX_DEPTH, false, false, false>(queries, query_size, k, result,
                                                                                  depends, transT);
        } else {
            if (apply_transform) {
                if (sorted) {
                    return knn_search_async_kernel<MAX_K, MAX_DEPTH, true, false, true>(queries, query_size, k, result,
                                                                                        depends, transT);
                }
                return knn_search_async_kernel<MAX_K, MAX_DEPTH, true, false, false>(queries, query_size, k, result,
                                                                                     depends, transT);
            }
            if (spatial_order) {
                if (sorted) {
                    return knn_search_async_kernel<MAX_K, MAX_DEPTH, false, true, true>(queries, query_size, k, result,
                                                                                        depends, transT);
                }
                return knn_search_async_kernel<MAX_K, MAX_DEPTH, false, true, false>(queries, query_size, k, result,
                                                                                     depends, transT);
            }
            if (sorted) {
                return knn_search_async_kernel<MAX_K, MAX_DEPTH, false, false, true>(queries, query_size, k, result,
                                                                                     depends, transT);
            }
            return knn_search_async_kernel<MAX_K, MAX_DEPTH, false, false, false>(queries, query_size, k, result,
                                                                                  depends, transT);
        }
    }

    template <size_t MAX_K, size_t MAX_DEPTH, bool ApplyTransform, bool SpatialOrder = false, bool Sorted = false>
    sycl_utils::events radius_search_async_kernel(const PointType* queries, const size_t query_size, const size_t max_k,
                                                  const float radius, KNNResult& result,
                                                  const std::vector<sycl::event>& depends,
                                                  const TransformMatrix& transT) const {
        const size_t nodeCount = this->nodes_.size();
        const size_t work_group_size = this->get_search_work_group_size();
        const size_t global_size = sycl_utils::get_global_size(query_size, work_group_size);

        auto search_task = [&](sycl::handler& h) {
            const auto query_ptr = queries;
            const auto distance_ptr = result.distances->data();
            const auto index_ptr = result.indices->data();
            const auto nodes_ptr = this->nodes_.device_ptr();
            const auto points_ptr = this->points_.device_ptr();
            const auto trans_vec = eigen_utils::to_sycl_vec(transT);
            const float radius_sq = radius * radius;

            h.parallel_for(sycl::nd_range<1>(global_size, work_group_size), [=](sycl::nd_item<1> item) {
                const size_t tid = item.get_global_id(0);
                if (tid >= query_size) return;

                size_t queryIdx = tid;
                if constexpr (SpatialOrder) {
                    queryIdx = static_cast<size_t>(points_ptr[tid].idx);
                }

                float qx, qy, qz;
                if constexpr (ApplyTransform) {
                    detail::transform_query_xyz(query_ptr[queryIdx], trans_vec, qx, qy, qz);
                } else {
                    detail::extract_query_xyz(query_ptr[queryIdx], qx, qy, qz);
                }

                // Single far-side traversal stack
                detail::NodeEntry farStack[MAX_DEPTH];
                int32_t farStackPtr = 0;

                if constexpr (MAX_K == 1) {
                    float best_dist_sq = std::numeric_limits<float>::max();
                    int32_t best_idx = -1;
                    float limit_dist_sq = radius_sq;

                    int32_t nodeIdx = (nodeCount > 0) ? 0 : -1;
                    while (nodeIdx >= 0) {
                        auto node = nodes_ptr[nodeIdx];
                        uint32_t tag = node.meta & 3U;
                        while (tag != detail::LEAF_TAG) {
                            const float q_coord = (tag == 0U) ? qx : ((tag == 1U) ? qy : qz);
                            const float diff = q_coord - node.split_val;
                            const int32_t leftNode = nodeIdx + 1;
                            const int32_t rightNode = static_cast<int32_t>(node.meta >> 2);
                            const int32_t nearerNode = (diff <= 0.0f) ? leftNode : rightNode;
                            const int32_t furtherNode = (diff <= 0.0f) ? rightNode : leftNode;
                            const float splitDistSq = diff * diff;

                            const bool searchFurther =
                                (best_idx >= 0) ? (splitDistSq < limit_dist_sq) : (splitDistSq <= limit_dist_sq);
                            if (searchFurther && farStackPtr < static_cast<int32_t>(MAX_DEPTH)) {
                                farStack[farStackPtr++] = {furtherNode, splitDistSq};
                            }
                            nodeIdx = nearerNode;
                            node = nodes_ptr[nodeIdx];
                            tag = node.meta & 3U;
                        }

                        const uint32_t leafStart = node.leaf_start;
                        const uint32_t leafCount = node.meta >> 2;
                        for (uint32_t li = 0; li < leafCount; ++li) {
                            const auto member = points_ptr[leafStart + li];
                            const float dx = qx - member.x;
                            const float dy = qy - member.y;
                            const float dz = qz - member.z;
                            const float dist_sq = sycl::fma(dz, dz, sycl::fma(dy, dy, dx * dx));
                            if (dist_sq <= limit_dist_sq && (dist_sq < best_dist_sq || best_idx < 0)) {
                                best_dist_sq = dist_sq;
                                best_idx = member.idx;
                                limit_dist_sq = dist_sq;
                            }
                        }

                        // Avoid `break` inside the pop loop to work around an AdaptiveCpp SSCP/NVPTX miscompile.
                        nodeIdx = -1;
                        while (nodeIdx < 0 && farStackPtr > 0) {
                            const detail::NodeEntry next = farStack[--farStackPtr];
                            if ((best_idx >= 0) ? (next.dist_sq < limit_dist_sq) : (next.dist_sq <= limit_dist_sq)) {
                                nodeIdx = next.nodeIdx;
                            }
                        }
                    }

                    distance_ptr[queryIdx] = best_dist_sq;
                    index_ptr[queryIdx] = best_idx;
                } else {
                    detail::NodeEntry bestK[MAX_K];
                    std::fill(bestK, bestK + MAX_K, detail::NodeEntry{-1, std::numeric_limits<float>::max()});

                    float kth_dist_sq = std::numeric_limits<float>::max();
                    float limit_dist_sq = radius_sq;
                    size_t found_num = 0;
                    size_t max_pos = 0;

                    int32_t nodeIdx = (nodeCount > 0) ? 0 : -1;
                    while (nodeIdx >= 0) {
                        auto node = nodes_ptr[nodeIdx];
                        uint32_t tag = node.meta & 3U;
                        while (tag != detail::LEAF_TAG) {
                            const float q_coord = (tag == 0U) ? qx : ((tag == 1U) ? qy : qz);
                            const float diff = q_coord - node.split_val;
                            const int32_t leftNode = nodeIdx + 1;
                            const int32_t rightNode = static_cast<int32_t>(node.meta >> 2);
                            const int32_t nearerNode = (diff <= 0.0f) ? leftNode : rightNode;
                            const int32_t furtherNode = (diff <= 0.0f) ? rightNode : leftNode;
                            const float splitDistSq = diff * diff;

                            const bool searchFurther =
                                (found_num == max_k) ? (splitDistSq < limit_dist_sq) : (splitDistSq <= limit_dist_sq);
                            if (searchFurther && farStackPtr < static_cast<int32_t>(MAX_DEPTH)) {
                                farStack[farStackPtr++] = {furtherNode, splitDistSq};
                            }
                            nodeIdx = nearerNode;
                            node = nodes_ptr[nodeIdx];
                            tag = node.meta & 3U;
                        }

                        const uint32_t leafStart = node.leaf_start;
                        const uint32_t leafCount = node.meta >> 2;
                        for (uint32_t li = 0; li < leafCount; ++li) {
                            const auto member = points_ptr[leafStart + li];
                            const float dx = qx - member.x;
                            const float dy = qy - member.y;
                            const float dz = qz - member.z;
                            const float dist_sq = sycl::fma(dz, dz, sycl::fma(dy, dy, dx * dx));
                            if (dist_sq <= limit_dist_sq && (found_num < max_k || dist_sq < kth_dist_sq)) {
                                if (found_num < max_k) {
                                    bestK[found_num++] = {member.idx, dist_sq};
                                    if (found_num == max_k) {
                                        detail::update_bestK_max(bestK, max_k, max_pos, kth_dist_sq);
                                        limit_dist_sq = sycl::fmin(kth_dist_sq, radius_sq);
                                    }
                                } else {
                                    bestK[max_pos] = {member.idx, dist_sq};
                                    detail::update_bestK_max(bestK, max_k, max_pos, kth_dist_sq);
                                    limit_dist_sq = sycl::fmin(kth_dist_sq, radius_sq);
                                }
                            }
                        }

                        // Avoid `break` inside the pop loop to work around an AdaptiveCpp SSCP/NVPTX miscompile.
                        nodeIdx = -1;
                        while (nodeIdx < 0 && farStackPtr > 0) {
                            const detail::NodeEntry next = farStack[--farStackPtr];
                            if ((found_num == max_k) ? (next.dist_sq < limit_dist_sq)
                                                     : (next.dist_sq <= limit_dist_sq)) {
                                nodeIdx = next.nodeIdx;
                            }
                        }
                    }

                    if constexpr (Sorted) {
                        detail::sort_bestK(bestK, found_num);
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
            if (!depends.empty()) {
                h.depends_on(depends);
            }
            if (!this->upload_events_.evs.empty()) {
                h.depends_on(this->upload_events_.evs);
            }
            search_task(h);
        });
        return events;
    }

    /// @brief async radius search
    template <size_t MAX_K = 20, size_t MAX_DEPTH = 32>
    sycl_utils::events radius_search_async_impl(const PointType* queries, const size_t query_size, const size_t max_k,
                                                const float radius, KNNResult& result,
                                                const std::vector<sycl::event>& depends = std::vector<sycl::event>(),
                                                const TransformMatrix& transT = TransformMatrix::Identity(),
                                                bool sorted = false) const {
        if (std::isnan(radius) || radius < 0.0f) {
            throw std::invalid_argument("[KDTree::radius_search_async] radius must be non-negative and non-NaN.");
        }
        if (query_size == 0 || max_k == 0) {
            this->prepare_result(result, 0, 0);
            return sycl_utils::events();
        }
        if (MAX_K < max_k) {
            throw std::runtime_error("[KDTree::radius_search_async] template arg `MAX_K` must be larger than `max_k`.");
        }

        this->prepare_result(result, query_size, max_k);

        const bool apply_transform = !detail::is_identity_transform(transT);
        const bool spatial_order = !apply_transform && this->can_use_spatial_order(queries, query_size);
        if constexpr (MAX_K == 1) {
            if (apply_transform) {
                return radius_search_async_kernel<MAX_K, MAX_DEPTH, true, false, false>(queries, query_size, max_k,
                                                                                        radius, result, depends, transT);
            }
            if (spatial_order) {
                return radius_search_async_kernel<MAX_K, MAX_DEPTH, false, true, false>(queries, query_size, max_k,
                                                                                        radius, result, depends, transT);
            }
            return radius_search_async_kernel<MAX_K, MAX_DEPTH, false, false, false>(queries, query_size, max_k,
                                                                                     radius, result, depends, transT);
        } else {
            if (apply_transform) {
                if (sorted) {
                    return radius_search_async_kernel<MAX_K, MAX_DEPTH, true, false, true>(
                        queries, query_size, max_k, radius, result, depends, transT);
                }
                return radius_search_async_kernel<MAX_K, MAX_DEPTH, true, false, false>(
                    queries, query_size, max_k, radius, result, depends, transT);
            }
            if (spatial_order) {
                if (sorted) {
                    return radius_search_async_kernel<MAX_K, MAX_DEPTH, false, true, true>(
                        queries, query_size, max_k, radius, result, depends, transT);
                }
                return radius_search_async_kernel<MAX_K, MAX_DEPTH, false, true, false>(
                    queries, query_size, max_k, radius, result, depends, transT);
            }
            if (sorted) {
                return radius_search_async_kernel<MAX_K, MAX_DEPTH, false, false, true>(
                    queries, query_size, max_k, radius, result, depends, transT);
            }
            return radius_search_async_kernel<MAX_K, MAX_DEPTH, false, false, false>(
                queries, query_size, max_k, radius, result, depends, transT);
        }
    }
};

}  // namespace knn

}  // namespace algorithms

}  // namespace sycl_points
