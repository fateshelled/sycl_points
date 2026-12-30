#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "sycl_points/algorithms/common/transform.hpp"
#include "sycl_points/algorithms/common/voxel_constants.hpp"
#include "sycl_points/points/point_cloud.hpp"
#include "sycl_points/utils/eigen_utils.hpp"
#include "sycl_points/utils/sycl_utils.hpp"
#include "sycl_points/utils/usm_buffer.hpp"

namespace sycl_points::algorithms::localization {

namespace voxel_detail {

/// @brief Mix a voxel key for open addressing.
SYCL_EXTERNAL inline uint64_t hash_voxel_key(uint64_t key) { return filter::kernel::hash_voxel_key(key); }

/// @brief Test whether a voxel key is in the table.
/// @note The table has at least twice as many slots as occupied voxels.
SYCL_EXTERNAL inline bool is_voxel_occupied(const uint64_t* keys, uint64_t mask, uint64_t key) {
    constexpr int max_probe = 32;
    uint64_t slot = hash_voxel_key(key) & mask;
    for (int probe = 0; probe < max_probe; ++probe) {
        const uint64_t stored = keys[slot];
        if (stored == key) {
            return true;
        }
        if (stored == VoxelConstants::invalid_coord) {
            return false;
        }
        slot = (slot + 1) & mask;
    }
    return false;
}

/// @brief Voxel coordinate in the offset encoding that the device uses.
struct HostVoxelCoord {
    int64_t x = 0;
    int64_t y = 0;
    int64_t z = 0;
};

/// @brief Compute a voxel coordinate on the host with the device encoding.
/// @return False if the point is not finite or the coordinate is out of range.
inline bool compute_voxel_coord_host(const PointType& point, float voxel_size_inv, HostVoxelCoord& coord) {
    if (!std::isfinite(point.x()) || !std::isfinite(point.y()) || !std::isfinite(point.z())) {
        return false;
    }
    coord.x = static_cast<int64_t>(std::floor(point.x() * voxel_size_inv)) + VoxelConstants::coord_offset;
    coord.y = static_cast<int64_t>(std::floor(point.y() * voxel_size_inv)) + VoxelConstants::coord_offset;
    coord.z = static_cast<int64_t>(std::floor(point.z() * voxel_size_inv)) + VoxelConstants::coord_offset;
    return 0 <= coord.x && coord.x <= VoxelConstants::coord_bit_mask &&  //
           0 <= coord.y && coord.y <= VoxelConstants::coord_bit_mask &&  //
           0 <= coord.z && coord.z <= VoxelConstants::coord_bit_mask;
}

/// @brief Encode a voxel coordinate as the device key.
inline uint64_t encode_voxel_key(int64_t x, int64_t y, int64_t z) {
    return (static_cast<uint64_t>(x) << (VoxelConstants::coord_bit_size * CartesianCoordComponent::X)) |
           (static_cast<uint64_t>(y) << (VoxelConstants::coord_bit_size * CartesianCoordComponent::Y)) |
           (static_cast<uint64_t>(z) << (VoxelConstants::coord_bit_size * CartesianCoordComponent::Z));
}

inline size_t next_power_of_two(size_t value) {
    size_t result = 16;
    while (result < value) {
        if (result > std::numeric_limits<size_t>::max() / 2) {
            throw std::overflow_error("[VoxelOccupancyMap] capacity overflow");
        }
        result *= 2;
    }
    return result;
}

}  // namespace voxel_detail

/// @brief Multi-resolution voxel occupancy map that scores poses by occupied-voxel hits.
/// @note The score of a pose is the number of query points whose transformed voxel is occupied.
///       Each occupied voxel also marks its seven negative neighbors, as in 3D-BBS.
///       Thus a coarser level keeps an upper bound of the scores of its child nodes.
///       Levels whose bounding volume fits within @ref kMaxDenseBitsetBytes use a dense 3D bitset in
///       device USM; larger levels fall back to an open-addressing hash table in device USM with AABB culling.
class VoxelOccupancyMap {
public:
    using Ptr = std::shared_ptr<VoxelOccupancyMap>;
    using ConstPtr = std::shared_ptr<const VoxelOccupancyMap>;

    static constexpr size_t kMaxDenseBitsetBytes = 4ULL * 1024ULL * 1024ULL;  // 4 MB

    /// @brief Compact 3x4 row-major affine matrix with pre-scaled voxel_size_inv (and optional grid offset).
    struct Affine3x4 {
        float m[12];
    };

    /// @brief Read-only metadata describing the storage mode and voxel AABB of one level.
    struct LevelGridInfo {
        bool use_dense = false;
        int32_t min_x = 0;
        int32_t min_y = 0;
        int32_t min_z = 0;
        uint32_t dim_x = 0;
        uint32_t dim_y = 0;
        uint32_t dim_z = 0;
    };

    /// @brief Construct an empty map with one voxel size for each level.
    /// @param queue SYCL queue.
    /// @param voxel_sizes Voxel size of each level.
    VoxelOccupancyMap(const sycl_utils::DeviceQueue& queue, std::vector<float> voxel_sizes)
        : queue_(queue), voxel_sizes_(std::move(voxel_sizes)) {
        if (this->voxel_sizes_.empty()) {
            throw std::invalid_argument("[VoxelOccupancyMap] empty voxel size list");
        }
        this->voxel_size_inv_.resize(this->voxel_sizes_.size());
        this->levels_.reserve(this->voxel_sizes_.size());
        for (size_t level = 0; level < this->voxel_sizes_.size(); ++level) {
            const float size = this->voxel_sizes_[level];
            if (!std::isfinite(size) || size <= 0.0f) {
                throw std::invalid_argument("[VoxelOccupancyMap] invalid voxel size");
            }
            this->voxel_size_inv_[level] = 1.0f / size;
            this->levels_.emplace_back(this->queue_);
        }
    }

    /// @brief Build the occupancy grids from the target points.
    /// @throws std::invalid_argument if the cloud is empty or contains non-finite points.
    void set_target(const PointCloudShared& cloud) {
        if (!cloud.points || cloud.size() == 0) {
            throw std::invalid_argument("[VoxelOccupancyMap] empty cloud");
        }
        const size_t n_pts = cloud.size();
        if (n_pts > std::numeric_limits<size_t>::max() / 8) {
            throw std::overflow_error("[VoxelOccupancyMap] key count overflow");
        }
        for (size_t i = 0; i < n_pts; ++i) {
            if (!(*cloud.points)[i].allFinite()) {
                throw std::invalid_argument("[VoxelOccupancyMap] non-finite point");
            }
        }

        std::vector<int32_t> coords_x;
        std::vector<int32_t> coords_y;
        std::vector<int32_t> coords_z;
        coords_x.reserve(n_pts);
        coords_y.reserve(n_pts);
        coords_z.reserve(n_pts);

        std::vector<uint32_t> host_bits;
        std::vector<uint64_t> host_keys;
        std::vector<uint64_t> host_table;

        for (size_t level = 0; level < this->voxel_sizes_.size(); ++level) {
            const float inv = this->voxel_size_inv_[level];
            coords_x.clear();
            coords_y.clear();
            coords_z.clear();

            int64_t raw_min_x = std::numeric_limits<int64_t>::max();
            int64_t raw_min_y = std::numeric_limits<int64_t>::max();
            int64_t raw_min_z = std::numeric_limits<int64_t>::max();
            int64_t raw_max_x = std::numeric_limits<int64_t>::lowest();
            int64_t raw_max_y = std::numeric_limits<int64_t>::lowest();
            int64_t raw_max_z = std::numeric_limits<int64_t>::lowest();

            for (size_t i = 0; i < n_pts; ++i) {
                const PointType& point = (*cloud.points)[i];
                voxel_detail::HostVoxelCoord coord;
                if (!voxel_detail::compute_voxel_coord_host(point, inv, coord)) {
                    continue;
                }
                const int64_t ux = coord.x - VoxelConstants::coord_offset;
                const int64_t uy = coord.y - VoxelConstants::coord_offset;
                const int64_t uz = coord.z - VoxelConstants::coord_offset;
                coords_x.push_back(static_cast<int32_t>(ux));
                coords_y.push_back(static_cast<int32_t>(uy));
                coords_z.push_back(static_cast<int32_t>(uz));
                raw_min_x = std::min(raw_min_x, std::max<int64_t>(-VoxelConstants::coord_offset, ux - 1));
                raw_min_y = std::min(raw_min_y, std::max<int64_t>(-VoxelConstants::coord_offset, uy - 1));
                raw_min_z = std::min(raw_min_z, std::max<int64_t>(-VoxelConstants::coord_offset, uz - 1));
                raw_max_x = std::max(raw_max_x, ux);
                raw_max_y = std::max(raw_max_y, uy);
                raw_max_z = std::max(raw_max_z, uz);
            }

            auto& lvl = this->levels_[level];
            if (coords_x.empty()) {
                lvl.use_dense = true;
                lvl.min_x = lvl.min_y = lvl.min_z = 0;
                lvl.dim_x = lvl.dim_y = lvl.dim_z = 0;
                lvl.hash_mask = 0;
                lvl.occupied_voxels = 0;
                lvl.bits.clear();
                lvl.hash_keys.clear();
                continue;
            }

            const uint64_t span_x = static_cast<uint64_t>(raw_max_x - raw_min_x + 1);
            const uint64_t span_y = static_cast<uint64_t>(raw_max_y - raw_min_y + 1);
            const uint64_t span_z = static_cast<uint64_t>(raw_max_z - raw_min_z + 1);
            const bool fits_u32 = span_x <= std::numeric_limits<uint32_t>::max() &&
                                  span_y <= std::numeric_limits<uint32_t>::max() &&
                                  span_z <= std::numeric_limits<uint32_t>::max();
            bool use_dense = false;
            uint64_t total_voxels = 0;
            constexpr uint64_t max_dense_bits = kMaxDenseBitsetBytes * 8ULL;
            if (fits_u32 && span_x > 0 && span_x <= max_dense_bits && span_y > 0 &&
                span_y <= max_dense_bits / span_x) {
                const uint64_t xy = span_x * span_y;
                if (xy > 0 && span_z > 0 && span_z <= max_dense_bits / xy) {
                    total_voxels = xy * span_z;
                    use_dense = true;
                }
            }

            lvl.min_x = static_cast<int32_t>(raw_min_x);
            lvl.min_y = static_cast<int32_t>(raw_min_y);
            lvl.min_z = static_cast<int32_t>(raw_min_z);
            lvl.dim_x = static_cast<uint32_t>(span_x);
            lvl.dim_y = static_cast<uint32_t>(span_y);
            lvl.dim_z = static_cast<uint32_t>(span_z);

            if (use_dense) {
                lvl.use_dense = true;
                const size_t num_words = static_cast<size_t>((total_voxels + 31ULL) / 32ULL);
                host_bits.assign(num_words, 0U);
                const uint32_t dx_dim = lvl.dim_x;
                const uint32_t dy_dim = lvl.dim_y;
                const int32_t min_x = lvl.min_x;
                const int32_t min_y = lvl.min_y;
                const int32_t min_z = lvl.min_z;

                // 3D-BBS inflates each occupied voxel by one cell toward the negative side.
                // The branch offsets are non-negative, so this keeps the parent upper bound valid.
                for (size_t i = 0; i < coords_x.size(); ++i) {
                    const int32_t bx = coords_x[i] - min_x;
                    const int32_t by = coords_y[i] - min_y;
                    const int32_t bz = coords_z[i] - min_z;
                    for (int32_t dz = 0; dz >= -1; --dz) {
                        const int32_t rz = bz + dz;
                        if (rz < 0) continue;
                        const size_t z_off = static_cast<size_t>(rz) * dy_dim;
                        for (int32_t dy = 0; dy >= -1; --dy) {
                            const int32_t ry = by + dy;
                            if (ry < 0) continue;
                            const size_t zy_off = (z_off + static_cast<size_t>(ry)) * dx_dim;
                            for (int32_t dx = 0; dx >= -1; --dx) {
                                const int32_t rx = bx + dx;
                                if (rx < 0) continue;
                                const size_t bit_idx = zy_off + static_cast<size_t>(rx);
                                host_bits[bit_idx >> 5] |= (1U << (bit_idx & 31U));
                            }
                        }
                    }
                }
                size_t occ = 0;
                for (const uint32_t w : host_bits) {
                    occ += static_cast<size_t>(__builtin_popcount(w));
                }
                lvl.occupied_voxels = occ;
                lvl.hash_mask = 0;
                lvl.hash_keys.clear();
                lvl.bits.upload(host_bits.data(), num_words);
            } else {
                lvl.use_dense = false;
                host_keys.clear();
                host_keys.reserve(coords_x.size() * 8);
                for (size_t i = 0; i < coords_x.size(); ++i) {
                    const int64_t cx = static_cast<int64_t>(coords_x[i]) + VoxelConstants::coord_offset;
                    const int64_t cy = static_cast<int64_t>(coords_y[i]) + VoxelConstants::coord_offset;
                    const int64_t cz = static_cast<int64_t>(coords_z[i]) + VoxelConstants::coord_offset;
                    for (int dx = 0; dx >= -1; --dx) {
                        if (cx + dx < 0) continue;
                        for (int dy = 0; dy >= -1; --dy) {
                            if (cy + dy < 0) continue;
                            for (int dz = 0; dz >= -1; --dz) {
                                if (cz + dz < 0) continue;
                                host_keys.push_back(voxel_detail::encode_voxel_key(cx + dx, cy + dy, cz + dz));
                            }
                        }
                    }
                }
                std::sort(host_keys.begin(), host_keys.end());
                host_keys.erase(std::unique(host_keys.begin(), host_keys.end()), host_keys.end());
                if (host_keys.size() > std::numeric_limits<size_t>::max() / 2) {
                    throw std::overflow_error("[VoxelOccupancyMap] table capacity overflow");
                }
                const size_t capacity = voxel_detail::next_power_of_two(std::max<size_t>(16, host_keys.size() * 2));
                const uint64_t mask = static_cast<uint64_t>(capacity - 1);
                host_table.assign(capacity, VoxelConstants::invalid_coord);
                for (const uint64_t key : host_keys) {
                    size_t slot = static_cast<size_t>(voxel_detail::hash_voxel_key(key)) & static_cast<size_t>(mask);
                    while (host_table[slot] != VoxelConstants::invalid_coord && host_table[slot] != key) {
                        slot = (slot + 1) & static_cast<size_t>(mask);
                    }
                    host_table[slot] = key;
                }
                lvl.hash_mask = mask;
                lvl.occupied_voxels = host_keys.size();
                lvl.bits.clear();
                lvl.hash_keys.upload(host_table.data(), capacity);
            }
        }
        this->target_size_ = n_pts;
    }

    /// @brief Score candidate poses using pre-scaled Affine3x4 transforms on device-accessible pointers.
    /// @note Thread-safe on a const map (uses no mutable member state).
    sycl_utils::events score_device_async(const sycl::float4* device_queries, size_t query_size,
                                          const Affine3x4* device_transforms, size_t candidates, size_t level,
                                          uint32_t* device_counts,
                                          const std::vector<sycl::event>& depends = {}) const {
        if (level >= this->levels_.size()) {
            throw std::out_of_range("[VoxelOccupancyMap] level out of range");
        }
        sycl_utils::events events;
        if (candidates == 0) {
            events.evs = depends;
            return events;
        }
        const auto& lvl = this->levels_[level];
        if (query_size == 0 || lvl.occupied_voxels == 0) {
            events += this->queue_.ptr->memset(device_counts, 0, candidates * sizeof(uint32_t), depends);
            return events;
        }
        if (query_size > std::numeric_limits<uint32_t>::max()) {
            throw std::overflow_error("[VoxelOccupancyMap] query size overflow");
        }

        const size_t group_size = this->choose_group_size(candidates);
        if (candidates > std::numeric_limits<size_t>::max() / group_size) {
            throw std::overflow_error("[VoxelOccupancyMap] launch size overflow");
        }

        const uint32_t dim_x = lvl.dim_x;
        const uint32_t dim_y = lvl.dim_y;
        const uint32_t dim_z = lvl.dim_z;
        if (lvl.use_dense) {
            const uint32_t* bits_ptr = lvl.bits.data();
            events += this->queue_.ptr->submit([&](sycl::handler& h) {
                h.depends_on(depends);
                h.parallel_for(sycl::nd_range<1>(candidates * group_size, group_size), [=](sycl::nd_item<1> item) {
                    const size_t candidate = item.get_group(0);
                    const size_t lane = item.get_local_id(0);
                    const Affine3x4 t = device_transforms[candidate];
                    const float m0 = t.m[0], m1 = t.m[1], m2 = t.m[2], m3 = t.m[3];
                    const float m4 = t.m[4], m5 = t.m[5], m6 = t.m[6], m7 = t.m[7];
                    const float m8 = t.m[8], m9 = t.m[9], m10 = t.m[10], m11 = t.m[11];

                    uint32_t local_count = 0;
                    for (size_t q = lane; q < query_size; q += group_size) {
                        const sycl::float4 p = device_queries[q];
                        const float px = p.x(), py = p.y(), pz = p.z();
                        const float gx = sycl::fma(m0, px, sycl::fma(m1, py, sycl::fma(m2, pz, m3)));
                        const float gy = sycl::fma(m4, px, sycl::fma(m5, py, sycl::fma(m6, pz, m7)));
                        const float gz = sycl::fma(m8, px, sycl::fma(m9, py, sycl::fma(m10, pz, m11)));
                        const int32_t ix = static_cast<int32_t>(sycl::floor(gx));
                        const int32_t iy = static_cast<int32_t>(sycl::floor(gy));
                        const int32_t iz = static_cast<int32_t>(sycl::floor(gz));
                        if (static_cast<uint32_t>(ix) < dim_x && static_cast<uint32_t>(iy) < dim_y &&
                            static_cast<uint32_t>(iz) < dim_z) {
                            const size_t bit_idx =
                                (static_cast<size_t>(iz) * dim_y + static_cast<size_t>(iy)) * dim_x +
                                static_cast<size_t>(ix);
                            local_count += (bits_ptr[bit_idx >> 5] >> (bit_idx & 31U)) & 1U;
                        }
                    }
                    const uint32_t total =
                        sycl::reduce_over_group(item.get_group(), local_count, sycl::plus<uint32_t>());
                    if (lane == 0) {
                        device_counts[candidate] = total;
                    }
                });
            });
        } else {
            const uint64_t* key_ptr = lvl.hash_keys.data();
            const uint64_t mask = lvl.hash_mask;
            const int32_t min_x = lvl.min_x;
            const int32_t min_y = lvl.min_y;
            const int32_t min_z = lvl.min_z;
            events += this->queue_.ptr->submit([&](sycl::handler& h) {
                h.depends_on(depends);
                h.parallel_for(sycl::nd_range<1>(candidates * group_size, group_size), [=](sycl::nd_item<1> item) {
                    const size_t candidate = item.get_group(0);
                    const size_t lane = item.get_local_id(0);
                    const Affine3x4 t = device_transforms[candidate];
                    const float m0 = t.m[0], m1 = t.m[1], m2 = t.m[2], m3 = t.m[3];
                    const float m4 = t.m[4], m5 = t.m[5], m6 = t.m[6], m7 = t.m[7];
                    const float m8 = t.m[8], m9 = t.m[9], m10 = t.m[10], m11 = t.m[11];

                    uint32_t local_count = 0;
                    for (size_t q = lane; q < query_size; q += group_size) {
                        const sycl::float4 p = device_queries[q];
                        const float px = p.x(), py = p.y(), pz = p.z();
                        const float gx = sycl::fma(m0, px, sycl::fma(m1, py, sycl::fma(m2, pz, m3)));
                        const float gy = sycl::fma(m4, px, sycl::fma(m5, py, sycl::fma(m6, pz, m7)));
                        const float gz = sycl::fma(m8, px, sycl::fma(m9, py, sycl::fma(m10, pz, m11)));
                        const int32_t ix = static_cast<int32_t>(sycl::floor(gx));
                        const int32_t iy = static_cast<int32_t>(sycl::floor(gy));
                        const int32_t iz = static_cast<int32_t>(sycl::floor(gz));
                        if (static_cast<uint32_t>(ix - min_x) < dim_x && static_cast<uint32_t>(iy - min_y) < dim_y &&
                            static_cast<uint32_t>(iz - min_z) < dim_z) {
                            const int64_t cx = static_cast<int64_t>(ix) + VoxelConstants::coord_offset;
                            const int64_t cy = static_cast<int64_t>(iy) + VoxelConstants::coord_offset;
                            const int64_t cz = static_cast<int64_t>(iz) + VoxelConstants::coord_offset;
                            const uint64_t key =
                                (static_cast<uint64_t>(cx) << (VoxelConstants::coord_bit_size * 0)) |
                                (static_cast<uint64_t>(cy) << (VoxelConstants::coord_bit_size * 1)) |
                                (static_cast<uint64_t>(cz) << (VoxelConstants::coord_bit_size * 2));
                            local_count += static_cast<uint32_t>(voxel_detail::is_voxel_occupied(key_ptr, mask, key));
                        }
                    }
                    const uint32_t total =
                        sycl::reduce_over_group(item.get_group(), local_count, sycl::plus<uint32_t>());
                    if (lane == 0) {
                        device_counts[candidate] = total;
                    }
                });
            });
        }
        return events;
    }

    /// @brief Score 2x2x2 translation blocks sharing the same rotation.
    ///        Writes 8 counts per block to `device_counts_8x[b * 8 + dx + dy * 2 + dz * 4]`.
    /// @note Thread-safe on a const map (uses no mutable member state).
    sycl_utils::events score_block8_device_async(const sycl::float4* device_queries, size_t query_size,
                                                 const Affine3x4* device_block_transforms, size_t num_blocks,
                                                 size_t level, uint32_t* device_counts_8x,
                                                 const std::vector<sycl::event>& depends = {}) const {
        if (level >= this->levels_.size()) {
            throw std::out_of_range("[VoxelOccupancyMap] level out of range");
        }
        sycl_utils::events events;
        if (num_blocks == 0) {
            events.evs = depends;
            return events;
        }
        const auto& lvl = this->levels_[level];
        if (query_size == 0 || lvl.occupied_voxels == 0) {
            events += this->queue_.ptr->memset(device_counts_8x, 0, num_blocks * 8U * sizeof(uint32_t), depends);
            return events;
        }
        if (query_size > std::numeric_limits<uint32_t>::max()) {
            throw std::overflow_error("[VoxelOccupancyMap] query size overflow");
        }

        const size_t group_size = this->choose_group_size(num_blocks);
        if (num_blocks > std::numeric_limits<size_t>::max() / group_size) {
            throw std::overflow_error("[VoxelOccupancyMap] launch size overflow");
        }

        const uint32_t dim_x = lvl.dim_x;
        const uint32_t dim_y = lvl.dim_y;
        const uint32_t dim_z = lvl.dim_z;
        if (lvl.use_dense) {
            const uint32_t* bits_ptr = lvl.bits.data();
            events += this->queue_.ptr->submit([&](sycl::handler& h) {
                h.depends_on(depends);
                h.parallel_for(sycl::nd_range<1>(num_blocks * group_size, group_size), [=](sycl::nd_item<1> item) {
                    const size_t block = item.get_group(0);
                    const size_t lane = item.get_local_id(0);
                    const Affine3x4 t = device_block_transforms[block];
                    const float m0 = t.m[0], m1 = t.m[1], m2 = t.m[2], m3 = t.m[3];
                    const float m4 = t.m[4], m5 = t.m[5], m6 = t.m[6], m7 = t.m[7];
                    const float m8 = t.m[8], m9 = t.m[9], m10 = t.m[10], m11 = t.m[11];

                    uint32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                    uint32_t c4 = 0, c5 = 0, c6 = 0, c7 = 0;
                    const size_t stride_z = static_cast<size_t>(dim_x) * dim_y;

                    for (size_t q = lane; q < query_size; q += group_size) {
                        const sycl::float4 p = device_queries[q];
                        const float px = p.x(), py = p.y(), pz = p.z();
                        const float gx = sycl::fma(m0, px, sycl::fma(m1, py, sycl::fma(m2, pz, m3)));
                        const float gy = sycl::fma(m4, px, sycl::fma(m5, py, sycl::fma(m6, pz, m7)));
                        const float gz = sycl::fma(m8, px, sycl::fma(m9, py, sycl::fma(m10, pz, m11)));
                        const int32_t ix = static_cast<int32_t>(sycl::floor(gx));
                        const int32_t iy = static_cast<int32_t>(sycl::floor(gy));
                        const int32_t iz = static_cast<int32_t>(sycl::floor(gz));

                        if (ix >= -1 && iy >= -1 && iz >= -1 && ix < static_cast<int32_t>(dim_x) &&
                            iy < static_cast<int32_t>(dim_y) && iz < static_cast<int32_t>(dim_z)) {
                            if (ix >= 0 && iy >= 0 && iz >= 0 && static_cast<uint32_t>(ix + 1) < dim_x &&
                                static_cast<uint32_t>(iy + 1) < dim_y && static_cast<uint32_t>(iz + 1) < dim_z) {
                                // Fast interior path: 4 row reads cover all 8 shifts.
                                const size_t row00 =
                                    (static_cast<size_t>(iz) * dim_y + static_cast<size_t>(iy)) * dim_x +
                                    static_cast<size_t>(ix);
                                const size_t row01 = row00 + dim_x;
                                const size_t row10 = row00 + stride_z;
                                const size_t row11 = row01 + stride_z;

                                auto test_pair = [&](size_t idx, uint32_t& a0, uint32_t& a1) {
                                    const size_t word_idx = idx >> 5;
                                    const uint32_t bit = static_cast<uint32_t>(idx & 31U);
                                    const uint32_t w = bits_ptr[word_idx];
                                    a0 += (w >> bit) & 1U;
                                    if (bit < 31U) {
                                        a1 += (w >> (bit + 1U)) & 1U;
                                    } else {
                                        a1 += bits_ptr[word_idx + 1] & 1U;
                                    }
                                };
                                test_pair(row00, c0, c1);
                                test_pair(row01, c2, c3);
                                test_pair(row10, c4, c5);
                                test_pair(row11, c6, c7);
                            } else {
                                auto test_single = [&](int32_t x, int32_t y, int32_t z) -> uint32_t {
                                    if (static_cast<uint32_t>(x) < dim_x && static_cast<uint32_t>(y) < dim_y &&
                                        static_cast<uint32_t>(z) < dim_z) {
                                        const size_t idx =
                                            (static_cast<size_t>(z) * dim_y + static_cast<size_t>(y)) * dim_x +
                                            static_cast<size_t>(x);
                                        return (bits_ptr[idx >> 5] >> (idx & 31U)) & 1U;
                                    }
                                    return 0U;
                                };
                                c0 += test_single(ix, iy, iz);
                                c1 += test_single(ix + 1, iy, iz);
                                c2 += test_single(ix, iy + 1, iz);
                                c3 += test_single(ix + 1, iy + 1, iz);
                                c4 += test_single(ix, iy, iz + 1);
                                c5 += test_single(ix + 1, iy, iz + 1);
                                c6 += test_single(ix, iy + 1, iz + 1);
                                c7 += test_single(ix + 1, iy + 1, iz + 1);
                            }
                        }
                    }

                    auto grp = item.get_group();
                    const uint32_t t0 = sycl::reduce_over_group(grp, c0, sycl::plus<uint32_t>());
                    const uint32_t t1 = sycl::reduce_over_group(grp, c1, sycl::plus<uint32_t>());
                    const uint32_t t2 = sycl::reduce_over_group(grp, c2, sycl::plus<uint32_t>());
                    const uint32_t t3 = sycl::reduce_over_group(grp, c3, sycl::plus<uint32_t>());
                    const uint32_t t4 = sycl::reduce_over_group(grp, c4, sycl::plus<uint32_t>());
                    const uint32_t t5 = sycl::reduce_over_group(grp, c5, sycl::plus<uint32_t>());
                    const uint32_t t6 = sycl::reduce_over_group(grp, c6, sycl::plus<uint32_t>());
                    const uint32_t t7 = sycl::reduce_over_group(grp, c7, sycl::plus<uint32_t>());
                    if (lane == 0) {
                        uint32_t* out = device_counts_8x + block * 8U;
                        out[0] = t0;
                        out[1] = t1;
                        out[2] = t2;
                        out[3] = t3;
                        out[4] = t4;
                        out[5] = t5;
                        out[6] = t6;
                        out[7] = t7;
                    }
                });
            });
        } else {
            const uint64_t* key_ptr = lvl.hash_keys.data();
            const uint64_t mask = lvl.hash_mask;
            const int32_t min_x = lvl.min_x;
            const int32_t min_y = lvl.min_y;
            const int32_t min_z = lvl.min_z;
            events += this->queue_.ptr->submit([&](sycl::handler& h) {
                h.depends_on(depends);
                h.parallel_for(sycl::nd_range<1>(num_blocks * group_size, group_size), [=](sycl::nd_item<1> item) {
                    const size_t block = item.get_group(0);
                    const size_t lane = item.get_local_id(0);
                    const Affine3x4 t = device_block_transforms[block];
                    const float m0 = t.m[0], m1 = t.m[1], m2 = t.m[2], m3 = t.m[3];
                    const float m4 = t.m[4], m5 = t.m[5], m6 = t.m[6], m7 = t.m[7];
                    const float m8 = t.m[8], m9 = t.m[9], m10 = t.m[10], m11 = t.m[11];

                    uint32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                    uint32_t c4 = 0, c5 = 0, c6 = 0, c7 = 0;

                    auto test_hash = [&](int32_t x, int32_t y, int32_t z) -> uint32_t {
                        if (static_cast<uint32_t>(x - min_x) < dim_x && static_cast<uint32_t>(y - min_y) < dim_y &&
                            static_cast<uint32_t>(z - min_z) < dim_z) {
                            const int64_t cx = static_cast<int64_t>(x) + VoxelConstants::coord_offset;
                            const int64_t cy = static_cast<int64_t>(y) + VoxelConstants::coord_offset;
                            const int64_t cz = static_cast<int64_t>(z) + VoxelConstants::coord_offset;
                            const uint64_t key =
                                (static_cast<uint64_t>(cx) << (VoxelConstants::coord_bit_size * 0)) |
                                (static_cast<uint64_t>(cy) << (VoxelConstants::coord_bit_size * 1)) |
                                (static_cast<uint64_t>(cz) << (VoxelConstants::coord_bit_size * 2));
                            return static_cast<uint32_t>(voxel_detail::is_voxel_occupied(key_ptr, mask, key));
                        }
                        return 0U;
                    };

                    for (size_t q = lane; q < query_size; q += group_size) {
                        const sycl::float4 p = device_queries[q];
                        const float px = p.x(), py = p.y(), pz = p.z();
                        const float gx = sycl::fma(m0, px, sycl::fma(m1, py, sycl::fma(m2, pz, m3)));
                        const float gy = sycl::fma(m4, px, sycl::fma(m5, py, sycl::fma(m6, pz, m7)));
                        const float gz = sycl::fma(m8, px, sycl::fma(m9, py, sycl::fma(m10, pz, m11)));
                        const int32_t ix = static_cast<int32_t>(sycl::floor(gx));
                        const int32_t iy = static_cast<int32_t>(sycl::floor(gy));
                        const int32_t iz = static_cast<int32_t>(sycl::floor(gz));
                        c0 += test_hash(ix, iy, iz);
                        c1 += test_hash(ix + 1, iy, iz);
                        c2 += test_hash(ix, iy + 1, iz);
                        c3 += test_hash(ix + 1, iy + 1, iz);
                        c4 += test_hash(ix, iy, iz + 1);
                        c5 += test_hash(ix + 1, iy, iz + 1);
                        c6 += test_hash(ix, iy + 1, iz + 1);
                        c7 += test_hash(ix + 1, iy + 1, iz + 1);
                    }

                    auto grp = item.get_group();
                    const uint32_t t0 = sycl::reduce_over_group(grp, c0, sycl::plus<uint32_t>());
                    const uint32_t t1 = sycl::reduce_over_group(grp, c1, sycl::plus<uint32_t>());
                    const uint32_t t2 = sycl::reduce_over_group(grp, c2, sycl::plus<uint32_t>());
                    const uint32_t t3 = sycl::reduce_over_group(grp, c3, sycl::plus<uint32_t>());
                    const uint32_t t4 = sycl::reduce_over_group(grp, c4, sycl::plus<uint32_t>());
                    const uint32_t t5 = sycl::reduce_over_group(grp, c5, sycl::plus<uint32_t>());
                    const uint32_t t6 = sycl::reduce_over_group(grp, c6, sycl::plus<uint32_t>());
                    const uint32_t t7 = sycl::reduce_over_group(grp, c7, sycl::plus<uint32_t>());
                    if (lane == 0) {
                        uint32_t* out = device_counts_8x + block * 8U;
                        out[0] = t0;
                        out[1] = t1;
                        out[2] = t2;
                        out[3] = t3;
                        out[4] = t4;
                        out[5] = t5;
                        out[6] = t6;
                        out[7] = t7;
                    }
                });
            });
        }
        return events;
    }

    /// @brief Count query points that fall in an occupied voxel for each pose (legacy shared-vector API).
    /// @param queries Query points.
    /// @param transforms Candidate transforms from the query frame to the map frame.
    /// @param level Level index that selects the voxel size.
    /// @param counts One output count for each candidate.
    /// @param depends Events that must complete before the kernel starts.
    /// @return Events for kernel completion.
    sycl_utils::events score_async(const PointCloudShared& queries, const shared_vector<TransformMatrix>& transforms,
                                   size_t level, shared_vector<uint32_t>& counts,
                                   const std::vector<sycl::event>& depends = std::vector<sycl::event>()) const {
        if (level >= this->levels_.size()) {
            throw std::out_of_range("[VoxelOccupancyMap] level out of range");
        }
        if (transforms.size() != counts.size()) {
            throw std::invalid_argument("[VoxelOccupancyMap] output size mismatch");
        }
        if (counts.empty()) {
            return {};
        }
        const size_t candidates = transforms.size();
        const size_t query_size = queries.size();
        const auto& lvl = this->levels_[level];
        if (query_size == 0 || lvl.occupied_voxels == 0) {
            sycl_utils::events events;
            events += this->queue_.ptr->memset(counts.data(), 0, candidates * sizeof(uint32_t), depends);
            return events;
        }
        const size_t group_size = this->choose_group_size(candidates);
        if (candidates > std::numeric_limits<size_t>::max() / group_size ||
            query_size > std::numeric_limits<uint32_t>::max()) {
            throw std::overflow_error("[VoxelOccupancyMap] count or launch size overflow");
        }

        const auto* query_ptr = queries.points_ptr();
        const auto* matrix_ptr = transforms.data();
        const float voxel_size_inv = this->voxel_size_inv_[level];
        const int32_t min_x = lvl.min_x;
        const int32_t min_y = lvl.min_y;
        const int32_t min_z = lvl.min_z;
        const uint32_t dim_x = lvl.dim_x;
        const uint32_t dim_y = lvl.dim_y;
        const uint32_t dim_z = lvl.dim_z;
        auto* count_ptr = counts.data();

        sycl_utils::events events;
        if (lvl.use_dense) {
            const uint32_t* bits_ptr = lvl.bits.data();
            const float ox = static_cast<float>(min_x);
            const float oy = static_cast<float>(min_y);
            const float oz = static_cast<float>(min_z);
            events += this->queue_.ptr->submit([&](sycl::handler& h) {
                h.depends_on(depends);
                h.parallel_for(sycl::nd_range<1>(candidates * group_size, group_size), [=](sycl::nd_item<1> item) {
                    const size_t candidate = item.get_group(0);
                    const size_t lane = item.get_local_id(0);
                    const auto& T = matrix_ptr[candidate];
                    const float m0 = T(0, 0) * voxel_size_inv;
                    const float m1 = T(0, 1) * voxel_size_inv;
                    const float m2 = T(0, 2) * voxel_size_inv;
                    const float m3 = T(0, 3) * voxel_size_inv - ox;
                    const float m4 = T(1, 0) * voxel_size_inv;
                    const float m5 = T(1, 1) * voxel_size_inv;
                    const float m6 = T(1, 2) * voxel_size_inv;
                    const float m7 = T(1, 3) * voxel_size_inv - oy;
                    const float m8 = T(2, 0) * voxel_size_inv;
                    const float m9 = T(2, 1) * voxel_size_inv;
                    const float m10 = T(2, 2) * voxel_size_inv;
                    const float m11 = T(2, 3) * voxel_size_inv - oz;

                    uint32_t local_count = 0;
                    for (size_t q = lane; q < query_size; q += group_size) {
                        const PointType& p = query_ptr[q];
                        const float px = p.x(), py = p.y(), pz = p.z();
                        const float gx = sycl::fma(m0, px, sycl::fma(m1, py, sycl::fma(m2, pz, m3)));
                        const float gy = sycl::fma(m4, px, sycl::fma(m5, py, sycl::fma(m6, pz, m7)));
                        const float gz = sycl::fma(m8, px, sycl::fma(m9, py, sycl::fma(m10, pz, m11)));
                        const int32_t ix = static_cast<int32_t>(sycl::floor(gx));
                        const int32_t iy = static_cast<int32_t>(sycl::floor(gy));
                        const int32_t iz = static_cast<int32_t>(sycl::floor(gz));
                        if (static_cast<uint32_t>(ix) < dim_x && static_cast<uint32_t>(iy) < dim_y &&
                            static_cast<uint32_t>(iz) < dim_z) {
                            const size_t bit_idx =
                                (static_cast<size_t>(iz) * dim_y + static_cast<size_t>(iy)) * dim_x +
                                static_cast<size_t>(ix);
                            local_count += (bits_ptr[bit_idx >> 5] >> (bit_idx & 31U)) & 1U;
                        }
                    }
                    const uint32_t total =
                        sycl::reduce_over_group(item.get_group(), local_count, sycl::plus<uint32_t>());
                    if (lane == 0) {
                        count_ptr[candidate] = total;
                    }
                });
            });
        } else {
            const uint64_t* key_ptr = lvl.hash_keys.data();
            const uint64_t mask = lvl.hash_mask;
            events += this->queue_.ptr->submit([&](sycl::handler& h) {
                h.depends_on(depends);
                h.parallel_for(sycl::nd_range<1>(candidates * group_size, group_size), [=](sycl::nd_item<1> item) {
                    const size_t candidate = item.get_group(0);
                    const size_t lane = item.get_local_id(0);
                    const auto transform_vec = eigen_utils::to_sycl_vec(matrix_ptr[candidate]);
                    uint32_t local_count = 0;
                    for (size_t q = lane; q < query_size; q += group_size) {
                        PointType point;
                        transform::kernel::transform_point(query_ptr[q], point, transform_vec);
                        const uint64_t key = filter::kernel::compute_voxel_bit(point, voxel_size_inv);
                        if (key != VoxelConstants::invalid_coord) {
                            local_count += static_cast<uint32_t>(voxel_detail::is_voxel_occupied(key_ptr, mask, key));
                        }
                    }
                    const uint32_t total =
                        sycl::reduce_over_group(item.get_group(), local_count, sycl::plus<uint32_t>());
                    if (lane == 0) {
                        count_ptr[candidate] = total;
                    }
                });
            });
        }
        return events;
    }

    /// @brief Get the voxel size of a level.
    float voxel_size(size_t level) const { return this->voxel_sizes_.at(level); }
    /// @brief Get the inverse voxel size of a level.
    float voxel_size_inv(size_t level) const { return this->voxel_size_inv_.at(level); }
    /// @brief Get grid metadata for a level.
    LevelGridInfo level_grid_info(size_t level) const {
        const auto& lvl = this->levels_.at(level);
        return {lvl.use_dense, lvl.min_x, lvl.min_y, lvl.min_z, lvl.dim_x, lvl.dim_y, lvl.dim_z};
    }
    /// @brief Get the number of levels.
    size_t level_count() const { return this->voxel_sizes_.size(); }
    /// @brief Get the number of target points.
    size_t target_size() const { return this->target_size_; }

private:
    struct LevelGrid {
        bool use_dense = false;
        int32_t min_x = 0;
        int32_t min_y = 0;
        int32_t min_z = 0;
        uint32_t dim_x = 0;
        uint32_t dim_y = 0;
        uint32_t dim_z = 0;
        uint64_t hash_mask = 0;
        size_t occupied_voxels = 0;
        sycl_utils::DeviceBuffer<uint32_t> bits;
        sycl_utils::DeviceBuffer<uint64_t> hash_keys;

        explicit LevelGrid(const sycl_utils::DeviceQueue& q) : bits(q), hash_keys(q) {}
    };

    size_t choose_group_size(size_t groups) const {
        const size_t max_wg = this->queue_.get_device().get_info<sycl::info::device::max_work_group_size>();
        size_t group_size = 32;
        if (groups < 64) {
            group_size = 128;
        } else if (groups < 256) {
            group_size = 64;
        }
        return std::max<size_t>(1, std::min(group_size, max_wg));
    }

    sycl_utils::DeviceQueue queue_;
    std::vector<float> voxel_sizes_;
    std::vector<float> voxel_size_inv_;
    std::vector<LevelGrid> levels_;
    size_t target_size_ = 0;
};

}  // namespace sycl_points::algorithms::localization
