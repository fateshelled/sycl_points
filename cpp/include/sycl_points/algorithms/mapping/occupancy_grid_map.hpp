#pragma once

#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "sycl_points/algorithms/common/transform.hpp"
#include "sycl_points/algorithms/common/voxel_constants.hpp"
#include "sycl_points/algorithms/common/workgroup_utils.hpp"
#include "sycl_points/points/point_cloud.hpp"
#include "sycl_points/utils/eigen_utils.hpp"
#include "sycl_points/utils/sycl_utils.hpp"
#include "sycl_points/utils/time_utils.hpp"

namespace sycl_points {
namespace algorithms {
namespace mapping {

/// @brief Occupancy grid map that performs voxel integration on the device.
/// @note The class mirrors the hashing infrastructure used by VoxelHashMap so that
///       log-odds accumulation and visibility updates run in parallel on the device.
class OccupancyGridMap {
public:
    using Ptr = std::shared_ptr<OccupancyGridMap>;

    /// @brief Construct the occupancy grid map.
    /// @param queue Device queue used for all kernels.
    /// @param voxel_size Edge length of a voxel in meters.
    OccupancyGridMap(const sycl_utils::DeviceQueue& queue, const float voxel_size)
        : OccupancyGridMap(queue, voxel_size, kCapacityCandidates.front()) {}

    /// @brief Construct the occupancy grid map with a preallocated hash table.
    /// @param queue Device queue used for all kernels.
    /// @param voxel_size Edge length of a voxel in meters.
    /// @param initial_capacity Requested number of hash slots. The smallest supported capacity
    ///        that can hold this value is used.
    OccupancyGridMap(const sycl_utils::DeviceQueue& queue, const float voxel_size, const size_t initial_capacity)
        : queue_(queue) {
        this->set_voxel_size(voxel_size);
        this->capacity_ = this->select_capacity(initial_capacity);
        this->allocate_storage(this->capacity_);
        this->extract_counter_ = std::make_shared<shared_vector<uint32_t>>(1, 0U, *this->queue_.ptr);
        this->overlap_counter_ = std::make_shared<shared_vector<uint32_t>>(1, 0U, *this->queue_.ptr);
        this->rehash_voxel_counter_ = std::make_shared<shared_vector<uint32_t>>(1, 0U, *this->queue_.ptr);
        this->rehash_failure_counter_ = std::make_shared<shared_vector<uint32_t>>(1, 0U, *this->queue_.ptr);
        this->integrate_voxel_counter_ = std::make_shared<shared_vector<uint32_t>>(1, 0U, *this->queue_.ptr);
        this->insertion_failure_counter_ = std::make_shared<shared_vector<uint32_t>>(1, 0U, *this->queue_.ptr);
        this->origin_hit_flag_ = std::make_shared<shared_vector<uint32_t>>(1, 0U, *this->queue_.ptr);
        this->expected_visit_counter_ = std::make_shared<shared_vector<uint64_t>>(2, 0U, *this->queue_.ptr);
        this->free_space_voxel_counter_ = std::make_shared<shared_vector<uint32_t>>(1, 0U, *this->queue_.ptr);
        this->prune_voxel_counter_ = std::make_shared<shared_vector<uint32_t>>(1, 0U, *this->queue_.ptr);
        this->occupied_counter_ = std::make_shared<shared_vector<uint32_t>>(1, 0U, *this->queue_.ptr);
        this->map_mutex_ = std::make_shared<std::mutex>();

        this->reset_data_locked();
    }

    /// @brief Reset the map data and shrink the hash table to the smallest capacity.
    void clear() {
        std::lock_guard<std::mutex> lock(*this->map_mutex_);
        this->capacity_ = kCapacityCandidates.front();
        this->reset_data_locked();
    }

    /// @brief Reset the map data while keeping the current hash table capacity.
    /// @note The allocated device memory is reused, so repeated submap construction does not
    ///       shrink and regrow the hash table between segments.
    void clear_preserving_capacity() {
        std::lock_guard<std::mutex> lock(*this->map_mutex_);
        this->reset_data_locked();
    }

    /// @brief Snapshot of the hash table storage diagnostics.
    struct StorageStats {
        size_t num_voxels = 0;               ///< Number of stored voxels.
        size_t capacity = 0;                 ///< Number of allocated hash slots.
        float load_factor = 0.0f;            ///< num_voxels / capacity.
        uint64_t rehash_count = 0;           ///< Number of successful table migrations.
        uint64_t rehash_failure_count = 0;   ///< Number of aborted migrations. The previous table was kept.
        uint64_t last_rehash_voxels = 0;     ///< Number of voxels stored after the last successful migration.
        uint64_t insertion_failure_count = 0;  ///< Number of points that could not be assigned a slot.
    };

    /// @brief Get a consistent snapshot of the storage diagnostics.
    StorageStats storage_stats() const {
        std::lock_guard<std::mutex> lock(*this->map_mutex_);
        StorageStats stats;
        stats.num_voxels = this->voxel_num_;
        stats.capacity = this->capacity_;
        stats.load_factor =
            this->capacity_ == 0U
                ? 0.0f
                : static_cast<float>(this->voxel_num_) / static_cast<float>(this->capacity_);
        stats.rehash_count = this->rehash_count_;
        stats.rehash_failure_count = this->rehash_failure_count_;
        stats.last_rehash_voxels = this->last_rehash_voxels_;
        stats.insertion_failure_count = this->insertion_failure_count_;
        return stats;
    }

    /// @brief Set the voxel size.
    /// @param voxel_size Edge length in meters.
    void set_voxel_size(const float voxel_size) {
        if (!(voxel_size > 0.0f)) {
            throw std::invalid_argument("voxel_size must be positive.");
        }
        this->voxel_size_ = voxel_size;
        this->inv_voxel_size_ = 1.0f / voxel_size;
    }

    /// @brief Get the voxel size.
    float voxel_size() const { return this->voxel_size_; }

    /// @brief Query the occupancy probability at the specified position.
    float voxel_probability(const Eigen::Vector3f& position) const {
        std::lock_guard<std::mutex> lock(*this->map_mutex_);
        const uint64_t key = this->compute_key(position);
        const VoxelCoreData* core = this->find_voxel(key);
        if (!core) {
            return 0.5f;
        }
        return this->log_odds_to_probability(core->log_odds);
    }

    /// @brief Configure the log-odds increment applied on hits.
    void set_log_odds_hit(const float value) { this->log_odds_hit_ = value; }

    /// @brief Configure the log-odds decrement applied on misses.
    void set_log_odds_miss(const float value) { this->log_odds_miss_ = value; }

    /// @brief Enable or disable free-space carving along measurement rays.
    void set_free_space_updates_enabled(const bool enabled) { this->free_space_updates_enabled_ = enabled; }

    /// @brief When enabled, free-space raycasting only decrements log-odds of voxels already
    ///        present in the hash table (with hit_count > 0) instead of inserting new empty cells.
    void set_free_space_existing_only(const bool enabled) { this->free_space_existing_only_ = enabled; }

    bool free_space_existing_only() const { return this->free_space_existing_only_; }

    /// @brief Enable or disable pruning of stale voxels.
    void set_voxel_pruning_enabled(const bool enabled) { this->voxel_pruning_enabled_ = enabled; }

    /// @brief Configure the minimum and maximum allowed log-odds.
    void set_log_odds_limits(const float minimum, const float maximum) {
        if (minimum > maximum) {
            throw std::invalid_argument("minimum must not exceed maximum.");
        }
        this->min_log_odds_ = minimum;
        this->max_log_odds_ = maximum;
    }

    /// @brief Configure the occupancy probability threshold.
    void set_occupancy_threshold(const float probability) {
        if (!(probability > 0.0f) || !(probability < 1.0f)) {
            throw std::invalid_argument("probability must be between 0 and 1.");
        }
        this->occupancy_threshold_log_odds_ = this->probability_to_log_odds(probability);
    }

    /// @brief Set the frame-age threshold used to prune stale voxels.
    void set_stale_frame_threshold(const uint32_t threshold) { this->stale_frame_threshold_ = threshold; }

    struct InsertTiming {
        double hit_us = 0.0;
        double free_space_us = 0.0;
        double apply_us = 0.0;
        double rehash_us = 0.0;
        size_t visited_upper_bound = 0;
        size_t added_voxels = 0;
        size_t capacity = 0;
    };

    /// @brief Insert a point cloud captured at the given pose.
    /// @param cloud Point cloud in the sensor frame.
    /// @param sensor_pose Sensor pose expressed in the map frame.
    void add_point_cloud(const PointCloudShared& cloud, const Eigen::Isometry3f& sensor_pose,
                         InsertTiming* timing = nullptr) {
        std::lock_guard<std::mutex> lock(*this->map_mutex_);
        if (!cloud.points || cloud.points->empty()) {
            return;
        }

        const size_t N = cloud.size();

        // Prepare hashing buffers for the expected number of insertions in this frame.
        const size_t previous_size = this->voxel_num_;
        this->rehash_us_ = 0;
        this->visit_bound_ = 0;
        this->ensure_rehash();

        const bool has_rgb = cloud.has_rgb();
        const bool has_intensity = cloud.has_intensity();
        const bool has_cov = cloud.has_cov();
        this->has_cov_data_ = this->has_cov_data_ || has_cov;
        this->has_rgb_data_ = this->has_rgb_data_ || has_rgb;
        this->has_intensity_data_ = this->has_intensity_data_ || has_intensity;

        // Integrate hits: transform to world frame, hash, and accumulate statistics.
        this->hit_slot_bound_ += std::min(N, this->capacity_ - this->hit_slot_bound_);
        auto integrate = [&] { this->integrate_points(cloud, sensor_pose, has_cov, has_rgb, has_intensity); };
        if (timing) {
            time_utils::measure_execution(integrate, timing->hit_us);
        } else {
            integrate();
        }

        if (this->free_space_updates_enabled_ && this->log_odds_miss_ != 0.0f) {
            // Traverse rays and record free-space updates before applying log-odds.
            if (timing) {
                time_utils::measure_execution([&] { this->update_free_space(cloud, sensor_pose); }, timing->free_space_us);
            } else {
                this->update_free_space(cloud, sensor_pose);
            }
        }

        // Apply pending log-odds changes from hits and misses to the main storage.
        if (timing) {
            time_utils::measure_execution([&] { this->apply_pending_log_odds(); }, timing->apply_us);
            timing->added_voxels += this->voxel_num_ - previous_size;
            timing->capacity = this->capacity_;
            timing->visited_upper_bound += this->visit_bound_;
            timing->rehash_us += this->rehash_us_;
        } else {
            this->apply_pending_log_odds();
        }

        if (this->voxel_pruning_enabled_) {
            // Remove voxels that have not been updated recently to keep the map fresh.
            this->prune_stale_voxels();
        }

        ++this->frame_index_;
    }

    /// @brief Extract occupied voxels from the sensor pose to L∞ distance.
    /// @param result Output point cloud in the map frame.
    /// @param sensor_pose Sensor pose expressed in the map frame.
    /// @param max_distance Maximum extract L-infinity distance in meters.
    void extract_occupied_points(PointCloudShared& result, const Eigen::Isometry3f& sensor_pose,
                                 const float max_distance = 100.0f) const {
        std::lock_guard<std::mutex> lock(*this->map_mutex_);
        result.resize_points(0);
        result.resize_covs(0);
        result.resize_rgb(0);
        result.resize_intensities(0);

        if (this->voxel_num_ == 0) {
            return;
        }

        this->extract_occupied_points_impl(result, sensor_pose.translation(), max_distance);
    }

    /// @brief Export all retained occupied voxel representatives without a local range limit.
    void extract_all_points(PointCloudShared& result) const {
        this->extract_occupied_points(result, Eigen::Isometry3f::Identity(), std::numeric_limits<float>::max());
    }

    /// @brief [Experimental] Extract the visible subset of the map as a new point cloud.
    /// @param result Output point cloud in the map frame.
    /// @param sensor_pose Sensor pose expressed in the map frame.
    /// @param max_distance Maximum visibility distance in meters.
    /// @param horizontal_fov Horizontal field of view in radians.
    /// @param vertical_fov Vertical field of view in radians.
    void extract_visible_points(PointCloudShared& result, const Eigen::Isometry3f& sensor_pose, float max_distance,
                                float horizontal_fov, float vertical_fov) const {
        std::lock_guard<std::mutex> lock(*this->map_mutex_);
        result.resize_points(0);
        result.resize_covs(0);
        if (this->voxel_num_ == 0) {
            return;
        }

        horizontal_fov = std::clamp(horizontal_fov, kFovTolerance, kPi - kFovTolerance);
        vertical_fov = std::clamp(vertical_fov, kFovTolerance, 2.0f * kPi - kFovTolerance);

        this->extract_counter_->at(0) = 0U;

        // Allocate the worst-case storage before the filtering pass and shrink once visibility is known.
        result.resize_points(this->voxel_num_);
        if (this->has_cov_data_) {
            result.resize_covs(this->voxel_num_);
        }
        if (this->has_rgb_data_) {
            result.resize_rgb(this->voxel_num_);
        }
        if (this->has_intensity_data_) {
            result.resize_intensities(this->voxel_num_);
        }

        auto event = this->queue_.ptr->submit([&](sycl::handler& h) {
            auto key_ptr = this->key_ptr_->data();
            auto core_ptr = this->core_data_ptr_->data();
            auto covariance_ptr = this->covariance_data_ptr_->data();
            auto color_ptr = this->color_data_ptr_->data();
            auto intensity_data_ptr = this->intensity_data_ptr_->data();

            auto points_ptr = result.points_ptr();
            auto cov_ptr = this->has_cov_data_ ? result.covs_ptr() : static_cast<Covariance*>(nullptr);
            auto rgb_ptr = this->has_rgb_data_ ? result.rgb_ptr() : static_cast<RGBType*>(nullptr);
            auto intensity_ptr = this->has_intensity_data_ ? result.intensities_ptr() : static_cast<float*>(nullptr);

            const auto world_to_sensor_T = eigen_utils::to_sycl_vec(sensor_pose.inverse().matrix());

            const float occupancy_threshold = this->occupancy_threshold_log_odds_;
            const float voxel_size = this->voxel_size_;
            const float inv_voxel_size = this->inv_voxel_size_;

            const bool has_cov = this->has_cov_data_;
            const bool has_rgb = this->has_rgb_data_;
            const bool has_intensity = this->has_intensity_data_;

            const size_t max_probe = this->max_probe_length_;
            const size_t capacity = this->capacity_;

            auto counter_ptr = this->extract_counter_->data();
            const float sensor_x = sensor_pose.translation().x();
            const float sensor_y = sensor_pose.translation().y();
            const float sensor_z = sensor_pose.translation().z();

            const float max_dist_sq = max_distance * max_distance;
            const float cos_limit_horizontal = sycl::cos(horizontal_fov * 0.5f);
            const float cos_limit_vertical = sycl::cos(vertical_fov * 0.5f);
            // Allow backward visibility once the horizontal FOV reaches 180 degrees.
            const bool include_backward = horizontal_fov >= (kPi - kFovTolerance);

            h.parallel_for(sycl::range<1>(this->capacity_), [=](sycl::id<1> idx) {
                const size_t i = idx[0];
                const uint64_t current_key = key_ptr[i];
                if (current_key == VoxelConstants::invalid_coord || current_key == VoxelConstants::deleted_coord) {
                    return;
                }

                const VoxelCoreData& core = core_ptr[i];
                if (core.hit_count == 0U || core.log_odds < occupancy_threshold) {
                    return;
                }

                const float inv_count = 1.0f / static_cast<float>(core.hit_count);
                const float cx = core.sum_x * inv_count;
                const float cy = core.sum_y * inv_count;
                const float cz = core.sum_z * inv_count;

                const float dx = cx - sensor_x;
                const float dy = cy - sensor_y;
                const float dz = cz - sensor_z;
                const float dist_sq = dx * dx + dy * dy + dz * dz;
                if (dist_sq > max_dist_sq) {
                    return;
                }
                const auto world_to_sensor_Mat = eigen_utils::from_sycl_vec(world_to_sensor_T);
                const Eigen::Vector3f local_pt =
                    eigen_utils::multiply<3, 3>(world_to_sensor_Mat.block<3, 3>(0, 0), Eigen::Vector3f{dx, dy, dz});

                if (!include_backward && local_pt.x() <= 0.0f) {
                    return;
                }

                // Mirror the forward component when backward visibility is enabled so that
                // the same angular limits apply behind the sensor.
                const float forward_projection = include_backward ? sycl::fabs(local_pt.x()) : local_pt.x();

                // Compute the cosine of the horizontal angle without using atan2. The mirrored forward
                // projection is used in the norm so that forward/backward views are evaluated symmetrically.
                const float horizontal_norm_sq = forward_projection * forward_projection + local_pt.y() * local_pt.y();
                float cos_horizontal = 1.0f;
                if (horizontal_norm_sq > 0.0f) {
                    const float inv_horizontal_norm = sycl::rsqrt(horizontal_norm_sq);
                    cos_horizontal = forward_projection * inv_horizontal_norm;
                    cos_horizontal = sycl::clamp(cos_horizontal, -1.0f, 1.0f);
                }
                if (cos_horizontal < cos_limit_horizontal) {
                    return;
                }

                // Reuse the mirrored forward component so that the vertical FOV is symmetric when backward
                // viewing is enabled. The vertical angle is measured in the sensor XZ-plane to remain
                // consistent with the horizontal computation that projects into the XY-plane.
                const float vertical_norm_sq = forward_projection * forward_projection + local_pt.z() * local_pt.z();
                float cos_vertical = 1.0f;
                if (vertical_norm_sq > 0.0f) {
                    const float inv_vertical_norm = sycl::rsqrt(vertical_norm_sq);
                    cos_vertical = forward_projection * inv_vertical_norm;
                    cos_vertical = sycl::clamp(cos_vertical, -1.0f, 1.0f);
                }
                if (cos_vertical < cos_limit_vertical) {
                    return;
                }

                const float distance = sycl::sqrt(dist_sq);
                bool occluded = false;

                // March along the viewing ray to detect occupied voxels that would occlude the candidate.
                if (distance > voxel_size) {
                    // Reuse the same discrete traversal used for free-space carving to test occlusion.
                    traverse_ray_exclusive_impl(
                        sensor_x, sensor_y, sensor_z, cx, cy, cz, inv_voxel_size,
                        [&](int64_t ix, int64_t iy, int64_t iz) {
                            uint64_t sample_key = VoxelConstants::invalid_coord;
                            if (!grid_to_key_device(ix, iy, iz, sample_key) || sample_key == current_key) {
                                return true;
                            }

                            for (size_t probe = 0; probe < max_probe; ++probe) {
                                const size_t slot = compute_slot_id(sample_key, probe, capacity);
                                const uint64_t stored_key = key_ptr[slot];
                                if (stored_key == sample_key) {
                                    const VoxelCoreData& occ = core_ptr[slot];
                                    if (occ.hit_count > 0U && occ.log_odds >= occupancy_threshold) {
                                        const float inv_occ = 1.0f / static_cast<float>(occ.hit_count);
                                        const float occ_cx = occ.sum_x * inv_occ;
                                        const float occ_cy = occ.sum_y * inv_occ;
                                        const float occ_cz = occ.sum_z * inv_occ;
                                        const float occ_dx = occ_cx - sensor_x;
                                        const float occ_dy = occ_cy - sensor_y;
                                        const float occ_dz = occ_cz - sensor_z;
                                        const float occ_dist_sq = occ_dx * occ_dx + occ_dy * occ_dy + occ_dz * occ_dz;
                                        if (occ_dist_sq + kOcclusionEpsilon < dist_sq) {
                                            occluded = true;
                                            return false;
                                        }
                                    }
                                    return true;
                                }
                                if (stored_key == VoxelConstants::invalid_coord) {
                                    return true;
                                }
                                if (stored_key == VoxelConstants::deleted_coord) {
                                    continue;
                                }
                            }
                            return true;
                        });
                }

                if (occluded) {
                    return;
                }

                const uint32_t index = atomic_ref_uint32_t(counter_ptr[0]).fetch_add(1U);
                points_ptr[index].x() = cx;
                points_ptr[index].y() = cy;
                points_ptr[index].z() = cz;
                points_ptr[index].w() = 1.0f;

                if (has_cov && cov_ptr) {
                    const VoxelCovarianceData& covariance = covariance_ptr[i];
                    decode_covariance_average(covariance, inv_count, cov_ptr, index);
                }

                if (has_rgb && rgb_ptr) {
                    const VoxelColorData& color = color_ptr[i];
                    if (core.hit_count > 0U) {
                        rgb_ptr[index].x() = color.sum_r * inv_count;
                        rgb_ptr[index].y() = color.sum_g * inv_count;
                        rgb_ptr[index].z() = color.sum_b * inv_count;
                        rgb_ptr[index].w() = color.sum_a * inv_count;
                    } else {
                        rgb_ptr[index].setZero();
                    }
                }

                if (has_intensity && intensity_ptr) {
                    const VoxelIntensityData& intensity_data = intensity_data_ptr[i];
                    if (core.hit_count > 0U) {
                        intensity_ptr[index] = intensity_data.sum_intensity * inv_count;
                    } else {
                        intensity_ptr[index] = 0.0f;
                    }
                }
            });
        });

        auto host_event = sycl_utils::submit_host_task(*this->queue_.ptr, {event}, [&]() {  //
            const uint32_t final_count = this->extract_counter_->at(0);
            result.resize_points(final_count);
            if (this->has_cov_data_) {
                result.resize_covs(final_count);
            }
            if (this->has_rgb_data_) {
                result.resize_rgb(final_count);
            }
            if (this->has_intensity_data_) {
                result.resize_intensities(final_count);
            }
        });
        host_event.wait_and_throw();
    }

    /// @brief Compute the overlap ratio between the map and an input point cloud.
    /// @param cloud Point cloud in the sensor frame.
    /// @param sensor_pose Sensor pose expressed in the map frame.
    /// @return Ratio of points that overlap with existing voxels in the map.
    float compute_overlap_ratio(const PointCloudShared& cloud, const Eigen::Isometry3f& sensor_pose) const {
        std::lock_guard<std::mutex> lock(*this->map_mutex_);
        if (!cloud.points || cloud.points->empty() || this->voxel_num_ == 0) {
            return 0.0f;
        }

        const size_t N = cloud.size();
        this->overlap_counter_->at(0) = 0U;

        auto event = this->queue_.ptr->submit([&](sycl::handler& h) {
            auto overlap_reduction = sycl::reduction(this->overlap_counter_->data(), sycl::plus<uint32_t>());
            const auto trans = eigen_utils::to_sycl_vec(sensor_pose.matrix());

            const auto point_ptr = cloud.points_ptr();
            auto key_ptr = this->key_ptr_->data();
            auto core_ptr = this->core_data_ptr_->data();
            const float voxel_size_inv = this->inv_voxel_size_;
            const float occupancy_threshold = this->occupancy_threshold_log_odds_;
            const size_t max_probe = this->max_probe_length_;
            const size_t capacity = this->capacity_;

            h.parallel_for(sycl::range<1>(N), overlap_reduction, [=](sycl::id<1> idx, auto& overlap_sum) {
                const size_t i = idx[0];
                const PointType local_point = point_ptr[i];
                PointType world_point;
                // Transform the input point into the map frame before voxel hashing.
                transform::kernel::transform_point(local_point, world_point, trans);
                const uint64_t voxel_hash = filter::kernel::compute_voxel_bit(world_point, voxel_size_inv);
                if (voxel_hash == VoxelConstants::invalid_coord) {
                    return;
                }

                for (size_t probe = 0; probe < max_probe; ++probe) {
                    const size_t slot = compute_slot_id(voxel_hash, probe, capacity);
                    const uint64_t stored_key = key_ptr[slot];
                    if (stored_key == voxel_hash) {
                        // Count as overlap only when the voxel is confidently occupied.
                        const VoxelCoreData& core = core_ptr[slot];
                        if (core.hit_count > 0U && core.log_odds >= occupancy_threshold) {
                            overlap_sum += 1U;
                        }
                        return;
                    }
                    if (stored_key == VoxelConstants::invalid_coord) {
                        return;
                    }
                    if (stored_key == VoxelConstants::deleted_coord) {
                        continue;
                    }
                }
            });
        });

        event.wait_and_throw();

        return static_cast<float>(this->overlap_counter_->at(0)) / static_cast<float>(N);
    }

private:
    inline static constexpr float kPi = 3.1415927f;
    inline static constexpr float kFovTolerance = 1e-6f;
    inline static constexpr float kOcclusionEpsilon = 1e-6f;
    using atomic_ref_float = sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device>;
    using atomic_ref_uint32_t = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>;
    using atomic_ref_uint64_t = sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device>;

    /// @brief Core voxel data containing position and occupancy information (32 bytes)
    struct VoxelCoreData {
        float sum_x = 0.0f;
        float sum_y = 0.0f;
        float sum_z = 0.0f;
        float log_odds = 0.0f;
        float pending_log_odds = 0.0f;
        uint32_t hit_count = 0U;
        uint32_t last_updated = 0U;  // Frame index when the voxel was last modified.
        uint32_t padding = 0U;       // Padding for 32-byte alignment
    };

    /// @brief Color data for RGB information (16 bytes)
    struct VoxelColorData {
        float sum_r = 0.0f;
        float sum_g = 0.0f;
        float sum_b = 0.0f;
        float sum_a = 0.0f;
    };

    /// @brief Covariance data stored as the upper triangular 3x3 block.
    struct VoxelCovarianceData {
        float sum_xx = 0.0f;
        float sum_xy = 0.0f;
        float sum_xz = 0.0f;
        float sum_yy = 0.0f;
        float sum_yz = 0.0f;
        float sum_zz = 0.0f;
    };

    /// @brief Intensity data for reflectivity information (4 bytes)
    struct VoxelIntensityData {
        float sum_intensity = 0.0f;
    };

    /// @brief Core accumulator for position and occupancy
    struct VoxelCoreAccumulator {
        uint64_t voxel_hash = VoxelConstants::invalid_coord;
        float sum_x = 0.0f;
        float sum_y = 0.0f;
        float sum_z = 0.0f;
        float log_odds_delta = 0.0f;
        uint32_t hit_increment = 0U;
    };

    /// @brief Color accumulator for RGB information
    struct VoxelColorAccumulator {
        float sum_r = 0.0f;
        float sum_g = 0.0f;
        float sum_b = 0.0f;
        float sum_a = 0.0f;
    };

    /// @brief Covariance accumulator for upper triangular 3x3 covariance terms
    struct VoxelCovarianceAccumulator {
        float sum_xx = 0.0f;
        float sum_xy = 0.0f;
        float sum_xz = 0.0f;
        float sum_yy = 0.0f;
        float sum_yz = 0.0f;
        float sum_zz = 0.0f;
    };

    /// @brief Intensity accumulator for reflectivity information
    struct VoxelIntensityAccumulator {
        float sum_intensity = 0.0f;
    };

    /// @brief Voxel local accumulator (64 bytes)
    struct VoxelLocalData {
        uint64_t voxel_idx = VoxelConstants::invalid_coord;
        VoxelCoreAccumulator core_acc;
        VoxelCovarianceAccumulator covariance_acc;
        VoxelColorAccumulator color_acc;
        VoxelIntensityAccumulator intensity_acc;
    };

    static float probability_to_log_odds(const float probability) {
        return std::log(probability / (1.0f - probability));
    }

    static float log_odds_to_probability(const float log_odds) { return 1.0f / (1.0f + std::exp(-log_odds)); }

    float clamp_log_odds(const float value) const {
        return std::min(std::max(value, this->min_log_odds_), this->max_log_odds_);
    }

    uint64_t compute_key(const Eigen::Vector3f& point) const {
        const float scaled_x = point.x() * this->inv_voxel_size_;
        const float scaled_y = point.y() * this->inv_voxel_size_;
        const float scaled_z = point.z() * this->inv_voxel_size_;

        const int64_t coord_x = static_cast<int64_t>(std::floor(scaled_x)) + VoxelConstants::coord_offset;
        const int64_t coord_y = static_cast<int64_t>(std::floor(scaled_y)) + VoxelConstants::coord_offset;
        const int64_t coord_z = static_cast<int64_t>(std::floor(scaled_z)) + VoxelConstants::coord_offset;

        if (coord_x < 0 || coord_x > VoxelConstants::coord_bit_mask || coord_y < 0 ||
            coord_y > VoxelConstants::coord_bit_mask || coord_z < 0 || coord_z > VoxelConstants::coord_bit_mask) {
            return VoxelConstants::invalid_coord;
        }

        return (static_cast<uint64_t>(coord_x & VoxelConstants::coord_bit_mask)
                << (VoxelConstants::coord_bit_size * CartesianCoordComponent::X)) |
               (static_cast<uint64_t>(coord_y & VoxelConstants::coord_bit_mask)
                << (VoxelConstants::coord_bit_size * CartesianCoordComponent::Y)) |
               (static_cast<uint64_t>(coord_z & VoxelConstants::coord_bit_mask)
                << (VoxelConstants::coord_bit_size * CartesianCoordComponent::Z));
    }

    const VoxelCoreData* find_voxel(const uint64_t key) const {
        if (!this->key_ptr_) {
            return nullptr;
        }
        for (size_t j = 0; j < this->max_probe_length_; ++j) {
            const size_t slot = this->compute_slot_id(key, j, this->capacity_);
            const uint64_t stored_key = this->key_ptr_->at(slot);
            if (stored_key == key) {
                return &this->core_data_ptr_->at(slot);
            }
            if (stored_key == VoxelConstants::invalid_coord) {
                break;
            }
            if (stored_key == VoxelConstants::deleted_coord) {
                continue;
            }
        }
        return nullptr;
    }

    static uint64_t hash2(const uint64_t voxel_hash, const size_t capacity) {
        return (capacity - 2) - (voxel_hash % (capacity - 2));
    }

    static size_t compute_slot_id(const uint64_t voxel_hash, const size_t probe, const size_t capacity) {
        return (voxel_hash + probe * hash2(voxel_hash, capacity)) % capacity;
    }

    /// @brief Reset the table contents. The caller must hold the map mutex.
    void reset_data_locked() {
        this->voxel_num_ = 0;
        this->hit_slot_bound_ = 0;
        this->has_cov_data_ = false;
        this->has_rgb_data_ = false;
        this->has_intensity_data_ = false;
        this->frame_index_ = 0;
        this->rehash_count_ = 0;
        this->rehash_failure_count_ = 0;
        this->last_rehash_voxels_ = 0;
        this->insertion_failure_count_ = 0;

        this->key_ptr_->resize(this->capacity_);
        this->core_data_ptr_->resize(this->capacity_);
        this->covariance_data_ptr_->resize(this->capacity_);
        this->color_data_ptr_->resize(this->capacity_);
        this->intensity_data_ptr_->resize(this->capacity_);
        this->pending_words_->assign((this->capacity_ + 31) / 32, 0U);

        // Reset the hash table content before the next integration round.
        sycl_utils::events evs;
        evs += this->queue_.ptr->fill<uint64_t>(this->key_ptr_->data(), VoxelConstants::invalid_coord,
                                                this->key_ptr_->size());
        evs += this->queue_.ptr->fill<VoxelCoreData>(this->core_data_ptr_->data(), VoxelCoreData{},
                                                     this->core_data_ptr_->size());
        evs += this->queue_.ptr->fill<VoxelCovarianceData>(this->covariance_data_ptr_->data(), VoxelCovarianceData{},
                                                           this->covariance_data_ptr_->size());
        evs += this->queue_.ptr->fill<VoxelColorData>(this->color_data_ptr_->data(), VoxelColorData{},
                                                      this->color_data_ptr_->size());
        evs += this->queue_.ptr->fill<VoxelIntensityData>(this->intensity_data_ptr_->data(), VoxelIntensityData{},
                                                          this->intensity_data_ptr_->size());
        evs.wait_and_throw();
    }

    void allocate_storage(size_t new_capacity) {
        this->pending_words_ = std::make_shared<shared_vector<uint32_t>>(0, *this->queue_.ptr);
        this->key_ptr_ =
            std::make_shared<shared_vector<uint64_t>>(new_capacity, VoxelConstants::invalid_coord, *this->queue_.ptr);
        this->core_data_ptr_ =
            std::make_shared<shared_vector<VoxelCoreData>>(new_capacity, VoxelCoreData{}, *this->queue_.ptr);
        this->covariance_data_ptr_ = std::make_shared<shared_vector<VoxelCovarianceData>>(
            new_capacity, VoxelCovarianceData{}, *this->queue_.ptr);
        this->color_data_ptr_ =
            std::make_shared<shared_vector<VoxelColorData>>(new_capacity, VoxelColorData{}, *this->queue_.ptr);
        this->intensity_data_ptr_ =
            std::make_shared<shared_vector<VoxelIntensityData>>(new_capacity, VoxelIntensityData{}, *this->queue_.ptr);

        this->capacity_ = new_capacity;
    }

    void ensure_rehash() {
        if (this->rehash_threshold_ < static_cast<float>(this->voxel_num_) / static_cast<float>(this->capacity_)) {
            const size_t next_capacity = this->get_next_capacity_value();
            if (next_capacity > this->capacity_) {
                // On failure the current table is kept; insertions that cannot find a slot are counted.
                time_utils::measure_execution([&] { return this->rehash(next_capacity); }, this->rehash_us_);
            }
        }
    }

    /// @brief Pick the smallest supported capacity that can hold the requested slot count.
    static size_t select_capacity(const size_t requested) {
        for (const auto candidate : kCapacityCandidates) {
            if (candidate >= requested) {
                return candidate;
            }
        }
        return kCapacityCandidates.back();
    }

    size_t get_next_capacity_value() const {
        for (const auto candidate : this->kCapacityCandidates) {
            if (candidate > this->capacity_) {
                return candidate;
            }
        }
        return this->capacity_;
    }

    /// @brief Migrate the hash table to a larger capacity.
    /// @return true when every voxel was migrated and the new table replaced the old one.
    /// @note On failure the previous table is kept intact and the failure is counted.
    bool rehash(const size_t new_capacity) {
        if (new_capacity <= this->capacity_) {
            return false;
        }

        const auto old_capacity = this->capacity_;
        auto new_words = std::make_shared<shared_vector<uint32_t>>((new_capacity + 31) / 32, 0U, *this->queue_.ptr);
        auto old_keys = this->key_ptr_;
        auto old_core_data = this->core_data_ptr_;
        auto old_covariance_data = this->covariance_data_ptr_;
        auto old_color_data = this->color_data_ptr_;
        auto old_intensity_data = this->intensity_data_ptr_;

        // Build the enlarged table in temporary storage so a failed migration leaves the map intact.
        auto new_keys = std::make_shared<shared_vector<uint64_t>>(new_capacity, VoxelConstants::invalid_coord,
                                                                  *this->queue_.ptr);
        auto new_core_data = std::make_shared<shared_vector<VoxelCoreData>>(new_capacity, VoxelCoreData{},
                                                                            *this->queue_.ptr);
        auto new_covariance_data =
            std::make_shared<shared_vector<VoxelCovarianceData>>(new_capacity, VoxelCovarianceData{}, *this->queue_.ptr);
        auto new_color_data = std::make_shared<shared_vector<VoxelColorData>>(new_capacity, VoxelColorData{},
                                                                              *this->queue_.ptr);
        auto new_intensity_data = std::make_shared<shared_vector<VoxelIntensityData>>(new_capacity, VoxelIntensityData{},
                                                                                      *this->queue_.ptr);

        this->rehash_voxel_counter_->at(0) = 0U;
        this->rehash_failure_counter_->at(0) = 0U;

        auto event = this->queue_.ptr->submit([&](sycl::handler& h) {
            const size_t N = old_capacity;
            const size_t work_group_size = this->queue_.get_work_group_size();
            const size_t global_size = this->queue_.get_global_size(N);

            const auto old_key_ptr = old_keys->data();
            const auto old_core_ptr = old_core_data->data();
            const auto old_covariance_ptr = old_covariance_data->data();
            const auto old_color_ptr = old_color_data->data();
            const auto old_intensity_ptr = old_intensity_data->data();
            auto new_key_ptr = new_keys->data();
            auto new_core_ptr = new_core_data->data();
            auto words = new_words->data();
            auto new_covariance_ptr = new_covariance_data->data();
            auto new_color_ptr = new_color_data->data();
            auto new_intensity_ptr = new_intensity_data->data();
            const size_t new_capacity_local = new_capacity;
            const size_t max_probe = this->max_probe_length_;
            auto voxel_num_ptr = this->rehash_voxel_counter_->data();
            auto failure_ptr = this->rehash_failure_counter_->data();
            auto range = sycl::nd_range<1>(global_size, work_group_size);

            const auto has_cov = this->has_cov_data_;
            const auto has_rgb = this->has_rgb_data_;
            const auto has_intensity = this->has_intensity_data_;

            if (this->queue_.is_nvidia()) {
                // Count inserted voxels via reduction when running on NVIDIA GPUs.
                auto voxel_num = sycl::reduction(voxel_num_ptr, sycl::plus<uint32_t>());

                h.parallel_for(range, voxel_num, [=](sycl::nd_item<1> item, auto& voxel_num_arg) {
                    const uint32_t i = item.get_global_id(0);
                    if (i >= N) return;

                    const uint64_t key = old_key_ptr[i];
                    if (key == VoxelConstants::invalid_coord || key == VoxelConstants::deleted_coord) return;

                    const VoxelCoreData core_data = old_core_ptr[i];
                    const VoxelCovarianceData covariance_data = old_covariance_ptr[i];
                    const VoxelColorData color_data = old_color_ptr[i];
                    const VoxelIntensityData intensity_data = old_intensity_ptr[i];
                    bool inserted = false;

                    for (size_t probe = 0; probe < max_probe; ++probe) {
                        const size_t slot = compute_slot_id(key, probe, new_capacity_local);
                        uint64_t expected = VoxelConstants::invalid_coord;

                        if (atomic_ref_uint64_t(new_key_ptr[slot]).compare_exchange_strong(expected, key)) {
                             new_core_ptr[slot] = core_data;
                             if (core_data.pending_log_odds != 0.0f) {
                                 mark_pending(words, slot);
                             }
                            if (has_cov) {
                                new_covariance_ptr[slot] = covariance_data;
                            }
                            if (has_rgb) {
                                new_color_ptr[slot] = color_data;
                            }
                            if (has_intensity) {
                                new_intensity_ptr[slot] = intensity_data;
                            }
                            voxel_num_arg += 1U;
                            inserted = true;
                            break;
                        }
                    }

                    if (!inserted) {
                        atomic_ref_uint32_t(failure_ptr[0]).fetch_add(1U);
                    }
                });
            } else {
                h.parallel_for(range, [=](sycl::nd_item<1> item) {
                    const uint32_t i = item.get_global_id(0);
                    if (i >= N) return;

                    const uint64_t key = old_key_ptr[i];
                    if (key == VoxelConstants::invalid_coord || key == VoxelConstants::deleted_coord) return;

                    const VoxelCoreData core_data = old_core_ptr[i];
                    const VoxelCovarianceData covariance_data = old_covariance_ptr[i];
                    const VoxelColorData color_data = old_color_ptr[i];
                    const VoxelIntensityData intensity_data = old_intensity_ptr[i];
                    bool inserted = false;

                    for (size_t probe = 0; probe < max_probe; ++probe) {
                        const size_t slot = compute_slot_id(key, probe, new_capacity_local);
                        uint64_t expected = VoxelConstants::invalid_coord;

                        if (atomic_ref_uint64_t(new_key_ptr[slot]).compare_exchange_strong(expected, key)) {
                             new_core_ptr[slot] = core_data;
                             if (core_data.pending_log_odds != 0.0f) {
                                 mark_pending(words, slot);
                             }
                            if (has_cov) {
                                new_covariance_ptr[slot] = covariance_data;
                            }
                            if (has_rgb) {
                                new_color_ptr[slot] = color_data;
                            }
                            if (has_intensity) {
                                new_intensity_ptr[slot] = intensity_data;
                            }
                            atomic_ref_uint32_t(voxel_num_ptr[0]).fetch_add(1U);
                            inserted = true;
                            break;
                        }
                    }

                    if (!inserted) {
                        atomic_ref_uint32_t(failure_ptr[0]).fetch_add(1U);
                    }
                });
            }
        });

        bool failed = false;
        size_t migrated_voxels = 0;
        auto host_event = sycl_utils::submit_host_task(*this->queue_.ptr, {event}, [&]() {  //
            failed = this->rehash_failure_counter_->at(0) != 0U;
            migrated_voxels = static_cast<size_t>(this->rehash_voxel_counter_->at(0));
        });
        host_event.wait_and_throw();

        if (failed) {
            // Keep the previous table. The mapper detects this through the storage statistics.
            ++this->rehash_failure_count_;
            return false;
        }

        this->key_ptr_ = new_keys;
        this->pending_words_ = new_words;
        this->core_data_ptr_ = new_core_data;
        this->covariance_data_ptr_ = new_covariance_data;
        this->color_data_ptr_ = new_color_data;
        this->intensity_data_ptr_ = new_intensity_data;
        this->capacity_ = new_capacity;
        this->voxel_num_ = migrated_voxels;
        this->last_rehash_voxels_ = migrated_voxels;
        ++this->rehash_count_;
        return true;
    }

    static size_t find_slot_device(const uint64_t voxel_hash, const uint64_t* key_ptr, const size_t max_probe,
                                   const size_t capacity) {
        if (voxel_hash == VoxelConstants::invalid_coord) {
            return capacity;
        }
        for (size_t probe = 0; probe < max_probe; ++probe) {
            const size_t slot_idx = compute_slot_id(voxel_hash, probe, capacity);
            const uint64_t stored_key = key_ptr[slot_idx];
            if (stored_key == voxel_hash) {
                return slot_idx;
            }
            if (stored_key == VoxelConstants::invalid_coord) {
                return capacity;
            }
            if (stored_key == VoxelConstants::deleted_coord) {
                continue;
            }
        }
        return capacity;
    }

    template <typename CounterFunc>
    static size_t find_or_insert_slot(const uint64_t voxel_hash, uint64_t* key_ptr, const size_t max_probe,
                                      const size_t capacity, CounterFunc counter, uint32_t* insertion_failure_ptr) {
        if (voxel_hash == VoxelConstants::invalid_coord) {
            return capacity;
        }

        for (size_t probe = 0; probe < max_probe; ++probe) {
            const size_t slot_idx = compute_slot_id(voxel_hash, probe, capacity);
            auto key_ref = atomic_ref_uint64_t(key_ptr[slot_idx]);
            uint64_t expected = key_ref.load();
            if (expected == VoxelConstants::invalid_coord || expected == VoxelConstants::deleted_coord) {
                // Attempt to insert. On CAS failure, `expected` is updated, and we fall through.
                if (key_ref.compare_exchange_strong(expected, voxel_hash)) {
                    counter(1U);
                    return slot_idx;
                }
            }
            // If the slot was already occupied, or if another thread just inserted our key, update it.
            if (expected == voxel_hash) {
                return slot_idx;
            }
        }
        atomic_ref_uint32_t(insertion_failure_ptr[0]).fetch_add(1U);
        return capacity;
    }

    static void mark_pending(uint32_t* words, const size_t slot) {
        atomic_ref_uint32_t(words[slot / 32]).fetch_or(1U << (slot % 32));
    }

    template <typename CounterFunc>
    static void global_reduction(const VoxelLocalData& data, uint64_t* key_ptr, VoxelCoreData* core_ptr, uint32_t* words,
                                 VoxelCovarianceData* covariance_ptr, VoxelColorData* color_ptr,
                                 VoxelIntensityData* intensity_ptr, const uint32_t current_frame,
                                 const size_t max_probe, const size_t capacity, CounterFunc counter, bool has_cov,
                                 bool has_rgb, bool has_intensity, uint32_t* insertion_failure_ptr) {
        const size_t slot = find_or_insert_slot(data.voxel_idx, key_ptr, max_probe, capacity, counter,
                                                insertion_failure_ptr);
        if (slot != capacity) {
            mark_pending(words, slot);
            atomic_add_voxel_data(data.core_acc, data.covariance_acc, data.color_acc, data.intensity_acc,
                                  core_ptr[slot], covariance_ptr[slot], color_ptr[slot], intensity_ptr[slot],
                                  has_cov, has_rgb, has_intensity);
            atomic_ref_uint32_t(core_ptr[slot].last_updated).store(current_frame);
        }
    }

    /// @brief Traverse voxels between the origin and target in grid coordinates, excluding both endpoints.
    template <typename Visitor>
    static inline void traverse_ray_exclusive_impl(const float origin_x, const float origin_y, const float origin_z,
                                                   const float target_x, const float target_y, const float target_z,
                                                   const float inv_voxel, Visitor&& visitor) {
        const float scaled_origin_x = origin_x * inv_voxel;
        const float scaled_origin_y = origin_y * inv_voxel;
        const float scaled_origin_z = origin_z * inv_voxel;
        const float scaled_target_x = target_x * inv_voxel;
        const float scaled_target_y = target_y * inv_voxel;
        const float scaled_target_z = target_z * inv_voxel;

        if (!sycl::isfinite(scaled_origin_x) || !sycl::isfinite(scaled_origin_y) ||
            !sycl::isfinite(scaled_origin_z) || !sycl::isfinite(scaled_target_x) ||
            !sycl::isfinite(scaled_target_y) || !sycl::isfinite(scaled_target_z)) {
            return;
        }

        const float floor_origin_x = sycl::floor(scaled_origin_x);
        const float floor_origin_y = sycl::floor(scaled_origin_y);
        const float floor_origin_z = sycl::floor(scaled_origin_z);

        int64_t ix = static_cast<int64_t>(floor_origin_x);
        int64_t iy = static_cast<int64_t>(floor_origin_y);
        int64_t iz = static_cast<int64_t>(floor_origin_z);

        const int64_t target_ix = static_cast<int64_t>(sycl::floor(scaled_target_x));
        const int64_t target_iy = static_cast<int64_t>(sycl::floor(scaled_target_y));
        const int64_t target_iz = static_cast<int64_t>(sycl::floor(scaled_target_z));

        const int64_t total_steps =
            sycl::abs(target_ix - ix) + sycl::abs(target_iy - iy) + sycl::abs(target_iz - iz);
        if (total_steps <= 1) {
            return;
        }

        const int step_x = (target_ix > ix) ? 1 : ((target_ix < ix) ? -1 : 0);
        const int step_y = (target_iy > iy) ? 1 : ((target_iy < iy) ? -1 : 0);
        const int step_z = (target_iz > iz) ? 1 : ((target_iz < iz) ? -1 : 0);

        const float abs_dir_x = sycl::fabs(scaled_target_x - scaled_origin_x);
        const float abs_dir_y = sycl::fabs(scaled_target_y - scaled_origin_y);
        const float abs_dir_z = sycl::fabs(scaled_target_z - scaled_origin_z);

        const float start_frac_x = scaled_origin_x - floor_origin_x;
        const float start_frac_y = scaled_origin_y - floor_origin_y;
        const float start_frac_z = scaled_origin_z - floor_origin_z;

        const float inf = std::numeric_limits<float>::infinity();
        const float t_delta_x = (step_x != 0 && abs_dir_x > 0.0f) ? (1.0f / abs_dir_x) : inf;
        const float t_delta_y = (step_y != 0 && abs_dir_y > 0.0f) ? (1.0f / abs_dir_y) : inf;
        const float t_delta_z = (step_z != 0 && abs_dir_z > 0.0f) ? (1.0f / abs_dir_z) : inf;

        const float dist_x = (step_x > 0) ? (1.0f - start_frac_x) : start_frac_x;
        const float dist_y = (step_y > 0) ? (1.0f - start_frac_y) : start_frac_y;
        const float dist_z = (step_z > 0) ? (1.0f - start_frac_z) : start_frac_z;

        float t_max_x = (step_x != 0) ? ((dist_x > 0.0f) ? (dist_x * t_delta_x) : 0.0f) : inf;
        float t_max_y = (step_y != 0) ? ((dist_y > 0.0f) ? (dist_y * t_delta_y) : 0.0f) : inf;
        float t_max_z = (step_z != 0) ? ((dist_z > 0.0f) ? (dist_z * t_delta_z) : 0.0f) : inf;

        for (int64_t step = 0; step + 1 < total_steps; ++step) {
            const bool can_x = ix != target_ix;
            const bool can_y = iy != target_iy;
            const bool can_z = iz != target_iz;

            if (can_x && (!can_y || t_max_x <= t_max_y) && (!can_z || t_max_x <= t_max_z)) {
                ix += step_x;
                t_max_x = (ix == target_ix) ? inf : (t_max_x + t_delta_x);
            } else if (can_y && (!can_z || t_max_y <= t_max_z)) {
                iy += step_y;
                t_max_y = (iy == target_iy) ? inf : (t_max_y + t_delta_y);
            } else if (can_z) {
                iz += step_z;
                t_max_z = (iz == target_iz) ? inf : (t_max_z + t_delta_z);
            } else {
                break;
            }

            if (!visitor(ix, iy, iz)) {
                break;
            }
        }
    }

    /// @brief Convert integer grid coordinates into the packed voxel key representation.
    static inline bool grid_to_key_device(const int64_t x, const int64_t y, const int64_t z, uint64_t& key) {
        const int64_t shift_x = x + VoxelConstants::coord_offset;
        const int64_t shift_y = y + VoxelConstants::coord_offset;
        const int64_t shift_z = z + VoxelConstants::coord_offset;

        if (shift_x < 0 || shift_x > VoxelConstants::coord_bit_mask || shift_y < 0 ||
            shift_y > VoxelConstants::coord_bit_mask || shift_z < 0 || shift_z > VoxelConstants::coord_bit_mask) {
            return false;
        }

        key = (static_cast<uint64_t>(shift_x & VoxelConstants::coord_bit_mask)
               << (VoxelConstants::coord_bit_size * CartesianCoordComponent::X)) |
              (static_cast<uint64_t>(shift_y & VoxelConstants::coord_bit_mask)
               << (VoxelConstants::coord_bit_size * CartesianCoordComponent::Y)) |
              (static_cast<uint64_t>(shift_z & VoxelConstants::coord_bit_mask)
               << (VoxelConstants::coord_bit_size * CartesianCoordComponent::Z));
        return true;
    }

    /// @brief Visit voxels from origin to target, including the origin cell on the host.
    template <typename Visitor>
    void traverse_ray(const Eigen::Vector3f& origin, const Eigen::Vector3f& target, Visitor&& visitor) const {
        const float inv_voxel = this->inv_voxel_size_;
        const float scaled_origin_x = origin.x() * inv_voxel;
        const float scaled_origin_y = origin.y() * inv_voxel;
        const float scaled_origin_z = origin.z() * inv_voxel;
        const float scaled_target_x = target.x() * inv_voxel;
        const float scaled_target_y = target.y() * inv_voxel;
        const float scaled_target_z = target.z() * inv_voxel;

        int64_t ix = static_cast<int64_t>(std::floor(scaled_origin_x));
        int64_t iy = static_cast<int64_t>(std::floor(scaled_origin_y));
        int64_t iz = static_cast<int64_t>(std::floor(scaled_origin_z));

        const int64_t target_ix = static_cast<int64_t>(std::floor(scaled_target_x));
        const int64_t target_iy = static_cast<int64_t>(std::floor(scaled_target_y));
        const int64_t target_iz = static_cast<int64_t>(std::floor(scaled_target_z));

        if (ix == target_ix && iy == target_iy && iz == target_iz) {
            return;
        }

        if (!visitor(ix, iy, iz)) {
            return;
        }

        traverse_ray_exclusive_impl(origin.x(), origin.y(), origin.z(), target.x(), target.y(), target.z(), inv_voxel,
                                    std::forward<Visitor>(visitor));
    }

    bool grid_to_key(const int64_t x, const int64_t y, const int64_t z, uint64_t& key) const {
        return grid_to_key_device(x, y, z, key);
    }

    static void atomic_add_voxel_data(const VoxelCoreAccumulator& core_src,
                                      const VoxelCovarianceAccumulator& covariance_src,
                                      const VoxelColorAccumulator& color_src,
                                      const VoxelIntensityAccumulator& intensity_src, VoxelCoreData& core_dst,
                                      VoxelCovarianceData& covariance_dst, VoxelColorData& color_dst,
                                      VoxelIntensityData& intensity_dst, bool has_cov, bool has_rgb,
                                      bool has_intensity) {
        // Core data
        atomic_ref_float(core_dst.sum_x).fetch_add(core_src.sum_x);
        atomic_ref_float(core_dst.sum_y).fetch_add(core_src.sum_y);
        atomic_ref_float(core_dst.sum_z).fetch_add(core_src.sum_z);
        atomic_ref_uint32_t(core_dst.hit_count).fetch_add(core_src.hit_increment);
        atomic_ref_float(core_dst.pending_log_odds).fetch_add(core_src.log_odds_delta);

        if (has_cov) {
            atomic_ref_float(covariance_dst.sum_xx).fetch_add(covariance_src.sum_xx);
            atomic_ref_float(covariance_dst.sum_xy).fetch_add(covariance_src.sum_xy);
            atomic_ref_float(covariance_dst.sum_xz).fetch_add(covariance_src.sum_xz);
            atomic_ref_float(covariance_dst.sum_yy).fetch_add(covariance_src.sum_yy);
            atomic_ref_float(covariance_dst.sum_yz).fetch_add(covariance_src.sum_yz);
            atomic_ref_float(covariance_dst.sum_zz).fetch_add(covariance_src.sum_zz);
        }

        // Color data (only if present)
        if (has_rgb) {
            atomic_ref_float(color_dst.sum_r).fetch_add(color_src.sum_r);
            atomic_ref_float(color_dst.sum_g).fetch_add(color_src.sum_g);
            atomic_ref_float(color_dst.sum_b).fetch_add(color_src.sum_b);
            atomic_ref_float(color_dst.sum_a).fetch_add(color_src.sum_a);
        }

        // Intensity data (only if present)
        if (has_intensity) {
            atomic_ref_float(intensity_dst.sum_intensity).fetch_add(intensity_src.sum_intensity);
        }
    }

    static void rotate_covariance_upper_triangle(const Covariance& cov, const std::array<sycl::vec<float, 4>, 4>& trans,
                                                 VoxelCovarianceAccumulator& output) {
        const float cxx = cov(0, 0);
        const float cxy = cov(0, 1);
        const float cxz = cov(0, 2);
        const float cyy = cov(1, 1);
        const float cyz = cov(1, 2);
        const float czz = cov(2, 2);
        const float r00 = trans[0].x();
        const float r01 = trans[0].y();
        const float r02 = trans[0].z();
        const float r10 = trans[1].x();
        const float r11 = trans[1].y();
        const float r12 = trans[1].z();
        const float r20 = trans[2].x();
        const float r21 = trans[2].y();
        const float r22 = trans[2].z();

        const float a00 = sycl::fma(r02, cxz, sycl::fma(r01, cxy, r00 * cxx));
        const float a01 = sycl::fma(r02, cyz, sycl::fma(r01, cyy, r00 * cxy));
        const float a02 = sycl::fma(r02, czz, sycl::fma(r01, cyz, r00 * cxz));
        const float a10 = sycl::fma(r12, cxz, sycl::fma(r11, cxy, r10 * cxx));
        const float a11 = sycl::fma(r12, cyz, sycl::fma(r11, cyy, r10 * cxy));
        const float a12 = sycl::fma(r12, czz, sycl::fma(r11, cyz, r10 * cxz));
        const float a20 = sycl::fma(r22, cxz, sycl::fma(r21, cxy, r20 * cxx));
        const float a21 = sycl::fma(r22, cyz, sycl::fma(r21, cyy, r20 * cxy));
        const float a22 = sycl::fma(r22, czz, sycl::fma(r21, cyz, r20 * cxz));

        output.sum_xx = sycl::fma(a02, r02, sycl::fma(a01, r01, a00 * r00));
        output.sum_xy = sycl::fma(a02, r12, sycl::fma(a01, r11, a00 * r10));
        output.sum_xz = sycl::fma(a02, r22, sycl::fma(a01, r21, a00 * r20));
        output.sum_yy = sycl::fma(a12, r12, sycl::fma(a11, r11, a10 * r10));
        output.sum_yz = sycl::fma(a12, r22, sycl::fma(a11, r21, a10 * r20));
        output.sum_zz = sycl::fma(a22, r22, sycl::fma(a21, r21, a20 * r20));
    }

    static void encode_covariance_for_aggregation(VoxelCovarianceAccumulator& covariance) {
        Eigen::Matrix3f cov3 = Eigen::Matrix3f::Zero();
        cov3(0, 0) = covariance.sum_xx;
        cov3(0, 1) = covariance.sum_xy;
        cov3(1, 0) = covariance.sum_xy;
        cov3(0, 2) = covariance.sum_xz;
        cov3(2, 0) = covariance.sum_xz;
        cov3(1, 1) = covariance.sum_yy;
        cov3(1, 2) = covariance.sum_yz;
        cov3(2, 1) = covariance.sum_yz;
        cov3(2, 2) = covariance.sum_zz;

        const Eigen::Matrix3f log_cov3 = eigen_utils::log_spd_3x3(cov3);
        covariance.sum_xx = log_cov3(0, 0);
        covariance.sum_xy = log_cov3(0, 1);
        covariance.sum_xz = log_cov3(0, 2);
        covariance.sum_yy = log_cov3(1, 1);
        covariance.sum_yz = log_cov3(1, 2);
        covariance.sum_zz = log_cov3(2, 2);
    }

    static void decode_covariance_average(const VoxelCovarianceData& covariance, const float inv_count,
                                          Covariance* cov_output, const uint32_t index) {
        if (!cov_output) {
            return;
        }

        Eigen::Matrix3f cov3 = Eigen::Matrix3f::Zero();
        cov3(0, 0) = covariance.sum_xx * inv_count;
        cov3(0, 1) = covariance.sum_xy * inv_count;
        cov3(1, 0) = cov3(0, 1);
        cov3(0, 2) = covariance.sum_xz * inv_count;
        cov3(2, 0) = cov3(0, 2);
        cov3(1, 1) = covariance.sum_yy * inv_count;
        cov3(1, 2) = covariance.sum_yz * inv_count;
        cov3(2, 1) = cov3(1, 2);
        cov3(2, 2) = covariance.sum_zz * inv_count;
        cov3 = eigen_utils::exp_spd_3x3(cov3);
        cov_output[index].setZero();
        cov_output[index].block<3, 3>(0, 0) = cov3;
    }

    void integrate_points(const PointCloudShared& cloud, const Eigen::Isometry3f& sensor_pose, const bool has_cov,
                          const bool has_rgb, const bool has_intensity) {
        const size_t N = cloud.size();
        this->integrate_voxel_counter_->at(0) = static_cast<uint32_t>(this->voxel_num_);
        this->insertion_failure_counter_->at(0) = 0U;

        // Parallel reduction merges per-point contributions into hashed voxels.
        auto event = this->queue_.ptr->submit([&](sycl::handler& h) {
            const size_t local_size = this->compute_work_group_size();
            const size_t num_work_groups = (N + local_size - 1) / local_size;
            const size_t global_size = num_work_groups * local_size;

            auto local_voxel_data = sycl::local_accessor<VoxelLocalData>(local_size, h);
            const auto trans = eigen_utils::to_sycl_vec(sensor_pose.matrix());

            size_t power_of_2 = 1;
            while (power_of_2 < local_size) {
                power_of_2 <<= 1;
            }

            const auto point_ptr = cloud.points_ptr();
            const auto cov_ptr = has_cov ? cloud.covs_ptr() : static_cast<Covariance*>(nullptr);
            const auto rgb_ptr = has_rgb ? cloud.rgb_ptr() : static_cast<RGBType*>(nullptr);
            const auto intensity_ptr = has_intensity ? cloud.intensities_ptr() : static_cast<float*>(nullptr);
            auto key_ptr = this->key_ptr_->data();
            auto core_ptr = this->core_data_ptr_->data();
            auto covariance_ptr = this->covariance_data_ptr_->data();
            auto color_ptr = this->color_data_ptr_->data();
            auto intensity_data_ptr = this->intensity_data_ptr_->data();
            auto insertion_failure_ptr = this->insertion_failure_counter_->data();
            const auto voxel_size_inv = this->inv_voxel_size_;
            const auto current_frame = this->frame_index_;
            auto words = this->pending_words_->data();
            const auto max_probe = this->max_probe_length_;
            const auto capacity = this->capacity_;
            const float log_odds_hit = this->log_odds_hit_;

            auto load_entry = [=](VoxelLocalData& entry, const size_t idx) {
                const PointType local_point = point_ptr[idx];
                PointType world_point;
                transform::kernel::transform_point(local_point, world_point, trans);
                const uint64_t voxel_hash = filter::kernel::compute_voxel_bit(world_point, voxel_size_inv);

                entry.voxel_idx = voxel_hash;
                entry.core_acc.voxel_hash = voxel_hash;
                entry.core_acc.sum_x = world_point.x();
                entry.core_acc.sum_y = world_point.y();
                entry.core_acc.sum_z = world_point.z();
                entry.core_acc.hit_increment = 1U;
                entry.core_acc.log_odds_delta = log_odds_hit;

                entry.covariance_acc = VoxelCovarianceAccumulator{};
                if (has_cov && cov_ptr) {
                    rotate_covariance_upper_triangle(cov_ptr[idx], trans, entry.covariance_acc);
                    encode_covariance_for_aggregation(entry.covariance_acc);
                }

                if (has_rgb && rgb_ptr) {
                    const auto color = rgb_ptr[idx];
                    entry.color_acc.sum_r = color.x();
                    entry.color_acc.sum_g = color.y();
                    entry.color_acc.sum_b = color.z();
                    entry.color_acc.sum_a = color.w();
                } else {
                    entry.color_acc.sum_r = 0.0f;
                    entry.color_acc.sum_g = 0.0f;
                    entry.color_acc.sum_b = 0.0f;
                    entry.color_acc.sum_a = 0.0f;
                }

                if (has_intensity && intensity_ptr) {
                    entry.intensity_acc.sum_intensity = intensity_ptr[idx];
                } else {
                    entry.intensity_acc.sum_intensity = 0.0f;
                }
            };

            auto combine_entry = [has_cov, has_rgb, has_intensity](VoxelLocalData& dst, const VoxelLocalData& src) {
                dst.core_acc.sum_x += src.core_acc.sum_x;
                dst.core_acc.sum_y += src.core_acc.sum_y;
                dst.core_acc.sum_z += src.core_acc.sum_z;
                dst.core_acc.hit_increment += src.core_acc.hit_increment;
                dst.core_acc.log_odds_delta += src.core_acc.log_odds_delta;
                if (has_cov) {
                    dst.covariance_acc.sum_xx += src.covariance_acc.sum_xx;
                    dst.covariance_acc.sum_xy += src.covariance_acc.sum_xy;
                    dst.covariance_acc.sum_xz += src.covariance_acc.sum_xz;
                    dst.covariance_acc.sum_yy += src.covariance_acc.sum_yy;
                    dst.covariance_acc.sum_yz += src.covariance_acc.sum_yz;
                    dst.covariance_acc.sum_zz += src.covariance_acc.sum_zz;
                }
                if (has_rgb) {
                    dst.color_acc.sum_r += src.color_acc.sum_r;
                    dst.color_acc.sum_g += src.color_acc.sum_g;
                    dst.color_acc.sum_b += src.color_acc.sum_b;
                    dst.color_acc.sum_a += src.color_acc.sum_a;
                }
                if (has_intensity) {
                    dst.intensity_acc.sum_intensity += src.intensity_acc.sum_intensity;
                }
            };

            auto reset_entry = [](VoxelLocalData& entry) {
                entry.voxel_idx = VoxelConstants::invalid_coord;
                entry.core_acc = VoxelCoreAccumulator{};
                entry.covariance_acc = VoxelCovarianceAccumulator{};
                entry.color_acc = VoxelColorAccumulator{};
                entry.intensity_acc = VoxelIntensityAccumulator{};
            };

            // Configure key accessors and comparators for the shared reduction helpers.
            auto key_of_entry = [](const VoxelLocalData& entry) { return entry.voxel_idx; };
            auto compare_keys = [](uint64_t lhs, uint64_t rhs) { return lhs < rhs; };
            auto equal_keys = [](uint64_t lhs, uint64_t rhs) { return lhs == rhs; };

            if (this->queue_.is_nvidia()) {
                auto reduction = sycl::reduction(this->integrate_voxel_counter_->data(), sycl::plus<uint32_t>());
                h.parallel_for(  //
                    sycl::nd_range<1>(global_size, local_size), reduction,
                    [=](sycl::nd_item<1> item, auto& voxel_num_arg) {
                        common::local_reduction<true, VoxelLocalData>(
                            local_voxel_data.get_multi_ptr<sycl::access::decorated::no>().get(), N, local_size,
                            power_of_2, item, load_entry, combine_entry, reset_entry, VoxelConstants::invalid_coord,
                            key_of_entry, compare_keys, equal_keys);

                        const size_t lid = item.get_local_id(0);
                        if (item.get_global_id(0) >= N) {
                            return;
                        }

                        const VoxelLocalData local = local_voxel_data[lid];
                        global_reduction(
                            local, key_ptr, core_ptr, words, covariance_ptr, color_ptr, intensity_data_ptr, current_frame,
                            max_probe, capacity, [&](uint32_t add) { voxel_num_arg += add; }, has_cov, has_rgb,
                            has_intensity, insertion_failure_ptr);
                    });
            } else {
                auto voxel_ptr_counter = this->integrate_voxel_counter_->data();
                h.parallel_for(  //
                    sycl::nd_range<1>(global_size, local_size), [=](sycl::nd_item<1> item) {
                        common::local_reduction<false, VoxelLocalData>(
                            local_voxel_data.get_multi_ptr<sycl::access::decorated::no>().get(), N, local_size,
                            power_of_2, item, load_entry, combine_entry, reset_entry, VoxelConstants::invalid_coord,
                            key_of_entry, compare_keys, equal_keys);

                        const size_t lid = item.get_local_id(0);
                        if (item.get_global_id(0) >= N) {
                            return;
                        }

                        const VoxelLocalData local = local_voxel_data[lid];
                        global_reduction(
                            local, key_ptr, core_ptr, words, covariance_ptr, color_ptr, intensity_data_ptr, current_frame,
                            max_probe, capacity,
                            [&](uint32_t add) { atomic_ref_uint32_t(voxel_ptr_counter[0]).fetch_add(add); }, has_cov,
                            has_rgb, has_intensity, insertion_failure_ptr);
                    });
            }
        });

        auto host_event = sycl_utils::submit_host_task(*this->queue_.ptr, {event}, [&]() {  //
            this->voxel_num_ = static_cast<size_t>(this->integrate_voxel_counter_->at(0));
            this->insertion_failure_count_ += static_cast<uint64_t>(this->insertion_failure_counter_->at(0));
        });
        host_event.wait_and_throw();
    }

    void update_free_space(const PointCloudShared& cloud, const Eigen::Isometry3f& sensor_pose) {
        const size_t point_count = cloud.size();
        if (point_count == 0U || (this->free_space_existing_only_ && this->voxel_num_ == 0U)) {
            return;
        }

        const float sensor_x = sensor_pose.translation().x();
        const float sensor_y = sensor_pose.translation().y();
        const float sensor_z = sensor_pose.translation().z();
        const float scaled_origin_x = sensor_x * this->inv_voxel_size_;
        const float scaled_origin_y = sensor_y * this->inv_voxel_size_;
        const float scaled_origin_z = sensor_z * this->inv_voxel_size_;

        const int64_t origin_ix_host = static_cast<int64_t>(std::floor(scaled_origin_x));
        const int64_t origin_iy_host = static_cast<int64_t>(std::floor(scaled_origin_y));
        const int64_t origin_iz_host = static_cast<int64_t>(std::floor(scaled_origin_z));

        uint64_t origin_key = VoxelConstants::invalid_coord;
        const bool has_origin_key = this->grid_to_key(origin_ix_host, origin_iy_host, origin_iz_host, origin_key);

        sycl::event hit_event;
        this->origin_hit_flag_->at(0) = 0U;

        if (has_origin_key) {
            // Detect if any points fall into the sensor-origin voxel to avoid clearing true hits.
            hit_event = this->queue_.ptr->submit([&](sycl::handler& h) {
                const auto trans = eigen_utils::to_sycl_vec(sensor_pose.matrix());
                auto hit_ptr = this->origin_hit_flag_->data();
                auto hit_reduction = sycl::reduction(hit_ptr, sycl::maximum<uint32_t>());
                auto local_points_ptr = cloud.points_ptr();
                const float inv_voxel_size = this->inv_voxel_size_;
                const uint64_t origin_key_device = origin_key;

                h.parallel_for(sycl::range<1>(point_count), hit_reduction, [=](sycl::id<1> idx, auto& max_hit) {
                    const size_t i = idx[0];

                    const PointType local_point = local_points_ptr[i];
                    PointType world_point{};
                    transform::kernel::transform_point(local_point, world_point, trans);
                    const uint64_t voxel_hash = filter::kernel::compute_voxel_bit(world_point, inv_voxel_size);
                    if (voxel_hash == origin_key_device) {
                        max_hit.combine(1U);
                    }
                });
            });
        }

        if (this->free_space_existing_only_) {
            auto event = this->queue_.ptr->submit([&](sycl::handler& h) {
                h.depends_on(hit_event);

                const auto trans = eigen_utils::to_sycl_vec(sensor_pose.matrix());
                const float inv_voxel_size = this->inv_voxel_size_;
                const auto* key_ptr = this->key_ptr_->data();
                auto* core_ptr = this->core_data_ptr_->data();
                auto* words = this->pending_words_->data();
                const auto* origin_hit_ptr = this->origin_hit_flag_->data();
                const auto* local_points_ptr = cloud.points_ptr();
                const float log_miss = this->log_odds_miss_;
                const float min_log_odds = this->min_log_odds_;
                const size_t max_probe = this->max_probe_length_;
                const size_t capacity = this->capacity_;
                const uint32_t current_frame = this->frame_index_;

                h.parallel_for(sycl::range<1>(point_count), [=](sycl::id<1> idx) {
                    const size_t i = idx[0];
                    const PointType local_point = local_points_ptr[i];
                    PointType world_point;
                    transform::kernel::transform_point(local_point, world_point, trans);

                    const float world_x = world_point.x();
                    const float world_y = world_point.y();
                    const float world_z = world_point.z();

                    const float diff_x = world_x - sensor_x;
                    const float diff_y = world_y - sensor_y;
                    const float diff_z = world_z - sensor_z;
                    const float dist_sq = diff_x * diff_x + diff_y * diff_y + diff_z * diff_z;
                    if (dist_sq <= std::numeric_limits<float>::epsilon()) {
                        return;
                    }

                    const int64_t origin_ix = static_cast<int64_t>(sycl::floor(scaled_origin_x));
                    const int64_t origin_iy = static_cast<int64_t>(sycl::floor(scaled_origin_y));
                    const int64_t origin_iz = static_cast<int64_t>(sycl::floor(scaled_origin_z));
                    const int64_t target_ix = static_cast<int64_t>(sycl::floor(world_x * inv_voxel_size));
                    const int64_t target_iy = static_cast<int64_t>(sycl::floor(world_y * inv_voxel_size));
                    const int64_t target_iz = static_cast<int64_t>(sycl::floor(world_z * inv_voxel_size));

                    auto decrement_existing = [=](uint64_t key) {
                        const size_t slot = find_slot_device(key, key_ptr, max_probe, capacity);
                        if (slot != capacity && core_ptr[slot].hit_count > 0U &&
                            (core_ptr[slot].log_odds > min_log_odds ||
                             atomic_ref_float(core_ptr[slot].pending_log_odds).load() > 0.0f)) {
                            if (atomic_ref_float(core_ptr[slot].pending_log_odds).fetch_add(log_miss) == 0.0f) {
                                mark_pending(words, slot);
                            }
                            atomic_ref_uint32_t(core_ptr[slot].last_updated).store(current_frame);
                        }
                    };

                    const bool skip_origin_miss = has_origin_key ? origin_hit_ptr[0] != 0U : false;
                    if (!skip_origin_miss &&
                        (origin_ix != target_ix || origin_iy != target_iy || origin_iz != target_iz)) {
                        uint64_t origin_key_cell = VoxelConstants::invalid_coord;
                        if (grid_to_key_device(origin_ix, origin_iy, origin_iz, origin_key_cell)) {
                            decrement_existing(origin_key_cell);
                        }
                    }

                    traverse_ray_exclusive_impl(
                        sensor_x, sensor_y, sensor_z, world_x, world_y, world_z, inv_voxel_size,
                        [=](int64_t grid_x, int64_t grid_y, int64_t grid_z) {
                            uint64_t key = VoxelConstants::invalid_coord;
                            if (!grid_to_key_device(grid_x, grid_y, grid_z, key)) {
                                return true;
                            }
                            decrement_existing(key);
                            return true;
                        });
                });
            });
            event.wait_and_throw();
            return;
        }

        const int64_t shared_radius = static_cast<int64_t>(std::sqrt(static_cast<double>(point_count)) / 2.0);
        std::fill(this->expected_visit_counter_->begin(), this->expected_visit_counter_->end(), 0U);
        auto estimate_event = this->queue_.ptr->submit([&](sycl::handler& h) {
            const auto trans = eigen_utils::to_sycl_vec(sensor_pose.matrix());

            auto counter_ptr = this->expected_visit_counter_->data();
            auto local_points_ptr = cloud.points_ptr();
            const float inv_voxel_size = this->inv_voxel_size_;

            auto visits = sycl::reduction(counter_ptr, sycl::plus<uint64_t>());
            auto outside = sycl::reduction(counter_ptr + 1, sycl::plus<uint64_t>());
            h.parallel_for(
                sycl::range<1>(point_count), visits, outside, [=](sycl::id<1> idx, auto& visit_acc, auto& outside_acc) {
                    const size_t i = idx[0];

                    const PointType local_point = local_points_ptr[i];
                    PointType world_point{};
                    transform::kernel::transform_point(local_point, world_point, trans);

                    const float world_x = world_point.x();
                    const float world_y = world_point.y();
                    const float world_z = world_point.z();

                    const float diff_x = world_x - sensor_x;
                    const float diff_y = world_y - sensor_y;
                    const float diff_z = world_z - sensor_z;
                    const float dist_sq = diff_x * diff_x + diff_y * diff_y + diff_z * diff_z;
                    if (dist_sq <= std::numeric_limits<float>::epsilon()) {
                        return;
                    }

                    const float scaled_target_x = world_x * inv_voxel_size;
                    const float scaled_target_y = world_y * inv_voxel_size;
                    const float scaled_target_z = world_z * inv_voxel_size;

                    const int64_t origin_ix = static_cast<int64_t>(sycl::floor(scaled_origin_x));
                    const int64_t origin_iy = static_cast<int64_t>(sycl::floor(scaled_origin_y));
                    const int64_t origin_iz = static_cast<int64_t>(sycl::floor(scaled_origin_z));
                    const int64_t target_ix = static_cast<int64_t>(sycl::floor(scaled_target_x));
                    const int64_t target_iy = static_cast<int64_t>(sycl::floor(scaled_target_y));
                    const int64_t target_iz = static_cast<int64_t>(sycl::floor(scaled_target_z));

                    // Calculate the number of traversed voxels with the sum of axis steps
                    // between the origin and target grid coordinates. This mirrors the
                    // traversal behavior in traverse_ray_exclusive_impl without performing
                    // the full ray walk during estimation.
                    const int64_t diff_ix = sycl::abs(target_ix - origin_ix);
                    const int64_t diff_iy = sycl::abs(target_iy - origin_iy);
                    const int64_t diff_iz = sycl::abs(target_iz - origin_iz);

                    const int64_t traversal_count = diff_ix + diff_iy + diff_iz;
                    if (traversal_count > 0) {
                        visit_acc += static_cast<uint64_t>(traversal_count);
                        outside_acc +=
                            static_cast<uint64_t>(sycl::max<int64_t>(0, traversal_count - 1 - shared_radius));
                    }
                });
        });

        size_t expected_voxel_visits = 0;
        auto expected_voxel_event = sycl_utils::submit_host_task(*this->queue_.ptr, {estimate_event}, [&]() {  //
            // At distance r, at most 4*r*r + 2 distinct cells can receive a miss.
            const uint64_t r = shared_radius;
            const uint64_t inner_cells = 1 + 2 * r + 2 * r * (r + 1) * (2 * r + 1) / 3;
            expected_voxel_visits =
                std::min(this->expected_visit_counter_->at(0), inner_cells + this->expected_visit_counter_->at(1));
        });
        expected_voxel_event.wait_and_throw();

        if (expected_voxel_visits == 0U) {
            hit_event.wait_and_throw();
            return;
        }

        this->visit_bound_ = expected_voxel_visits;
        const size_t minimum_required = this->voxel_num_ + expected_voxel_visits;
        while (this->rehash_threshold_ < static_cast<float>(minimum_required) / static_cast<float>(this->capacity_)) {
            const size_t next_capacity = select_capacity(
                static_cast<size_t>(std::ceil(static_cast<double>(minimum_required) / this->rehash_threshold_)));
            if (next_capacity <= this->capacity_) {
                break;
            }
            if (!time_utils::measure_execution([&] { return this->rehash(next_capacity); }, this->rehash_us_)) {
                break;
            }
        }

        this->free_space_voxel_counter_->at(0) = static_cast<uint32_t>(this->voxel_num_);
        this->insertion_failure_counter_->at(0) = 0U;

        auto event = this->queue_.ptr->submit([&](sycl::handler& h) {
            h.depends_on(hit_event);

            const auto trans = eigen_utils::to_sycl_vec(sensor_pose.matrix());

            const float inv_voxel_size = this->inv_voxel_size_;

            auto key_ptr = this->key_ptr_->data();
            auto core_ptr = this->core_data_ptr_->data();
            auto counter_ptr = this->free_space_voxel_counter_->data();
            auto words = this->pending_words_->data();
            auto insertion_failure_ptr = this->insertion_failure_counter_->data();
            auto origin_hit_ptr = this->origin_hit_flag_->data();

            const auto local_points_ptr = cloud.points_ptr();
            const float log_miss = this->log_odds_miss_;

            const size_t max_probe = this->max_probe_length_;
            const size_t capacity = this->capacity_;
            const uint32_t current_frame = this->frame_index_;

            h.parallel_for(sycl::range<1>(point_count), [=](sycl::id<1> idx) {
                const size_t i = idx[0];

                const PointType local_point = local_points_ptr[i];
                PointType world_point;
                transform::kernel::transform_point(local_point, world_point, trans);

                const float world_x = world_point.x();
                const float world_y = world_point.y();
                const float world_z = world_point.z();

                const float diff_x = world_x - sensor_x;
                const float diff_y = world_y - sensor_y;
                const float diff_z = world_z - sensor_z;
                const float dist_sq = diff_x * diff_x + diff_y * diff_y + diff_z * diff_z;
                if (dist_sq <= std::numeric_limits<float>::epsilon()) {
                    return;
                }

                const float scaled_target_x = world_x * inv_voxel_size;
                const float scaled_target_y = world_y * inv_voxel_size;
                const float scaled_target_z = world_z * inv_voxel_size;

                const int64_t origin_ix = static_cast<int64_t>(sycl::floor(scaled_origin_x));
                const int64_t origin_iy = static_cast<int64_t>(sycl::floor(scaled_origin_y));
                const int64_t origin_iz = static_cast<int64_t>(sycl::floor(scaled_origin_z));
                const int64_t target_ix = static_cast<int64_t>(sycl::floor(scaled_target_x));
                const int64_t target_iy = static_cast<int64_t>(sycl::floor(scaled_target_y));
                const int64_t target_iz = static_cast<int64_t>(sycl::floor(scaled_target_z));

                auto accumulate_miss = [=](uint64_t key) {
                    const size_t slot = find_or_insert_slot(
                        key, key_ptr, max_probe, capacity,
                        [=](uint32_t add) { atomic_ref_uint32_t(counter_ptr[0]).fetch_add(add); },
                        insertion_failure_ptr);
                    if (slot != capacity) {
                        if (atomic_ref_float(core_ptr[slot].pending_log_odds).fetch_add(log_miss) == 0.0f) {
                            mark_pending(words, slot);
                        }
                        atomic_ref_uint32_t(core_ptr[slot].last_updated).store(current_frame);
                    }
                };

                const bool skip_origin_miss = has_origin_key ? origin_hit_ptr[0] != 0U : false;
                if (!skip_origin_miss && (origin_ix != target_ix || origin_iy != target_iy || origin_iz != target_iz)) {
                    uint64_t origin_key = VoxelConstants::invalid_coord;
                    if (grid_to_key_device(origin_ix, origin_iy, origin_iz, origin_key)) {
                        accumulate_miss(origin_key);
                    }
                }

                // Mirror the visibility traversal so that free-space updates exclude the hit voxel.
                traverse_ray_exclusive_impl(  //
                    sensor_x, sensor_y, sensor_z, world_x, world_y, world_z, inv_voxel_size,
                    [=](int64_t grid_x, int64_t grid_y, int64_t grid_z) {
                        uint64_t key = VoxelConstants::invalid_coord;
                        if (!grid_to_key_device(grid_x, grid_y, grid_z, key)) {
                            return true;
                        }

                        // Accumulate a miss observation for the current voxel on the device.
                        accumulate_miss(key);
                        return true;
                    });
            });
        });

        auto host_event = sycl_utils::submit_host_task(*this->queue_.ptr, {event}, [&]() {  //
            this->voxel_num_ = static_cast<size_t>(this->free_space_voxel_counter_->at(0));
            this->insertion_failure_count_ += static_cast<uint64_t>(this->insertion_failure_counter_->at(0));
        });
        host_event.wait_and_throw();
    }

    void apply_pending_log_odds() {
        auto event = this->queue_.ptr->submit([&](sycl::handler& h) {
            auto words = this->pending_words_->data();
            auto core_ptr = this->core_data_ptr_->data();
            const float min_log_odds = this->min_log_odds_;
            const float max_log_odds = this->max_log_odds_;
            h.parallel_for(sycl::range<1>(this->pending_words_->size()), [=](sycl::id<1> idx) {
                uint32_t mask = words[idx[0]];
                if (mask != 0U) {
                    words[idx[0]] = 0U;
                }
                while (mask != 0U) {
                    const size_t slot = idx[0] * 32 + sycl::ctz(mask);
                    mask &= mask - 1;
                    const float delta = core_ptr[slot].pending_log_odds;
                    if (delta != 0.0f) {
                        core_ptr[slot].log_odds = sycl::clamp(core_ptr[slot].log_odds + delta, min_log_odds, max_log_odds);
                        core_ptr[slot].pending_log_odds = 0.0f;
                    }
                }
            });
        });
        event.wait_and_throw();
    }

    void prune_stale_voxels() {
        const size_t N = this->capacity_;
        const uint32_t current_frame = this->frame_index_;
        const uint32_t stale_threshold = this->stale_frame_threshold_;

        if (current_frame < stale_threshold) {
            return;
        }

        this->prune_voxel_counter_->at(0) = 0U;

        auto event = this->queue_.ptr->submit([&](sycl::handler& h) {
            auto key_ptr = this->key_ptr_->data();
            auto core_ptr = this->core_data_ptr_->data();
            auto color_ptr = this->color_data_ptr_->data();
            auto intensity_ptr = this->intensity_data_ptr_->data();

            auto counter_reduction = sycl::reduction(this->prune_voxel_counter_->data(), sycl::plus<uint32_t>());

            h.parallel_for(sycl::range<1>(N), counter_reduction, [=](sycl::id<1> idx, auto& counter) {
                const size_t i = idx[0];
                if (key_ptr[i] == VoxelConstants::invalid_coord || key_ptr[i] == VoxelConstants::deleted_coord) {
                    return;
                }

                const auto last_updated = core_ptr[i].last_updated;
                // Evict voxels whose last update frame is older than the allowed threshold.
                const bool is_stale = (current_frame - last_updated) > stale_threshold;
                if (is_stale) {
                    key_ptr[i] = VoxelConstants::deleted_coord;
                    core_ptr[i] = VoxelCoreData{};
                    color_ptr[i] = VoxelColorData{};
                    intensity_ptr[i] = VoxelIntensityData{};
                    return;
                }

                counter += 1U;
            });
        });
        auto host_event = sycl_utils::submit_host_task(*this->queue_.ptr, {event}, [&]() {  //
            this->voxel_num_ = static_cast<size_t>(this->prune_voxel_counter_->at(0));
        });
        host_event.wait_and_throw();
    }

    void extract_occupied_points_impl(PointCloudShared& result, const Eigen::Vector3f& sensor_position,
                                      const float max_distance) const {
        const size_t N = this->capacity_;
        this->occupied_counter_->at(0) = 0U;

        const size_t max_output = std::min(this->voxel_num_, this->hit_slot_bound_);
        result.resize_points(max_output);
        if (this->has_cov_data_) {
            result.resize_covs(max_output);
        }
        if (this->has_rgb_data_) {
            result.resize_rgb(max_output);
        }
        if (this->has_intensity_data_) {
            result.resize_intensities(max_output);
        }

        auto event = this->queue_.ptr->submit([&](sycl::handler& h) {
            auto key_ptr = this->key_ptr_->data();
            auto core_ptr = this->core_data_ptr_->data();
            auto covariance_ptr = this->covariance_data_ptr_->data();
            auto color_ptr = this->color_data_ptr_->data();
            auto intensity_data_ptr = this->intensity_data_ptr_->data();

            auto points_ptr = result.points_ptr();
            auto cov_ptr = this->has_cov_data_ ? result.covs_ptr() : static_cast<Covariance*>(nullptr);
            auto rgb_ptr = this->has_rgb_data_ ? result.rgb_ptr() : static_cast<RGBType*>(nullptr);
            auto intensity_ptr = this->has_intensity_data_ ? result.intensities_ptr() : static_cast<float*>(nullptr);

            const float threshold = this->occupancy_threshold_log_odds_;
            const float sensor_x = sensor_position.x();
            const float sensor_y = sensor_position.y();
            const float sensor_z = sensor_position.z();
            const float max_dist = max_distance;
            const bool has_cov = this->has_cov_data_;
            const bool has_rgb = this->has_rgb_data_;
            const bool has_intensity = this->has_intensity_data_;
            auto counter_ptr = this->occupied_counter_->data();

            h.parallel_for(sycl::range<1>(N), [=](sycl::id<1> idx) {
                const size_t i = idx[0];
                if (key_ptr[i] == VoxelConstants::invalid_coord || key_ptr[i] == VoxelConstants::deleted_coord) {
                    return;
                }

                const VoxelCoreData& core = core_ptr[i];
                if (core.hit_count == 0U || core.log_odds < threshold) {
                    return;
                }

                const float inv_count = 1.0f / static_cast<float>(core.hit_count);
                const float cx = core.sum_x * inv_count;
                const float cy = core.sum_y * inv_count;
                const float cz = core.sum_z * inv_count;

                const float dx = sycl::fabs(cx - sensor_x);
                const float dy = sycl::fabs(cy - sensor_y);
                const float dz = sycl::fabs(cz - sensor_z);
                if (sycl::fmax(sycl::fmax(dx, dy), dz) > max_dist) {
                    return;
                }

                const uint32_t index = atomic_ref_uint32_t(counter_ptr[0]).fetch_add(1U);
                points_ptr[index].x() = cx;
                points_ptr[index].y() = cy;
                points_ptr[index].z() = cz;
                points_ptr[index].w() = 1.0f;

                if (has_cov && cov_ptr) {
                    const VoxelCovarianceData& covariance = covariance_ptr[i];
                    decode_covariance_average(covariance, inv_count, cov_ptr, index);
                }

                if (has_rgb && rgb_ptr) {
                    const VoxelColorData& color = color_ptr[i];
                    if (core.hit_count > 0U) {
                        rgb_ptr[index].x() = color.sum_r * inv_count;
                        rgb_ptr[index].y() = color.sum_g * inv_count;
                        rgb_ptr[index].z() = color.sum_b * inv_count;
                        rgb_ptr[index].w() = color.sum_a * inv_count;
                    } else {
                        rgb_ptr[index].setZero();
                    }
                }

                if (has_intensity && intensity_ptr) {
                    const VoxelIntensityData& intensity_data = intensity_data_ptr[i];
                    if (core.hit_count > 0U) {
                        intensity_ptr[index] = intensity_data.sum_intensity * inv_count;
                    } else {
                        intensity_ptr[index] = 0.0f;
                    }
                }
            });
        });

        auto host_event = sycl_utils::submit_host_task(*this->queue_.ptr, {event}, [&]() {  //
            const uint32_t final_count = this->occupied_counter_->at(0);
            result.resize_points(final_count);
            if (this->has_cov_data_) {
                result.resize_covs(final_count);
            }
            if (this->has_rgb_data_) {
                result.resize_rgb(final_count);
            }
            if (this->has_intensity_data_) {
                result.resize_intensities(final_count);
            }
        });
        host_event.wait_and_throw();
    }

    size_t compute_work_group_size() const {
        return sycl_utils::compute_work_group_size_for_slm(this->queue_.get_device(), sizeof(VoxelLocalData));
    }

    sycl_utils::DeviceQueue queue_;
    float voxel_size_ = 0.1f;
    float inv_voxel_size_ = 10.0f;
    float log_odds_hit_ = 0.85f;
    float log_odds_miss_ = -0.4f;
    float min_log_odds_ = -4.0f;
    float max_log_odds_ = 4.0f;
    float occupancy_threshold_log_odds_ = probability_to_log_odds(0.5f);
    bool free_space_updates_enabled_ = true;
    bool free_space_existing_only_ = false;
    bool voxel_pruning_enabled_ = true;

    bool has_cov_data_ = false;
    bool has_rgb_data_ = false;
    bool has_intensity_data_ = false;
    uint32_t frame_index_ = 0U;
    size_t hit_slot_bound_ = 0;
    size_t visit_bound_ = 0;
    double rehash_us_ = 0.0;
    uint32_t stale_frame_threshold_ = 100U;

    inline static constexpr std::array<size_t, 11> kCapacityCandidates = {
        30029, 60013, 120011, 240007, 480013, 960017, 1920001, 3840007, 7680017, 15360013, 30720007};
    size_t capacity_ = kCapacityCandidates[0];
    size_t voxel_num_ = 0;
    uint64_t rehash_count_ = 0;
    uint64_t rehash_failure_count_ = 0;
    uint64_t last_rehash_voxels_ = 0;
    uint64_t insertion_failure_count_ = 0;

    const size_t max_probe_length_ = 128;
    const float rehash_threshold_ = 0.7f;

    shared_vector_ptr<uint64_t> key_ptr_ = nullptr;
    shared_vector_ptr<VoxelCoreData> core_data_ptr_ = nullptr;
    shared_vector_ptr<VoxelCovarianceData> covariance_data_ptr_ = nullptr;
    shared_vector_ptr<VoxelColorData> color_data_ptr_ = nullptr;
    shared_vector_ptr<VoxelIntensityData> intensity_data_ptr_ = nullptr;
    shared_vector_ptr<uint32_t> extract_counter_ = nullptr;
    shared_vector_ptr<uint32_t> overlap_counter_ = nullptr;
    shared_vector_ptr<uint32_t> rehash_voxel_counter_ = nullptr;
    shared_vector_ptr<uint32_t> rehash_failure_counter_ = nullptr;
    shared_vector_ptr<uint32_t> integrate_voxel_counter_ = nullptr;
    shared_vector_ptr<uint32_t> insertion_failure_counter_ = nullptr;
    shared_vector_ptr<uint32_t> origin_hit_flag_ = nullptr;
    shared_vector_ptr<uint64_t> expected_visit_counter_;
    shared_vector_ptr<uint32_t> pending_words_;
    shared_vector_ptr<uint32_t> free_space_voxel_counter_ = nullptr;
    shared_vector_ptr<uint32_t> prune_voxel_counter_ = nullptr;
    shared_vector_ptr<uint32_t> occupied_counter_ = nullptr;
    // Serializes map updates and queries that reuse device-side counters and storage.
    std::shared_ptr<std::mutex> map_mutex_ = nullptr;
};

}  // namespace mapping
}  // namespace algorithms
}  // namespace sycl_points
