#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <queue>
#include <stdexcept>
#include <vector>

#include "sycl_points/algorithms/localization/branch_and_bound_detail.hpp"
#include "sycl_points/algorithms/localization/branch_and_bound_params.hpp"
#include "sycl_points/algorithms/localization/branch_and_bound_result.hpp"
#include "sycl_points/algorithms/localization/voxel_occupancy_map.hpp"
#include "sycl_points/utils/usm_buffer.hpp"

namespace sycl_points::algorithms::localization {

/// @brief Find a global pose in a voxel occupancy map with a best-first search at multiple resolutions.
class BranchAndBoundLocalizer {
public:
    static constexpr size_t kSmallBatchBlockThreshold = 16U;

    /// @brief Construct a localizer with the device queue and validate the parameters.
    BranchAndBoundLocalizer(const sycl_utils::DeviceQueue& queue, const BranchAndBoundParams& params)
        : queue_(queue),
          params_(params),
          device_query_points_(queue),
          score_transforms_(queue),
          score_counts_(queue) {
        const auto& p = this->params_;
        if (!std::isfinite(p.min_resolution) || p.min_resolution <= 0 || p.max_level < 0 || p.branch_factor < 2 ||
            !p.min_translation.allFinite() || !p.max_translation.allFinite() ||
            !(p.min_translation.array() <= p.max_translation.array()).all() || !p.min_rpy.allFinite() ||
            !p.max_rpy.allFinite() || !(p.min_rpy.array() <= p.max_rpy.array()).all() ||
            !std::isfinite(p.score_threshold_ratio) || p.score_threshold_ratio < 0 || p.score_threshold_ratio > 1 ||
            !std::isfinite(p.optimality_gap_ratio) || p.optimality_gap_ratio < 0.0f || p.score_batch_size == 0 ||
            (p.enable_timeout && p.timeout.count() < 0)) {
            throw std::invalid_argument("[BranchAndBoundLocalizer] invalid parameters");
        }
        this->resolutions_ = detail::level_resolutions(this->params_);
    }

    /// @brief Build the target score structure that the configured score method uses.
    ///        Use the map bounds if auto_translation_range is true.
    /// @throws std::invalid_argument if the map is empty or contains non-finite coordinates.
    void set_target(const PointCloudShared& map) {
        this->validate_cloud(map);
        Eigen::Vector3f low = Eigen::Vector3f::Constant(std::numeric_limits<float>::max());
        Eigen::Vector3f high = Eigen::Vector3f::Constant(std::numeric_limits<float>::lowest());
        for (const auto& point : *map.points) {
            low = low.cwiseMin(point.head<3>());
            high = high.cwiseMax(point.head<3>());
        }
        this->score_map_.reset();
        auto occ_map = std::make_shared<VoxelOccupancyMap>(this->queue_, this->resolutions_);
        occ_map->set_target(map);
        this->score_map_ = std::move(occ_map);
        this->target_size_ = map.size();
        if (this->params_.auto_translation_range) {
            this->min_translation_ = low;
            this->max_translation_ = high;
        } else {
            this->min_translation_ = this->params_.min_translation;
            this->max_translation_ = this->params_.max_translation;
        }
    }

    /// @brief Set a prebuilt target occupancy map and explicit translation search bounds.
    void set_target(VoxelOccupancyMap::ConstPtr map, const Eigen::Vector3f& min_translation,
                    const Eigen::Vector3f& max_translation) {
        if (!map || map->target_size() == 0) {
            throw std::invalid_argument("[BranchAndBoundLocalizer] empty prebuilt map");
        }
        if (map->level_count() != this->resolutions_.size()) {
            throw std::invalid_argument("[BranchAndBoundLocalizer] prebuilt map level count mismatch");
        }
        for (size_t level = 0; level < this->resolutions_.size(); ++level) {
            const float expected = this->resolutions_[level];
            const float tol = 1e-5f * std::max(1.0f, expected);
            if (std::abs(map->voxel_size(level) - expected) > tol) {
                throw std::invalid_argument("[BranchAndBoundLocalizer] prebuilt map resolution mismatch");
            }
        }
        this->validate_translation_range(min_translation, max_translation);
        this->score_map_ = std::move(map);
        this->target_size_ = this->score_map_->target_size();
        this->min_translation_ = min_translation;
        this->max_translation_ = max_translation;
    }

    /// @brief Update only the translation search bounds for the current target map.
    void set_translation_range(const Eigen::Vector3f& min_translation, const Eigen::Vector3f& max_translation) {
        this->validate_translation_range(min_translation, max_translation);
        this->min_translation_ = min_translation;
        this->max_translation_ = max_translation;
    }

    /// @brief Find the pose of a scan in the target map.
    /// @param scan Scan points expressed in the scan frame.
    /// @param scan_to_reference Transform from the scan frame to the reference frame.
    /// @param cancel Optional cancellation flag checked during search.
    /// @return Pose of the reference frame in the map frame (`T_map_reference`).
    /// @note The reference frame is the frame whose pose is estimated. An identity transform estimates the pose of
    ///       the scan frame in the map frame.
    /// @throws std::invalid_argument if the scan is empty, contains non-finite coordinates, or the transform is
    /// invalid.
    /// @throws std::runtime_error if no target was set.
    BranchAndBoundResult localize(const PointCloudShared& scan,
                                  const Eigen::Isometry3f& scan_to_reference = Eigen::Isometry3f::Identity(),
                                  const std::atomic<bool>* cancel = nullptr) {
        using Clock = std::chrono::steady_clock;
        const auto entry = Clock::now();
        this->validate_cloud(scan);
        if (!this->score_map_) {
            throw std::runtime_error("[BranchAndBoundLocalizer] target not set");
        }
        if (scan.size() > std::numeric_limits<uint32_t>::max()) {
            throw std::overflow_error("[BranchAndBoundLocalizer] scan exceeds score range");
        }
        if (!scan_to_reference.matrix().allFinite()) {
            throw std::invalid_argument("[BranchAndBoundLocalizer] invalid scan transform");
        }

        const auto start = Clock::now();
        BranchAndBoundResult result;
        BranchAndBoundProfile& profile = result.profile;
        const size_t num_levels = static_cast<size_t>(this->params_.max_level) + 1;
        profile.levels.resize(num_levels);
        const auto elapsed_ms = [](Clock::time_point begin, Clock::time_point end) {
            return std::chrono::duration<double, std::milli>(end - begin).count();
        };
        const auto deadline_reached = [&]() {
            return this->params_.enable_timeout && Clock::now() - start >= this->params_.timeout;
        };
        const auto cancel_requested = [&]() {
            return cancel != nullptr && cancel->load(std::memory_order_relaxed);
        };
        bool cancelled = cancel_requested();

        const TransformMatrix reference_from_scan = scan_to_reference.matrix();
        const bool is_identity = reference_from_scan.isIdentity(0.0f);

        // Pre-transform query points once and upload to device USM.
        std::vector<sycl::float4> packed_query(scan.size());
        float max_norm = 0.0f;
        const auto* scan_ptr = scan.points_ptr();
        for (size_t i = 0; i < scan.size(); ++i) {
            const PointType p = is_identity ? scan_ptr[i] : PointType(reference_from_scan * scan_ptr[i]);
            packed_query[i] = sycl::float4(p.x(), p.y(), p.z(), 1.0f);
            max_norm = std::max(max_norm, p.head<3>().norm());
        }
        this->device_query_points_.upload(packed_query.data(), packed_query.size());

        const auto angular = detail::angular_info(this->params_, this->resolutions_, max_norm);

        // Precompute sin/cos lookup tables per level for fast affine matrix assembly.
        struct TrigTable {
            std::vector<float> sr, cr, sp, cp, sy, cy;
        };
        std::vector<TrigTable> trig(num_levels);
        int max_div[3] = {1, 1, 1};
        for (int level = this->params_.max_level; level >= 0; --level) {
            for (int axis = 0; axis < 3; ++axis) {
                if (level == this->params_.max_level) {
                    max_div[axis] = angular[level].num_division[axis];
                } else {
                    max_div[axis] *= angular[level].num_division[axis];
                }
            }
            auto& tt = trig[static_cast<size_t>(level)];
            const auto& ang = angular[static_cast<size_t>(level)];
            const auto fill = [](std::vector<float>& s, std::vector<float>& c, int count, float res, float min_v) {
                s.resize(static_cast<size_t>(count));
                c.resize(static_cast<size_t>(count));
                for (int i = 0; i < count; ++i) {
                    const float angle = static_cast<float>(i) * res + min_v;
                    s[static_cast<size_t>(i)] = std::sin(angle);
                    c[static_cast<size_t>(i)] = std::cos(angle);
                }
            };
            fill(tt.sr, tt.cr, max_div[0], ang.rpy_res.x(), ang.min_rpy.x());
            fill(tt.sp, tt.cp, max_div[1], ang.rpy_res.y(), ang.min_rpy.y());
            fill(tt.sy, tt.cy, max_div[2], ang.rpy_res.z(), ang.min_rpy.z());
        }

        const float top_res = this->resolutions_.back();
        int low[3], high[3];
        for (int axis = 0; axis < 3; ++axis) {
            low[axis] = detail::checked_int(std::floor(static_cast<double>(this->min_translation_[axis]) / top_res));
            high[axis] = detail::checked_int(std::ceil(static_cast<double>(this->max_translation_[axis]) / top_res));
        }
        size_t initial_count = 1;
        auto multiply_checked = [&](size_t count) {
            if (count && initial_count > std::numeric_limits<size_t>::max() / count) {
                throw std::overflow_error("[BranchAndBoundLocalizer] candidate count overflow");
            }
            initial_count *= count;
        };
        for (int axis = 0; axis < 3; ++axis) {
            multiply_checked(static_cast<size_t>(static_cast<int64_t>(high[axis]) - low[axis] + 1));
            multiply_checked(static_cast<size_t>(angular.back().num_division[axis]));
        }

        const uint32_t threshold =
            static_cast<uint32_t>(std::floor(static_cast<double>(scan.size()) * this->params_.score_threshold_ratio));
        uint32_t best_score = threshold;
        detail::DiscreteTransformation best;
        bool have_leaf = false;
        const auto is_dominated = [&](uint32_t score) {
            if (!have_leaf) {
                return score < best_score;
            }
            if (this->params_.optimality_gap_ratio > 0.0f && best_score > threshold) {
                const double cutoff =
                    static_cast<double>(best_score) * (1.0 + static_cast<double>(this->params_.optimality_gap_ratio));
                return static_cast<double>(score) <= cutoff;
            }
            return score <= best_score;
        };

        const bool use_bucket = scan.size() <= 65536U;
        if (use_bucket) {
            this->bucket_queue_.reset(scan.size(), this->params_.max_level);
        }
        std::priority_queue<detail::DiscreteTransformation> fallback_queue;

        auto q_empty = [&]() { return use_bucket ? this->bucket_queue_.empty() : fallback_queue.empty(); };
        auto q_size = [&]() { return use_bucket ? this->bucket_queue_.size() : fallback_queue.size(); };
        auto q_push = [&](uint32_t sc, int lv, int x, int y, int z, int r, int p, int yv) {
            if (use_bucket) {
                this->bucket_queue_.push(sc, lv, x, y, z, r, p, yv);
            } else {
                fallback_queue.push({sc, lv, x, y, z, r, p, yv});
            }
        };
        auto q_pop = [&]() -> detail::DiscreteTransformation {
            if (use_bucket) {
                return this->bucket_queue_.pop();
            }
            auto c = fallback_queue.top();
            fallback_queue.pop();
            return c;
        };
        auto q_clear = [&]() {
            if (use_bucket) {
                this->bucket_queue_.clear();
            } else {
                fallback_queue = std::priority_queue<detail::DiscreteTransformation>();
            }
        };

        struct BlockCandidate {
            int bx = 0, by = 0, bz = 0;
            int roll = 0, pitch = 0, yaw = 0;
            uint8_t valid_mask = 0;
        };

        const size_t max_blocks_per_batch = std::max<size_t>(1, this->params_.score_batch_size / 8U);
        std::vector<std::vector<BlockCandidate>> block_stocks(num_levels);
        for (size_t level = 0; level < num_levels; ++level) {
            block_stocks[level].reserve(std::min(std::max<size_t>(initial_count / 8U, 64), max_blocks_per_batch));
        }
        std::vector<detail::DiscreteTransformation> small_expanded;
        small_expanded.reserve(kSmallBatchBlockThreshold * 8U);

        auto has_stock = [&]() {
            for (const auto& s : block_stocks) {
                if (!s.empty()) return true;
            }
            return false;
        };

        auto fill_affine = [](VoxelOccupancyMap::Affine3x4& a, const TrigTable& tt, int roll, int pitch, int yaw,
                              int x, int y, int z, float inv, float ox, float oy, float oz) {
            const float sr = tt.sr[static_cast<size_t>(roll)];
            const float cr = tt.cr[static_cast<size_t>(roll)];
            const float sp = tt.sp[static_cast<size_t>(pitch)];
            const float cp = tt.cp[static_cast<size_t>(pitch)];
            const float sy = tt.sy[static_cast<size_t>(yaw)];
            const float cy = tt.cy[static_cast<size_t>(yaw)];
            a.m[0] = (cy * cp) * inv;
            a.m[1] = (cy * sp * sr - sy * cr) * inv;
            a.m[2] = (cy * sp * cr + sy * sr) * inv;
            a.m[3] = static_cast<float>(x) - ox;
            a.m[4] = (sy * cp) * inv;
            a.m[5] = (sy * sp * sr + cy * cr) * inv;
            a.m[6] = (sy * sp * cr - cy * sr) * inv;
            a.m[7] = static_cast<float>(y) - oy;
            a.m[8] = (-sp) * inv;
            a.m[9] = (cp * sr) * inv;
            a.m[10] = (cp * cr) * inv;
            a.m[11] = static_cast<float>(z) - oz;
        };

        const sycl::float4* dev_query_ptr = this->device_query_points_.data();
        const size_t query_size = this->device_query_points_.size();

        auto flush_level = [&](int level) {
            auto& stock = block_stocks[static_cast<size_t>(level)];
            if (stock.empty()) {
                return;
            }
            if (cancel_requested()) {
                cancelled = true;
                stock.clear();
                return;
            }
            if (deadline_reached()) {
                result.timed_out = true;
                stock.clear();
                return;
            }
            const auto flush_begin = Clock::now();
            profile.flush_calls += 1;
            auto& level_profile = profile.levels[static_cast<size_t>(level)];
            const auto& tt = trig[static_cast<size_t>(level)];
            const auto grid_info = this->score_map_->level_grid_info(static_cast<size_t>(level));
            const float inv = this->score_map_->voxel_size_inv(static_cast<size_t>(level));
            const float ox = grid_info.use_dense ? static_cast<float>(grid_info.min_x) : 0.0f;
            const float oy = grid_info.use_dense ? static_cast<float>(grid_info.min_y) : 0.0f;
            const float oz = grid_info.use_dense ? static_cast<float>(grid_info.min_z) : 0.0f;

            for (size_t begin = 0; begin < stock.size(); begin += max_blocks_per_batch) {
                if (cancel_requested()) {
                    cancelled = true;
                    break;
                }
                if (deadline_reached()) {
                    result.timed_out = true;
                    break;
                }
                const size_t num_blocks = std::min(max_blocks_per_batch, stock.size() - begin);

                if (num_blocks < kSmallBatchBlockThreshold) {
                    const auto matrix_begin = Clock::now();
                    small_expanded.clear();
                    for (size_t b = 0; b < num_blocks; ++b) {
                        const auto& blk = stock[begin + b];
                        uint8_t mask = blk.valid_mask;
                        while (mask != 0U) {
                            const int k = __builtin_ctz(static_cast<unsigned>(mask));
                            mask &= static_cast<uint8_t>(mask - 1U);
                            small_expanded.push_back({0, level, blk.bx + (k & 1), blk.by + ((k >> 1) & 1),
                                                      blk.bz + ((k >> 2) & 1), blk.roll, blk.pitch, blk.yaw});
                        }
                    }
                    const size_t num_cands = small_expanded.size();
                    this->score_transforms_.resize(num_cands);
                    this->score_counts_.resize(num_cands);
                    auto* host_tf = this->score_transforms_.host_ptr();
                    for (size_t i = 0; i < num_cands; ++i) {
                        const auto& c = small_expanded[i];
                        fill_affine(host_tf[i], tt, c.roll, c.pitch, c.yaw, c.x, c.y, c.z, inv, ox, oy, oz);
                    }
                    const double matrix_ms = elapsed_ms(matrix_begin, Clock::now());
                    profile.flush_matrix_build_ms += matrix_ms;
                    level_profile.matrix_build_ms += matrix_ms;

                    const auto score_begin = Clock::now();
                    auto ev_h2d = this->score_transforms_.sync_to_device_async(num_cands);
                    auto ev_k = this->score_map_->score_device_async(
                        dev_query_ptr, query_size, this->score_transforms_.device_ptr(), num_cands,
                        static_cast<size_t>(level), this->score_counts_.device_ptr(), ev_h2d.evs);
                    this->score_counts_.sync_to_host_async(num_cands, ev_k.evs).wait_and_throw();
                    const double score_ms = elapsed_ms(score_begin, Clock::now());
                    profile.flush_score_wait_ms += score_ms;
                    level_profile.score_ms += score_ms;

                    const auto queue_begin = Clock::now();
                    const uint32_t* host_cnt = this->score_counts_.host_ptr();
                    uint32_t batch_max_score = 0;
                    for (size_t i = 0; i < num_cands; ++i) {
                        const auto& c = small_expanded[i];
                        const uint32_t sc = host_cnt[i];
                        batch_max_score = std::max(batch_max_score, sc);
                        if (!is_dominated(sc)) {
                            q_push(sc, level, c.x, c.y, c.z, c.roll, c.pitch, c.yaw);
                            level_profile.queued += 1;
                            profile.queued_candidates += 1;
                        }
                    }
                    level_profile.max_score = std::max(level_profile.max_score, batch_max_score);
                    profile.flush_queue_ms += elapsed_ms(queue_begin, Clock::now());
                    profile.max_queue_size = std::max(profile.max_queue_size, q_size());
                    level_profile.evaluated += num_cands;
                    profile.score_batches += 1;
                    result.evaluated_candidates += num_cands;
                } else {
                    const auto matrix_begin = Clock::now();
                    this->score_transforms_.resize(num_blocks);
                    this->score_counts_.resize(num_blocks * 8U);
                    auto* host_tf = this->score_transforms_.host_ptr();
                    for (size_t b = 0; b < num_blocks; ++b) {
                        const auto& c = stock[begin + b];
                        fill_affine(host_tf[b], tt, c.roll, c.pitch, c.yaw, c.bx, c.by, c.bz, inv, ox, oy, oz);
                    }
                    const double matrix_ms = elapsed_ms(matrix_begin, Clock::now());
                    profile.flush_matrix_build_ms += matrix_ms;
                    level_profile.matrix_build_ms += matrix_ms;

                    const auto score_begin = Clock::now();
                    auto ev_h2d = this->score_transforms_.sync_to_device_async(num_blocks);
                    auto ev_k = this->score_map_->score_block8_device_async(
                        dev_query_ptr, query_size, this->score_transforms_.device_ptr(), num_blocks,
                        static_cast<size_t>(level), this->score_counts_.device_ptr(), ev_h2d.evs);
                    this->score_counts_.sync_to_host_async(num_blocks * 8U, ev_k.evs).wait_and_throw();
                    const double score_ms = elapsed_ms(score_begin, Clock::now());
                    profile.flush_score_wait_ms += score_ms;
                    level_profile.score_ms += score_ms;

                    const auto queue_begin = Clock::now();
                    const uint32_t* host_cnt = this->score_counts_.host_ptr();
                    size_t valid_eval_count = 0;
                    uint32_t batch_max_score = 0;
                    for (size_t b = 0; b < num_blocks; ++b) {
                        const auto& blk = stock[begin + b];
                        const uint32_t* scores = host_cnt + b * 8U;
                        uint8_t mask = blk.valid_mask;
                        while (mask != 0U) {
                            const int k = __builtin_ctz(static_cast<unsigned>(mask));
                            mask &= static_cast<uint8_t>(mask - 1U);
                            ++valid_eval_count;
                            const uint32_t sc = scores[k];
                            batch_max_score = std::max(batch_max_score, sc);
                            if (!is_dominated(sc)) {
                                q_push(sc, level, blk.bx + (k & 1), blk.by + ((k >> 1) & 1), blk.bz + ((k >> 2) & 1),
                                       blk.roll, blk.pitch, blk.yaw);
                                level_profile.queued += 1;
                                profile.queued_candidates += 1;
                            }
                        }
                    }
                    level_profile.max_score = std::max(level_profile.max_score, batch_max_score);
                    profile.flush_queue_ms += elapsed_ms(queue_begin, Clock::now());
                    profile.max_queue_size = std::max(profile.max_queue_size, q_size());
                    level_profile.evaluated += valid_eval_count;
                    profile.score_batches += 1;
                    result.evaluated_candidates += valid_eval_count;
                }
            }
            stock.clear();
            profile.flush_total_ms += elapsed_ms(flush_begin, Clock::now());
        };

        auto flush_all = [&]() {
            for (int level = 0; level <= this->params_.max_level && !result.timed_out && !cancelled; ++level) {
                flush_level(level);
            }
        };

        auto branch_candidate = [&](const detail::DiscreteTransformation& candidate) {
            const auto branch_begin = Clock::now();
            const int child_level = candidate.level - 1;
            const float child_res = this->resolutions_[static_cast<size_t>(child_level)];
            const int factor = this->params_.branch_factor;
            const auto& divisions = angular[static_cast<size_t>(child_level)].num_division;
            const size_t rot_children = static_cast<size_t>(divisions.x()) * static_cast<size_t>(divisions.y()) *
                                        static_cast<size_t>(divisions.z());
            auto& child_stock = block_stocks[static_cast<size_t>(child_level)];

            for (int bi = 0; bi < factor; bi += 2) {
                const int bx = detail::checked_int(static_cast<int64_t>(candidate.x) * factor + bi);
                for (int bj = 0; bj < factor; bj += 2) {
                    const int by = detail::checked_int(static_cast<int64_t>(candidate.y) * factor + bj);
                    for (int bk = 0; bk < factor; bk += 2) {
                        const int bz = detail::checked_int(static_cast<int64_t>(candidate.z) * factor + bk);
                        uint8_t mask = 0U;
                        size_t total_in_block = 0U;
                        size_t valid_in_block = 0U;
                        for (int dz = 0; dz < 2 && (bk + dz) < factor; ++dz) {
                            const float lz = child_res * static_cast<float>(bz + dz);
                            const bool z_ok = lz + child_res > this->min_translation_.z() &&
                                              lz <= this->max_translation_.z();
                            for (int dy = 0; dy < 2 && (bj + dy) < factor; ++dy) {
                                const float ly = child_res * static_cast<float>(by + dy);
                                const bool y_ok = ly + child_res > this->min_translation_.y() &&
                                                  ly <= this->max_translation_.y();
                                for (int dx = 0; dx < 2 && (bi + dx) < factor; ++dx) {
                                    ++total_in_block;
                                    if (!z_ok || !y_ok) continue;
                                    const float lx = child_res * static_cast<float>(bx + dx);
                                    if (!(lx + child_res > this->min_translation_.x() &&
                                          lx <= this->max_translation_.x())) {
                                        continue;
                                    }
                                    mask |= static_cast<uint8_t>(1U << (dx + dy * 2 + dz * 4));
                                    ++valid_in_block;
                                }
                            }
                        }
                        if (total_in_block > valid_in_block) {
                            profile.out_of_range_candidates += (total_in_block - valid_in_block) * rot_children;
                        }
                        if (mask == 0U) {
                            continue;
                        }
                        for (int r = 0; r < divisions.x(); ++r) {
                            const int cr =
                                detail::checked_int(static_cast<int64_t>(candidate.roll) * divisions.x() + r);
                            for (int p = 0; p < divisions.y(); ++p) {
                                const int cp =
                                    detail::checked_int(static_cast<int64_t>(candidate.pitch) * divisions.y() + p);
                                for (int yv = 0; yv < divisions.z(); ++yv) {
                                    const int cyaw =
                                        detail::checked_int(static_cast<int64_t>(candidate.yaw) * divisions.z() + yv);
                                    child_stock.push_back({bx, by, bz, cr, cp, cyaw, mask});
                                }
                            }
                        }
                    }
                }
            }
            const double branch_ms = elapsed_ms(branch_begin, Clock::now());
            profile.search_branch_ms += branch_ms;
            auto& level_profile = profile.levels[static_cast<size_t>(candidate.level)];
            level_profile.branch_ms += branch_ms;
            level_profile.branched += 1;
            profile.branch_calls += 1;
        };

        profile.initial_candidates = initial_count;
        profile.prepare_ms = elapsed_ms(entry, Clock::now());

        // Score the initial grid in 2x2x2 translation blocks sharing the same rotation.
        const auto initial_begin = Clock::now();
        const double flush_before_initial = profile.flush_total_ms;
        const int top_level = this->params_.max_level;
        auto& top_stock = block_stocks[static_cast<size_t>(top_level)];
        for (int roll = 0; roll < angular.back().num_division.x() && !result.timed_out && !cancelled; ++roll) {
            for (int pitch = 0; pitch < angular.back().num_division.y() && !result.timed_out && !cancelled; ++pitch) {
                for (int yaw = 0; yaw < angular.back().num_division.z() && !result.timed_out && !cancelled; ++yaw) {
                    for (int64_t x = low[0]; x <= high[0] && !result.timed_out && !cancelled; x += 2) {
                        for (int64_t y = low[1]; y <= high[1] && !result.timed_out && !cancelled; y += 2) {
                            for (int64_t z = low[2]; z <= high[2] && !result.timed_out && !cancelled; z += 2) {
                                if (cancel_requested()) {
                                    cancelled = true;
                                    break;
                                }
                                if (deadline_reached()) {
                                    result.timed_out = true;
                                    break;
                                }
                                uint8_t mask = 0U;
                                for (int dz = 0; dz < 2; ++dz) {
                                    if (z + dz > high[2]) continue;
                                    for (int dy = 0; dy < 2; ++dy) {
                                        if (y + dy > high[1]) continue;
                                        for (int dx = 0; dx < 2; ++dx) {
                                            if (x + dx > high[0]) continue;
                                            mask |= static_cast<uint8_t>(1U << (dx + dy * 2 + dz * 4));
                                        }
                                    }
                                }
                                if (mask != 0U) {
                                    top_stock.push_back({static_cast<int>(x), static_cast<int>(y), static_cast<int>(z),
                                                         roll, pitch, yaw, mask});
                                    if (top_stock.size() >= max_blocks_per_batch) {
                                        flush_level(top_level);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if (!cancelled) {
            flush_level(top_level);
        } else {
            top_stock.clear();
        }
        const auto initial_end = Clock::now();
        profile.initial_flush_ms = profile.flush_total_ms - flush_before_initial;
        profile.initial_enumerate_ms = elapsed_ms(initial_begin, initial_end) - profile.initial_flush_ms;

        // The deadline includes initial scores, even if no candidate remains in the queue.
        if (!cancelled && deadline_reached()) {
            result.timed_out = true;
        }

        const auto search_begin = Clock::now();
        const double flush_before_search = profile.flush_total_ms;

        // Initial greedy dive: follow the best path down to level 0 to establish a tight lower bound quickly.
        const size_t max_dive_steps = static_cast<size_t>(std::max(1, this->params_.max_level)) * 2U;
        size_t dive_steps = 0U;
        while (!cancelled && !result.timed_out && !have_leaf && dive_steps < max_dive_steps && !q_empty()) {
            if (cancel_requested()) {
                cancelled = true;
                break;
            }
            if (deadline_reached()) {
                result.timed_out = true;
                break;
            }
            auto candidate = q_pop();
            if (is_dominated(candidate.score)) {
                profile.pruned_candidates += q_size() + 1;
                profile.levels[static_cast<size_t>(candidate.level)].pruned += 1;
                q_clear();
                break;
            }
            if (candidate.is_leaf()) {
                if (!this->leaf_translation_in_range(candidate)) {
                    profile.out_of_range_candidates += 1;
                    continue;
                }
                best_score = candidate.score;
                best = candidate;
                have_leaf = true;
                profile.leaf_candidates += 1;
                profile.levels[0].leaves += 1;
                break;
            }
            ++dive_steps;
            const int child_level = candidate.level - 1;
            branch_candidate(candidate);
            flush_level(child_level);
        }

        while (!cancelled && !result.timed_out && (!q_empty() || has_stock())) {
            if (cancel_requested()) {
                cancelled = true;
                break;
            }
            if (deadline_reached()) {
                result.timed_out = true;
                break;
            }
            if (q_empty()) {
                flush_all();
                continue;
            }
            auto candidate = q_pop();
            if (is_dominated(candidate.score)) {
                profile.pruned_candidates += q_size() + 1;
                profile.levels[static_cast<size_t>(candidate.level)].pruned += 1;
                q_clear();
                if (!has_stock()) {
                    break;
                }
                flush_all();
                continue;
            }
            if (candidate.is_leaf()) {
                // The coarse grid can produce leaves outside the requested translation range.
                if (!this->leaf_translation_in_range(candidate)) {
                    profile.out_of_range_candidates += 1;
                    continue;
                }
                best_score = candidate.score;
                best = candidate;
                have_leaf = true;
                profile.leaf_candidates += 1;
                profile.levels[0].leaves += 1;
            } else {
                const int child_level = candidate.level - 1;
                branch_candidate(candidate);
                if (block_stocks[static_cast<size_t>(child_level)].size() >= max_blocks_per_batch) {
                    flush_level(child_level);
                }
            }
            if (q_empty() && has_stock()) {
                flush_all();
            }
        }
        const auto search_end = Clock::now();
        profile.search_flush_ms = profile.flush_total_ms - flush_before_search;
        profile.search_bookkeeping_ms =
            std::max(0.0, elapsed_ms(search_begin, search_end) - profile.search_flush_ms - profile.search_branch_ms);

        const auto finalize_begin = Clock::now();
        result.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (have_leaf) {
            result.inlier = best_score;
            result.score_ratio = static_cast<float>(best_score) / static_cast<float>(scan.size());
        }
        for (int level = 0; level <= this->params_.max_level; ++level) {
            const auto& lp = profile.levels[static_cast<size_t>(level)];
            if (lp.evaluated > 0U) {
                result.deepest_evaluated_level = level;
                result.max_observed_inlier = lp.max_score;
                result.max_observed_score_ratio = static_cast<float>(lp.max_score) / static_cast<float>(scan.size());
                break;
            }
        }
        const bool usable_leaf = have_leaf && best_score > threshold;
        result.converged = usable_leaf && !cancelled && (!result.timed_out || this->params_.accept_best_on_timeout);
        if (result.converged) {
            result.T.matrix() =
                best.create_matrix(this->params_.min_resolution, angular[0].rpy_res, angular[0].min_rpy);
        }
        profile.finalize_ms = elapsed_ms(finalize_begin, Clock::now());
        profile.total_ms = elapsed_ms(entry, Clock::now());
        return result;
    }

    /// @brief Get the current parameters.
    const BranchAndBoundParams& params() const { return this->params_; }
    /// @brief Get the voxel resolution per level.
    const std::vector<float>& resolutions() const { return this->resolutions_; }
    /// @brief Get the number of points in the current target.
    size_t target_size() const { return this->target_size_; }

private:
    static void validate_translation_range(const Eigen::Vector3f& min_translation,
                                           const Eigen::Vector3f& max_translation) {
        if (!min_translation.allFinite() || !max_translation.allFinite() ||
            !(min_translation.array() <= max_translation.array()).all()) {
            throw std::invalid_argument("[BranchAndBoundLocalizer] invalid translation range");
        }
    }
    /// @brief Test if the cell of a leaf overlaps the requested translation range.
    /// @note The leaf cell is one minimum-resolution voxel wide.
    ///       As a result, the pose can be below the minimum translation by this width.
    bool leaf_translation_in_range(const detail::DiscreteTransformation& leaf) const {
        const float res = this->params_.min_resolution;
        const Eigen::Vector3f lower(res * static_cast<float>(leaf.x), res * static_cast<float>(leaf.y),
                                    res * static_cast<float>(leaf.z));
        const Eigen::Array3f upper = lower.array() + res;
        return (upper > this->min_translation_.array()).all() && (lower.array() <= this->max_translation_.array()).all();
    }

    static void validate_cloud(const PointCloudShared& cloud) {
        if (!cloud.points || cloud.size() == 0) {
            throw std::invalid_argument("[BranchAndBoundLocalizer] empty cloud");
        }
        for (const auto& point : *cloud.points) {
            if (!point.allFinite()) {
                throw std::invalid_argument("[BranchAndBoundLocalizer] non-finite point");
            }
        }
    }

    sycl_utils::DeviceQueue queue_;
    BranchAndBoundParams params_;
    std::vector<float> resolutions_;
    VoxelOccupancyMap::ConstPtr score_map_;
    sycl_utils::DeviceBuffer<sycl::float4> device_query_points_;
    sycl_utils::TransferBuffer<VoxelOccupancyMap::Affine3x4> score_transforms_;
    sycl_utils::TransferBuffer<uint32_t> score_counts_;
    detail::BucketQueue bucket_queue_;
    size_t target_size_ = 0;
    Eigen::Vector3f min_translation_ = Eigen::Vector3f::Zero();
    Eigen::Vector3f max_translation_ = Eigen::Vector3f::Zero();

public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

}  // namespace sycl_points::algorithms::localization
