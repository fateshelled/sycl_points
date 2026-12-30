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

    /// @brief Suspendable state for time-sliced Branch-and-Bound search.
    struct SearchSession {
        enum class Phase { ENUMERATE_INITIAL, INITIAL_DIVE, SEARCH, DONE };

        struct TrigTable {
            std::vector<float> sr, cr, sp, cp, sy, cy;
        };

        struct BlockCandidate {
            int bx = 0, by = 0, bz = 0;
            int roll = 0, pitch = 0, yaw = 0;
            uint8_t valid_mask = 0;
        };

        Phase phase = Phase::DONE;
        VoxelOccupancyMap::ConstPtr score_map;
        Eigen::Vector3f min_translation = Eigen::Vector3f::Zero();
        Eigen::Vector3f max_translation = Eigen::Vector3f::Zero();
        size_t scan_size = 0U;

        std::vector<detail::AngularInfo> angular;
        std::vector<TrigTable> trig;
        int low[3] = {0, 0, 0};
        int high[3] = {0, 0, 0};
        size_t initial_count = 0U;
        uint32_t threshold = 0U;

        // Cursor for initial grid enumeration.
        int init_roll = 0;
        int init_pitch = 0;
        int init_yaw = 0;
        int64_t init_x = 0;
        int64_t init_y = 0;
        int64_t init_z = 0;
        bool init_enum_done = false;

        bool use_bucket = false;
        std::priority_queue<detail::DiscreteTransformation> fallback_queue;
        size_t max_blocks_per_batch = 1U;
        std::vector<std::vector<BlockCandidate>> block_stocks;
        std::vector<detail::DiscreteTransformation> small_expanded;

        uint32_t best_score = 0U;
        detail::DiscreteTransformation best;
        bool have_leaf = false;
        size_t dive_steps = 0U;
        size_t max_dive_steps = 0U;

        double accumulated_elapsed_ms = 0.0;
        bool cancelled = false;
        bool timed_out = false;
        size_t evaluated_candidates = 0U;
        BranchAndBoundProfile profile;

        double initial_total_ms = 0.0;
        double initial_flush_before = 0.0;
        double search_total_ms = 0.0;
        double search_flush_before = 0.0;
        bool initial_finalized = false;
        bool search_started = false;
        bool search_finalized = false;

        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    };

    /// @brief Initialize a suspendable Branch-and-Bound search session.
    /// @note Only one active session may run on a given localizer instance at a time because device buffers and the
    ///       bucket queue are reused across calls.
    SearchSession start_search(const PointCloudShared& scan,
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

        SearchSession session;
        session.score_map = this->score_map_;
        session.min_translation = this->min_translation_;
        session.max_translation = this->max_translation_;
        session.scan_size = scan.size();

        const size_t num_levels = static_cast<size_t>(this->params_.max_level) + 1U;
        session.profile.levels.resize(num_levels);

        const auto cancel_requested = [&]() {
            return cancel != nullptr && cancel->load(std::memory_order_relaxed);
        };
        if (cancel_requested()) {
            session.cancelled = true;
            session.phase = SearchSession::Phase::DONE;
            session.profile.prepare_ms = std::chrono::duration<double, std::milli>(Clock::now() - entry).count();
            return session;
        }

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

        session.angular = detail::angular_info(this->params_, this->resolutions_, max_norm);

        // Precompute sin/cos lookup tables per level for fast affine matrix assembly.
        session.trig.resize(num_levels);
        int max_div[3] = {1, 1, 1};
        for (int level = this->params_.max_level; level >= 0; --level) {
            for (int axis = 0; axis < 3; ++axis) {
                if (level == this->params_.max_level) {
                    max_div[axis] = session.angular[static_cast<size_t>(level)].num_division[axis];
                } else {
                    max_div[axis] *= session.angular[static_cast<size_t>(level)].num_division[axis];
                }
            }
            auto& tt = session.trig[static_cast<size_t>(level)];
            const auto& ang = session.angular[static_cast<size_t>(level)];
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
        for (int axis = 0; axis < 3; ++axis) {
            session.low[axis] =
                detail::checked_int(std::floor(static_cast<double>(session.min_translation[axis]) / top_res));
            session.high[axis] =
                detail::checked_int(std::ceil(static_cast<double>(session.max_translation[axis]) / top_res));
        }
        size_t initial_count = 1U;
        auto multiply_checked = [&](size_t count) {
            if (count && initial_count > std::numeric_limits<size_t>::max() / count) {
                throw std::overflow_error("[BranchAndBoundLocalizer] candidate count overflow");
            }
            initial_count *= count;
        };
        for (int axis = 0; axis < 3; ++axis) {
            multiply_checked(static_cast<size_t>(static_cast<int64_t>(session.high[axis]) - session.low[axis] + 1));
            multiply_checked(static_cast<size_t>(session.angular.back().num_division[axis]));
        }
        session.initial_count = initial_count;

        session.threshold =
            static_cast<uint32_t>(std::floor(static_cast<double>(scan.size()) * this->params_.score_threshold_ratio));
        session.best_score = session.threshold;

        session.use_bucket = scan.size() <= 65536U;
        if (session.use_bucket) {
            this->bucket_queue_.reset(scan.size(), this->params_.max_level);
        }

        session.max_blocks_per_batch = std::max<size_t>(1U, this->params_.score_batch_size / 8U);
        session.block_stocks.resize(num_levels);
        for (size_t level = 0; level < num_levels; ++level) {
            session.block_stocks[level].reserve(
                std::min(std::max<size_t>(initial_count / 8U, 64U), session.max_blocks_per_batch));
        }
        session.small_expanded.reserve(kSmallBatchBlockThreshold * 8U);

        session.init_roll = 0;
        session.init_pitch = 0;
        session.init_yaw = 0;
        session.init_x = session.low[0];
        session.init_y = session.low[1];
        session.init_z = session.low[2];
        session.init_enum_done = false;

        session.max_dive_steps = static_cast<size_t>(std::max(1, this->params_.max_level)) * 2U;
        session.profile.initial_candidates = initial_count;
        session.profile.prepare_ms = std::chrono::duration<double, std::milli>(Clock::now() - entry).count();
        session.phase = SearchSession::Phase::ENUMERATE_INITIAL;
        return session;
    }

    /// @brief Advance a search session until `time_slice` expires, or the search completes/cancels/times out.
    /// @param time_slice Execution time budget for this call (<= 0 runs to completion).
    /// @return true when the session has reached Phase::DONE, false if more calls are needed.
    bool step_search(SearchSession& session, const std::chrono::milliseconds time_slice,
                     const std::atomic<bool>* cancel = nullptr) {
        if (session.phase == SearchSession::Phase::DONE) {
            return true;
        }

        using Clock = std::chrono::steady_clock;
        const auto elapsed_ms = [](Clock::time_point begin, Clock::time_point end) {
            return std::chrono::duration<double, std::milli>(end - begin).count();
        };

        const auto slice_begin = Clock::now();
        const double base_elapsed_ms = session.accumulated_elapsed_ms;
        const double budget_ms = static_cast<double>(time_slice.count());
        const bool use_budget = time_slice.count() > 0;
        bool made_progress = false;

        const auto total_elapsed_now = [&]() { return base_elapsed_ms + elapsed_ms(slice_begin, Clock::now()); };
        const auto deadline_reached = [&]() {
            return this->params_.enable_timeout &&
                   total_elapsed_now() >= static_cast<double>(this->params_.timeout.count());
        };
        const auto budget_reached = [&]() {
            return use_budget && made_progress && elapsed_ms(slice_begin, Clock::now()) >= budget_ms;
        };
        const auto cancel_requested = [&]() {
            return cancel != nullptr && cancel->load(std::memory_order_relaxed);
        };

        const auto is_dominated = [&](uint32_t score) {
            if (!session.have_leaf) {
                return score < session.best_score;
            }
            if (this->params_.optimality_gap_ratio > 0.0f && session.best_score > session.threshold) {
                const double cutoff = static_cast<double>(session.best_score) *
                                      (1.0 + static_cast<double>(this->params_.optimality_gap_ratio));
                return static_cast<double>(score) <= cutoff;
            }
            return score <= session.best_score;
        };

        auto q_empty = [&]() {
            return session.use_bucket ? this->bucket_queue_.empty() : session.fallback_queue.empty();
        };
        auto q_size = [&]() {
            return session.use_bucket ? this->bucket_queue_.size() : session.fallback_queue.size();
        };
        auto q_push = [&](uint32_t sc, int lv, int x, int y, int z, int r, int p, int yv) {
            if (session.use_bucket) {
                this->bucket_queue_.push(sc, lv, x, y, z, r, p, yv);
            } else {
                session.fallback_queue.push({sc, lv, x, y, z, r, p, yv});
            }
        };
        auto q_pop = [&]() -> detail::DiscreteTransformation {
            if (session.use_bucket) {
                return this->bucket_queue_.pop();
            }
            auto c = session.fallback_queue.top();
            session.fallback_queue.pop();
            return c;
        };
        auto q_clear = [&]() {
            if (session.use_bucket) {
                this->bucket_queue_.clear();
            } else {
                session.fallback_queue = std::priority_queue<detail::DiscreteTransformation>();
            }
        };

        auto has_stock = [&]() {
            for (const auto& s : session.block_stocks) {
                if (!s.empty()) return true;
            }
            return false;
        };

        auto fill_affine = [](VoxelOccupancyMap::Affine3x4& a, const SearchSession::TrigTable& tt, int roll,
                              int pitch, int yaw, int x, int y, int z, float inv, float ox, float oy, float oz) {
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
        auto& profile = session.profile;

        // Returns true if the level stock was completely drained, false if yielded on time slice / stop.
        auto flush_level = [&](int level) -> bool {
            auto& stock = session.block_stocks[static_cast<size_t>(level)];
            if (stock.empty()) {
                return true;
            }
            if (cancel_requested()) {
                session.cancelled = true;
                stock.clear();
                return true;
            }
            if (deadline_reached()) {
                session.timed_out = true;
                stock.clear();
                return true;
            }
            if (budget_reached()) {
                return false;
            }

            const auto flush_begin = Clock::now();
            profile.flush_calls += 1;
            auto& level_profile = profile.levels[static_cast<size_t>(level)];
            const auto& tt = session.trig[static_cast<size_t>(level)];
            const auto grid_info = session.score_map->level_grid_info(static_cast<size_t>(level));
            const float inv = session.score_map->voxel_size_inv(static_cast<size_t>(level));
            const float ox = grid_info.use_dense ? static_cast<float>(grid_info.min_x) : 0.0f;
            const float oy = grid_info.use_dense ? static_cast<float>(grid_info.min_y) : 0.0f;
            const float oz = grid_info.use_dense ? static_cast<float>(grid_info.min_z) : 0.0f;

            size_t processed_blocks = 0U;
            bool aborted = false;
            bool yielded = false;
            for (size_t begin = 0; begin < stock.size(); begin += session.max_blocks_per_batch) {
                if (cancel_requested()) {
                    session.cancelled = true;
                    aborted = true;
                    break;
                }
                if (deadline_reached()) {
                    session.timed_out = true;
                    aborted = true;
                    break;
                }
                if (budget_reached()) {
                    yielded = true;
                    break;
                }
                const size_t num_blocks = std::min(session.max_blocks_per_batch, stock.size() - begin);

                if (num_blocks < kSmallBatchBlockThreshold) {
                    const auto matrix_begin = Clock::now();
                    session.small_expanded.clear();
                    for (size_t b = 0; b < num_blocks; ++b) {
                        const auto& blk = stock[begin + b];
                        uint8_t mask = blk.valid_mask;
                        while (mask != 0U) {
                            const int k = __builtin_ctz(static_cast<unsigned>(mask));
                            mask &= static_cast<uint8_t>(mask - 1U);
                            session.small_expanded.push_back({0, level, blk.bx + (k & 1), blk.by + ((k >> 1) & 1),
                                                              blk.bz + ((k >> 2) & 1), blk.roll, blk.pitch, blk.yaw});
                        }
                    }
                    const size_t num_cands = session.small_expanded.size();
                    this->score_transforms_.resize(num_cands);
                    this->score_counts_.resize(num_cands);
                    auto* host_tf = this->score_transforms_.host_ptr();
                    for (size_t i = 0; i < num_cands; ++i) {
                        const auto& c = session.small_expanded[i];
                        fill_affine(host_tf[i], tt, c.roll, c.pitch, c.yaw, c.x, c.y, c.z, inv, ox, oy, oz);
                    }
                    const double matrix_ms = elapsed_ms(matrix_begin, Clock::now());
                    profile.flush_matrix_build_ms += matrix_ms;
                    level_profile.matrix_build_ms += matrix_ms;

                    const auto score_begin = Clock::now();
                    auto ev_h2d = this->score_transforms_.sync_to_device_async(num_cands);
                    auto ev_k = session.score_map->score_device_async(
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
                        const auto& c = session.small_expanded[i];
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
                    session.evaluated_candidates += num_cands;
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
                    auto ev_k = session.score_map->score_block8_device_async(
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
                    session.evaluated_candidates += valid_eval_count;
                }
                processed_blocks = begin + num_blocks;
                made_progress = true;
            }
            if (aborted) {
                stock.clear();
            } else if (yielded) {
                if (processed_blocks > 0U) {
                    stock.erase(stock.begin(), stock.begin() + static_cast<std::ptrdiff_t>(processed_blocks));
                }
            } else {
                stock.clear();
            }
            profile.flush_total_ms += elapsed_ms(flush_begin, Clock::now());
            return !yielded;
        };

        auto flush_all = [&]() -> bool {
            for (int level = 0; level <= this->params_.max_level && !session.timed_out && !session.cancelled; ++level) {
                if (!flush_level(level)) {
                    return false;
                }
            }
            return true;
        };

        auto branch_candidate = [&](const detail::DiscreteTransformation& candidate) {
            const auto branch_begin = Clock::now();
            const int child_level = candidate.level - 1;
            const float child_res = this->resolutions_[static_cast<size_t>(child_level)];
            const int factor = this->params_.branch_factor;
            const auto& divisions = session.angular[static_cast<size_t>(child_level)].num_division;
            const size_t rot_children = static_cast<size_t>(divisions.x()) * static_cast<size_t>(divisions.y()) *
                                        static_cast<size_t>(divisions.z());
            auto& child_stock = session.block_stocks[static_cast<size_t>(child_level)];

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
                            const bool z_ok = lz + child_res > session.min_translation.z() &&
                                              lz <= session.max_translation.z();
                            for (int dy = 0; dy < 2 && (bj + dy) < factor; ++dy) {
                                const float ly = child_res * static_cast<float>(by + dy);
                                const bool y_ok = ly + child_res > session.min_translation.y() &&
                                                  ly <= session.max_translation.y();
                                for (int dx = 0; dx < 2 && (bi + dx) < factor; ++dx) {
                                    ++total_in_block;
                                    if (!z_ok || !y_ok) continue;
                                    const float lx = child_res * static_cast<float>(bx + dx);
                                    if (!(lx + child_res > session.min_translation.x() &&
                                          lx <= session.max_translation.x())) {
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

        auto finish_slice = [&]() -> bool {
            session.accumulated_elapsed_ms = total_elapsed_now();
            return session.phase == SearchSession::Phase::DONE;
        };

        if (cancel_requested()) {
            session.cancelled = true;
            session.phase = SearchSession::Phase::DONE;
            return finish_slice();
        }
        if (deadline_reached()) {
            session.timed_out = true;
            session.phase = SearchSession::Phase::DONE;
            return finish_slice();
        }

        // Phase 1: Initial grid enumeration & scoring.
        if (session.phase == SearchSession::Phase::ENUMERATE_INITIAL) {
            const auto phase_begin = Clock::now();
            const int top_level = this->params_.max_level;
            auto& top_stock = session.block_stocks[static_cast<size_t>(top_level)];
            const auto& top_div = session.angular.back().num_division;
            bool yielded = false;

            while (!session.init_enum_done && !session.timed_out && !session.cancelled) {
                if (cancel_requested()) {
                    session.cancelled = true;
                    break;
                }
                if (deadline_reached()) {
                    session.timed_out = true;
                    break;
                }
                if (budget_reached()) {
                    yielded = true;
                    break;
                }

                uint8_t mask = 0U;
                for (int dz = 0; dz < 2; ++dz) {
                    if (session.init_z + dz > session.high[2]) continue;
                    for (int dy = 0; dy < 2; ++dy) {
                        if (session.init_y + dy > session.high[1]) continue;
                        for (int dx = 0; dx < 2; ++dx) {
                            if (session.init_x + dx > session.high[0]) continue;
                            mask |= static_cast<uint8_t>(1U << (dx + dy * 2 + dz * 4));
                        }
                    }
                }
                if (mask != 0U) {
                    top_stock.push_back({static_cast<int>(session.init_x), static_cast<int>(session.init_y),
                                         static_cast<int>(session.init_z), session.init_roll, session.init_pitch,
                                         session.init_yaw, mask});
                }

                // Advance cursor.
                session.init_z += 2;
                if (session.init_z > session.high[2]) {
                    session.init_z = session.low[2];
                    session.init_y += 2;
                    if (session.init_y > session.high[1]) {
                        session.init_y = session.low[1];
                        session.init_x += 2;
                        if (session.init_x > session.high[0]) {
                            session.init_x = session.low[0];
                            ++session.init_yaw;
                            if (session.init_yaw >= top_div.z()) {
                                session.init_yaw = 0;
                                ++session.init_pitch;
                                if (session.init_pitch >= top_div.y()) {
                                    session.init_pitch = 0;
                                    ++session.init_roll;
                                    if (session.init_roll >= top_div.x()) {
                                        session.init_enum_done = true;
                                    }
                                }
                            }
                        }
                    }
                }

                if (top_stock.size() >= session.max_blocks_per_batch) {
                    if (!flush_level(top_level)) {
                        yielded = true;
                        break;
                    }
                }
            }

            if (!yielded && !session.cancelled && !session.timed_out && !top_stock.empty()) {
                if (!flush_level(top_level)) {
                    yielded = true;
                }
            } else if (session.cancelled || session.timed_out) {
                top_stock.clear();
            }

            session.initial_total_ms += elapsed_ms(phase_begin, Clock::now());
            if (yielded) {
                return finish_slice();
            }

            if (!session.initial_finalized) {
                profile.initial_flush_ms = profile.flush_total_ms - session.initial_flush_before;
                profile.initial_enumerate_ms = std::max(0.0, session.initial_total_ms - profile.initial_flush_ms);
                session.initial_finalized = true;
            }
            if (!session.cancelled && deadline_reached()) {
                session.timed_out = true;
            }
            if (session.cancelled || session.timed_out) {
                session.phase = SearchSession::Phase::DONE;
                return finish_slice();
            }
            session.search_flush_before = profile.flush_total_ms;
            session.search_started = true;
            session.phase = SearchSession::Phase::INITIAL_DIVE;
        }

        // Phase 2: Initial greedy dive to establish a tight lower bound quickly.
        if (session.phase == SearchSession::Phase::INITIAL_DIVE) {
            const auto phase_begin = Clock::now();
            bool yielded = false;
            while (!session.cancelled && !session.timed_out) {
                if (cancel_requested()) {
                    session.cancelled = true;
                    break;
                }
                if (deadline_reached()) {
                    session.timed_out = true;
                    break;
                }
                if (budget_reached()) {
                    yielded = true;
                    break;
                }
                if (has_stock()) {
                    if (!flush_all()) {
                        yielded = true;
                        break;
                    }
                    continue;
                }
                if (session.have_leaf || session.dive_steps >= session.max_dive_steps || q_empty()) {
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
                    if (!this->leaf_translation_in_range(candidate, session.min_translation, session.max_translation)) {
                        profile.out_of_range_candidates += 1;
                        continue;
                    }
                    session.best_score = candidate.score;
                    session.best = candidate;
                    session.have_leaf = true;
                    profile.leaf_candidates += 1;
                    profile.levels[0].leaves += 1;
                    break;
                }
                ++session.dive_steps;
                const int child_level = candidate.level - 1;
                branch_candidate(candidate);
                if (!flush_level(child_level)) {
                    yielded = true;
                    break;
                }
            }
            session.search_total_ms += elapsed_ms(phase_begin, Clock::now());
            if (yielded) {
                return finish_slice();
            }
            if (session.cancelled || session.timed_out) {
                session.phase = SearchSession::Phase::DONE;
            } else {
                session.phase = SearchSession::Phase::SEARCH;
            }
        }

        // Phase 3: Best-first branch-and-bound search.
        if (session.phase == SearchSession::Phase::SEARCH) {
            const auto phase_begin = Clock::now();
            bool yielded = false;
            while (!session.cancelled && !session.timed_out && (!q_empty() || has_stock())) {
                if (cancel_requested()) {
                    session.cancelled = true;
                    break;
                }
                if (deadline_reached()) {
                    session.timed_out = true;
                    break;
                }
                if (budget_reached()) {
                    yielded = true;
                    break;
                }
                if (q_empty()) {
                    if (!flush_all()) {
                        yielded = true;
                        break;
                    }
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
                    if (!flush_all()) {
                        yielded = true;
                        break;
                    }
                    continue;
                }
                if (candidate.is_leaf()) {
                    // The coarse grid can produce leaves outside the requested translation range.
                    if (!this->leaf_translation_in_range(candidate, session.min_translation, session.max_translation)) {
                        profile.out_of_range_candidates += 1;
                        continue;
                    }
                    session.best_score = candidate.score;
                    session.best = candidate;
                    session.have_leaf = true;
                    profile.leaf_candidates += 1;
                    profile.levels[0].leaves += 1;
                } else {
                    const int child_level = candidate.level - 1;
                    branch_candidate(candidate);
                    if (session.block_stocks[static_cast<size_t>(child_level)].size() >= session.max_blocks_per_batch) {
                        if (!flush_level(child_level)) {
                            yielded = true;
                            break;
                        }
                    }
                }
                if (q_empty() && has_stock()) {
                    if (!flush_all()) {
                        yielded = true;
                        break;
                    }
                }
            }
            session.search_total_ms += elapsed_ms(phase_begin, Clock::now());
            if (yielded) {
                return finish_slice();
            }
            session.phase = SearchSession::Phase::DONE;
        }

        if (session.phase == SearchSession::Phase::DONE && session.search_started && !session.search_finalized) {
            profile.search_flush_ms = profile.flush_total_ms - session.search_flush_before;
            profile.search_bookkeeping_ms =
                std::max(0.0, session.search_total_ms - profile.search_flush_ms - profile.search_branch_ms);
            session.search_finalized = true;
        }
        return finish_slice();
    }

    /// @brief Build the final BranchAndBoundResult from a completed (or aborted) SearchSession.
    BranchAndBoundResult finish_search(SearchSession& session) const {
        using Clock = std::chrono::steady_clock;
        const auto finalize_begin = Clock::now();
        session.phase = SearchSession::Phase::DONE;

        BranchAndBoundResult result;
        result.elapsed_ms = session.accumulated_elapsed_ms;
        result.evaluated_candidates = session.evaluated_candidates;
        result.timed_out = session.timed_out;
        result.profile = session.profile;

        if (session.have_leaf && session.scan_size > 0U) {
            result.inlier = session.best_score;
            result.score_ratio = static_cast<float>(session.best_score) / static_cast<float>(session.scan_size);
        }
        if (session.scan_size > 0U) {
            for (int level = 0; level <= this->params_.max_level; ++level) {
                const auto& lp = result.profile.levels[static_cast<size_t>(level)];
                if (lp.evaluated > 0U) {
                    result.deepest_evaluated_level = level;
                    result.max_observed_inlier = lp.max_score;
                    result.max_observed_score_ratio =
                        static_cast<float>(lp.max_score) / static_cast<float>(session.scan_size);
                    break;
                }
            }
        }
        const bool usable_leaf = session.have_leaf && session.best_score > session.threshold;
        result.converged =
            usable_leaf && !session.cancelled && (!result.timed_out || this->params_.accept_best_on_timeout);
        if (result.converged && !session.angular.empty()) {
            result.T.matrix() = session.best.create_matrix(this->params_.min_resolution, session.angular[0].rpy_res,
                                                          session.angular[0].min_rpy);
        }
        result.profile.finalize_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - finalize_begin).count();
        result.profile.total_ms =
            result.profile.prepare_ms + session.accumulated_elapsed_ms + result.profile.finalize_ms;
        return result;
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
        SearchSession session = this->start_search(scan, scan_to_reference, cancel);
        this->step_search(session, std::chrono::milliseconds(0), cancel);
        return this->finish_search(session);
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
    bool leaf_translation_in_range(const detail::DiscreteTransformation& leaf,
                                   const Eigen::Vector3f& min_translation,
                                   const Eigen::Vector3f& max_translation) const {
        const float res = this->params_.min_resolution;
        const Eigen::Vector3f lower(res * static_cast<float>(leaf.x), res * static_cast<float>(leaf.y),
                                    res * static_cast<float>(leaf.z));
        const Eigen::Array3f upper = lower.array() + res;
        return (upper > min_translation.array()).all() && (lower.array() <= max_translation.array()).all();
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
