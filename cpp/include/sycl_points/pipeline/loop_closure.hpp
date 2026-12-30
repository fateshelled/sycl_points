#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

#include "sycl_points/algorithms/filter/voxel_downsampling.hpp"
#include "sycl_points/algorithms/graph/pose_graph_solver.hpp"
#include "sycl_points/algorithms/knn/kdtree.hpp"
#include "sycl_points/algorithms/localization/branch_and_bound.hpp"
#include "sycl_points/algorithms/localization/voxel_occupancy_map.hpp"
#include "sycl_points/algorithms/registration/registration.hpp"
#include "sycl_points/points/point_cloud.hpp"
#include "sycl_points/utils/sycl_utils.hpp"

namespace sycl_points {
namespace pipeline {

/// @brief Build default Branch-and-Bound parameters tuned for local submap loop search.
inline algorithms::localization::BranchAndBoundParams make_default_loop_bnb_params() {
    algorithms::localization::BranchAndBoundParams params;
    params.min_resolution = 0.5f;
    params.max_level = 4;
    params.branch_factor = 2;
    params.score_threshold_ratio = 0.4f;
    params.enable_timeout = true;
    params.timeout = std::chrono::milliseconds(5000);
    params.optimality_gap_ratio = 0.05f;
    params.accept_best_on_timeout = true;
    params.score_batch_size = 10000U;
    params.auto_translation_range = false;
    return params;
}

/// @brief Parameters for asynchronous Branch-and-Bound loop-closure detection.
struct LoopClosureParams {
    bool enable = false;
    /// @brief Minimum submap index gap (`to_id - from_id`) required for loop candidates.
    size_t min_submap_gap = 5U;
    /// @brief Minimum cumulative travel distance [m] between `from_id` and `to_id`.
    float min_travel_distance = 20.0f;
    /// @brief Euclidean search radius [m] around the current submap pose in map frame.
    float search_radius = 20.0f;
    /// @brief Maximum number of past submap candidates evaluated per query submap.
    size_t max_candidates_per_submap = 3U;
    /// @brief Maximum number of verified loop edges accepted per query submap.
    size_t max_loops_per_submap = 1U;
    /// @brief Maximum queued query submap IDs waiting for loop detection (0 = unlimited).
    size_t max_pending_queries = 4U;
    /// @brief Voxel size [m] used to downsample clouds for BnB scoring (<= 0 disables downsampling).
    float bnb_voxel_size = 0.5f;
    /// @brief Half-width [m] of the BnB translation search box around the initial relative pose.
    Eigen::Vector3f bnb_search_translation = Eigen::Vector3f(10.0f, 10.0f, 4.0f);
    /// @brief Half-width [rad] of the BnB roll/pitch/yaw search range around the initial relative pose.
    Eigen::Vector3f bnb_search_rpy = Eigen::Vector3f(0.17453293f, 0.17453293f, 0.78539816f);
    /// @brief Underlying Branch-and-Bound localizer parameters.
    algorithms::localization::BranchAndBoundParams bnb = make_default_loop_bnb_params();

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

/// @brief GICP verification thresholds for loop-closure edge acceptance.
struct LoopVerificationParams {
    float inlier_ratio_threshold = 0.5f;
    float max_translation_change = 5.0f;
    float max_rotation_change_deg = 20.0f;
    float gicp_information_scale = 1.0f;
};

/// @brief Validate loop-closure and GICP verification parameters.
inline void validate_loop_closure_params(const LoopClosureParams& params, const LoopVerificationParams& verification) {
    if (params.min_submap_gap < 2U) {
        throw std::invalid_argument("LoopClosureParams::min_submap_gap must be at least 2");
    }
    if (!std::isfinite(params.min_travel_distance) || params.min_travel_distance < 0.0f) {
        throw std::invalid_argument("LoopClosureParams::min_travel_distance must be non-negative");
    }
    if (!std::isfinite(params.search_radius) || params.search_radius <= 0.0f) {
        throw std::invalid_argument("LoopClosureParams::search_radius must be positive");
    }
    if (params.max_candidates_per_submap == 0U) {
        throw std::invalid_argument("LoopClosureParams::max_candidates_per_submap must be positive");
    }
    if (params.max_loops_per_submap == 0U) {
        throw std::invalid_argument("LoopClosureParams::max_loops_per_submap must be positive");
    }
    if (!std::isfinite(params.bnb_voxel_size)) {
        throw std::invalid_argument("LoopClosureParams::bnb_voxel_size must be finite");
    }
    if (!params.bnb_search_translation.allFinite() || (params.bnb_search_translation.array() < 0.0f).any()) {
        throw std::invalid_argument("LoopClosureParams::bnb_search_translation must be finite and non-negative");
    }
    if (!params.bnb_search_rpy.allFinite() || (params.bnb_search_rpy.array() < 0.0f).any()) {
        throw std::invalid_argument("LoopClosureParams::bnb_search_rpy must be finite and non-negative");
    }
    if (!std::isfinite(params.bnb.min_resolution) || params.bnb.min_resolution <= 0.0f) {
        throw std::invalid_argument("LoopClosureParams::bnb.min_resolution must be positive");
    }
    if (params.bnb.max_level < 0) {
        throw std::invalid_argument("LoopClosureParams::bnb.max_level must be non-negative");
    }
    if (params.bnb.branch_factor < 2) {
        throw std::invalid_argument("LoopClosureParams::bnb.branch_factor must be at least 2");
    }
    if (!std::isfinite(params.bnb.score_threshold_ratio) || params.bnb.score_threshold_ratio < 0.0f ||
        params.bnb.score_threshold_ratio > 1.0f) {
        throw std::invalid_argument("LoopClosureParams::bnb.score_threshold_ratio must be in [0, 1]");
    }
    if (params.bnb.score_batch_size == 0U) {
        throw std::invalid_argument("LoopClosureParams::bnb.score_batch_size must be positive");
    }
    if (params.bnb.enable_timeout && params.bnb.timeout.count() < 0) {
        throw std::invalid_argument("LoopClosureParams::bnb.timeout must be non-negative");
    }
    if (!std::isfinite(params.bnb.optimality_gap_ratio) || params.bnb.optimality_gap_ratio < 0.0f) {
        throw std::invalid_argument("LoopClosureParams::bnb.optimality_gap_ratio must be finite and non-negative");
    }
    if (!std::isfinite(verification.inlier_ratio_threshold) || verification.inlier_ratio_threshold < 0.0f ||
        verification.inlier_ratio_threshold > 1.0f) {
        throw std::invalid_argument("LoopVerificationParams::inlier_ratio_threshold must be in [0, 1]");
    }
    if (!std::isfinite(verification.max_translation_change) || verification.max_translation_change <= 0.0f) {
        throw std::invalid_argument("LoopVerificationParams::max_translation_change must be positive");
    }
    if (!std::isfinite(verification.max_rotation_change_deg) || verification.max_rotation_change_deg <= 0.0f) {
        throw std::invalid_argument("LoopVerificationParams::max_rotation_change_deg must be positive");
    }
    if (!std::isfinite(verification.gicp_information_scale) || verification.gicp_information_scale <= 0.0f) {
        throw std::invalid_argument("LoopVerificationParams::gicp_information_scale must be positive");
    }
}

/// @brief Submap snapshot transferred from the mapping thread to the loop detector.
/// @note Provide either `shared_registration_cloud` or `registration_cloud`. The shared cloud is used without copying
///       when it was allocated in the same SYCL context as the detector queue; it must not be modified afterwards.
///       Otherwise it is copied once into the detector context.
struct LoopSubmapSnapshot {
    size_t id = 0U;
    Eigen::Isometry3f T_odom_S = Eigen::Isometry3f::Identity();
    Eigen::Isometry3f T_map_S = Eigen::Isometry3f::Identity();
    /// @brief Immutable registration cloud (points + covariances) shared with the mapping thread (zero-copy).
    PointCloudShared::ConstPtr shared_registration_cloud = nullptr;
    /// @brief Host copy of the registration cloud, used when `shared_registration_cloud` is not set.
    PointCloudCPU registration_cloud;

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

/// @brief Verified loop-closure edge produced by BnB + GICP registration.
struct LoopClosureDetection {
    size_t from = 0U;
    size_t to = 0U;
    Eigen::Isometry3f Z = Eigen::Isometry3f::Identity();  // T_from_to
    Eigen::Matrix<double, 6, 6> information = Eigen::Matrix<double, 6, 6>::Identity();
    float inlier_ratio = 0.0f;
    float translation_change = 0.0f;
    float rotation_change_deg = 0.0f;
    float error = 0.0f;
    float bnb_score_ratio = 0.0f;
    uint32_t bnb_inlier = 0U;
    double bnb_elapsed_ms = 0.0;
    double gicp_elapsed_ms = 0.0;

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

/// @brief Diagnostic outcome for a single submap-to-submap loop candidate evaluation.
struct LoopClosureAttempt {
    enum class Status {
        BNB_TIMED_OUT,
        BNB_REJECTED,
        GICP_REJECTED,
        INFORMATION_REJECTED,
        ACCEPTED,
        EXCEPTION,
    };

    size_t from = 0U;
    size_t to = 0U;
    float candidate_distance = 0.0f;
    float bnb_score_ratio = 0.0f;
    uint32_t bnb_inlier = 0U;
    float bnb_max_observed_score_ratio = 0.0f;
    uint32_t bnb_max_observed_inlier = 0U;
    int bnb_deepest_level = -1;
    float bnb_score_threshold_ratio = 0.0f;
    bool bnb_converged = false;
    bool bnb_timed_out = false;
    double bnb_elapsed_ms = 0.0;
    bool gicp_ran = false;
    bool gicp_converged = false;
    float gicp_inlier_ratio = 0.0f;
    float gicp_translation_change = 0.0f;
    float gicp_rotation_change_deg = 0.0f;
    double gicp_elapsed_ms = 0.0;
    Status status = Status::BNB_REJECTED;
};

inline const char* to_string(const LoopClosureAttempt::Status status) {
    switch (status) {
        case LoopClosureAttempt::Status::BNB_TIMED_OUT:
            return "bnb_timeout";
        case LoopClosureAttempt::Status::BNB_REJECTED:
            return "bnb_rejected";
        case LoopClosureAttempt::Status::GICP_REJECTED:
            return "gicp_rejected";
        case LoopClosureAttempt::Status::INFORMATION_REJECTED:
            return "info_rejected";
        case LoopClosureAttempt::Status::ACCEPTED:
            return "accepted";
        case LoopClosureAttempt::Status::EXCEPTION:
            return "exception";
    }
    return "unknown";
}

/// @brief Diagnostic counters for asynchronous loop detection.
struct LoopClosureStats {
    uint64_t submaps_enqueued = 0U;
    uint64_t queries_processed = 0U;
    uint64_t queries_dropped = 0U;
    uint64_t candidates_tested = 0U;
    uint64_t bnb_accepted = 0U;
    uint64_t bnb_timed_out = 0U;
    uint64_t gicp_verified = 0U;
    uint64_t loops_applied = 0U;
    double last_query_ms = 0.0;
    double max_query_ms = 0.0;
    double total_query_ms = 0.0;
};

/// @brief Synchronous submap-to-submap loop detector combining Branch-and-Bound and GICP verification.
/// @note Intended to run on a single thread using its own SYCL DeviceQueue.
class LoopClosureDetector {
public:
    LoopClosureDetector(const sycl_utils::DeviceQueue& queue, const LoopClosureParams& params = LoopClosureParams(),
                        const LoopVerificationParams& verification = LoopVerificationParams())
        : queue_(queue),
          params_(params),
          verification_(verification),
          bnb_localizer_(queue, make_effective_bnb_params(params)),
          registration_(queue) {
        validate_loop_closure_params(this->params_, this->verification_);
        if (this->params_.bnb_voxel_size > 0.0f) {
            this->bnb_voxel_grid_ = std::make_unique<algorithms::filter::VoxelGrid>(
                this->queue_, this->params_.bnb_voxel_size);
        }
    }

    /// @brief Register a finalized submap snapshot into the detector database.
    void add_submap(LoopSubmapSnapshot snapshot) {
        StoredSubmap entry;
        entry.id = snapshot.id;
        entry.T_odom_S = snapshot.T_odom_S;
        entry.T_map_S = snapshot.T_map_S;
        if (this->has_last_odom_translation_) {
            this->cumulative_travel_distance_ +=
                (snapshot.T_odom_S.translation() - this->last_odom_translation_).norm();
        } else {
            this->has_last_odom_translation_ = true;
        }
        this->last_odom_translation_ = snapshot.T_odom_S.translation();
        entry.travel_distance = this->cumulative_travel_distance_;

        if (snapshot.T_odom_S.matrix().allFinite() && snapshot.T_map_S.matrix().allFinite()) {
            PointCloudShared::ConstPtr reg_cloud;
            try {
                reg_cloud = this->resolve_registration_cloud(snapshot);
            } catch (const std::exception&) {
                reg_cloud = nullptr;
            }
            if (reg_cloud && reg_cloud->size() >= 4U && reg_cloud->has_cov()) {
                entry.registration_cloud = reg_cloud;
                entry.bnb_cloud = this->build_bnb_cloud(reg_cloud);
                if (entry.bnb_cloud && entry.bnb_cloud->size() > 0U) {
                    entry.centroid = compute_centroid(*entry.bnb_cloud->points);
                    entry.usable = true;
                }
            }
        }
        if (!entry.usable) {
            entry.registration_cloud = nullptr;
            entry.bnb_cloud = nullptr;
        }
        this->submaps_[entry.id] = std::move(entry);
    }

    /// @brief True when USM allocations made with `a` can be used by kernels submitted to `b` without copying.
    static bool shares_context(const sycl_utils::DeviceQueue& a, const sycl_utils::DeviceQueue& b) {
        return a.ptr && b.ptr && a.ptr->get_context() == b.ptr->get_context();
    }

    /// @brief Update stored map-frame poses after pose-graph optimization.
    void update_poses(const std::vector<std::pair<size_t, Eigen::Isometry3f>>& poses) {
        for (const auto& [id, T_map_S] : poses) {
            if (!T_map_S.matrix().allFinite()) {
                continue;
            }
            const auto it = this->submaps_.find(id);
            if (it != this->submaps_.end()) {
                it->second.T_map_S = T_map_S;
            }
        }
    }

    /// @brief Detect and GICP-verify loop closures for `query_id` against past submaps.
    std::vector<LoopClosureDetection> detect(const size_t query_id, const std::atomic<bool>* cancel = nullptr) {
        using Clock = std::chrono::steady_clock;
        const auto query_begin = Clock::now();
        ++this->stats_.queries_processed;
        this->last_attempts_.clear();

        std::vector<LoopClosureDetection> detections;
        auto finish_query = [&]() -> std::vector<LoopClosureDetection> {
            const double elapsed_ms =
                std::chrono::duration<double, std::milli>(Clock::now() - query_begin).count();
            this->stats_.last_query_ms = elapsed_ms;
            this->stats_.max_query_ms = std::max(this->stats_.max_query_ms, elapsed_ms);
            this->stats_.total_query_ms += elapsed_ms;
            return detections;
        };

        if (is_cancelled(cancel)) {
            return finish_query();
        }

        const auto query_it = this->submaps_.find(query_id);
        if (query_it == this->submaps_.end() || !query_it->second.usable) {
            return finish_query();
        }
        const StoredSubmap& query = query_it->second;

        struct Candidate {
            size_t id = 0U;
            float distance = 0.0f;
        };
        std::vector<Candidate> candidates;
        for (const auto& [from_id, cand] : this->submaps_) {
            if (from_id >= query_id) {
                break;
            }
            if (!cand.usable) {
                continue;
            }
            if (query_id - from_id < this->params_.min_submap_gap) {
                continue;
            }
            if (query.travel_distance - cand.travel_distance < this->params_.min_travel_distance) {
                continue;
            }
            if (this->verified_pairs_.count({from_id, query_id}) > 0U) {
                continue;
            }
            const float distance = (query.T_map_S.translation() - cand.T_map_S.translation()).norm();
            if (distance <= this->params_.search_radius) {
                candidates.push_back({from_id, distance});
            }
        }

        if (candidates.empty()) {
            return finish_query();
        }

        std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
            if (a.distance != b.distance) {
                return a.distance < b.distance;
            }
            return a.id < b.id;
        });
        if (candidates.size() > this->params_.max_candidates_per_submap) {
            candidates.resize(this->params_.max_candidates_per_submap);
        }

        algorithms::localization::VoxelOccupancyMap::ConstPtr query_occ_map;
        try {
            auto occ_map = std::make_shared<algorithms::localization::VoxelOccupancyMap>(
                this->queue_, this->bnb_localizer_.resolutions());
            occ_map->set_target(*query.bnb_cloud);
            query_occ_map = std::move(occ_map);
        } catch (const std::exception&) {
            return finish_query();
        }

        algorithms::knn::KDTree::Ptr query_kdtree;

        for (const auto& candidate : candidates) {
            if (is_cancelled(cancel) || detections.size() >= this->params_.max_loops_per_submap) {
                break;
            }
            const auto cand_it = this->submaps_.find(candidate.id);
            if (cand_it == this->submaps_.end() || !cand_it->second.usable) {
                continue;
            }
            const StoredSubmap& from = cand_it->second;
            ++this->stats_.candidates_tested;

            LoopClosureAttempt attempt;
            attempt.from = from.id;
            attempt.to = query.id;
            attempt.candidate_distance = candidate.distance;

            try {
                const Eigen::Isometry3f T_to_from_init = query.T_map_S.inverse() * from.T_map_S;
                const Eigen::Matrix3f R_0 = T_to_from_init.linear();
                const Eigen::Vector3f c_from = from.centroid;

                Eigen::Isometry3f scan_to_ref = Eigen::Isometry3f::Identity();
                scan_to_ref.linear() = R_0;
                scan_to_ref.translation() = -R_0 * c_from;

                const Eigen::Vector3f t_center = T_to_from_init * c_from;
                const Eigen::Vector3f min_t = t_center - this->params_.bnb_search_translation;
                const Eigen::Vector3f max_t = t_center + this->params_.bnb_search_translation;
                this->bnb_localizer_.set_target(query_occ_map, min_t, max_t);

                const auto bnb_res = this->bnb_localizer_.localize(*from.bnb_cloud, scan_to_ref, cancel);
                if (is_cancelled(cancel)) {
                    break;
                }
                attempt.bnb_score_ratio = bnb_res.score_ratio;
                attempt.bnb_inlier = bnb_res.inlier;
                attempt.bnb_max_observed_score_ratio = bnb_res.max_observed_score_ratio;
                attempt.bnb_max_observed_inlier = bnb_res.max_observed_inlier;
                attempt.bnb_deepest_level = bnb_res.deepest_evaluated_level;
                attempt.bnb_score_threshold_ratio = this->params_.bnb.score_threshold_ratio;
                attempt.bnb_converged = bnb_res.converged;
                attempt.bnb_timed_out = bnb_res.timed_out;
                attempt.bnb_elapsed_ms = bnb_res.elapsed_ms;
                if (bnb_res.timed_out) {
                    ++this->stats_.bnb_timed_out;
                }
                if (!bnb_res.converged) {
                    attempt.status = bnb_res.timed_out ? LoopClosureAttempt::Status::BNB_TIMED_OUT
                                                       : LoopClosureAttempt::Status::BNB_REJECTED;
                    this->last_attempts_.push_back(attempt);
                    continue;
                }
                ++this->stats_.bnb_accepted;

                const Eigen::Isometry3f T_to_from_bnb = bnb_res.T * scan_to_ref;
                const Eigen::Isometry3f bnb_Z_from_to = T_to_from_bnb.inverse();

                if (!query_kdtree) {
                    query_kdtree = algorithms::knn::KDTree::build(this->queue_, *query.registration_cloud);
                }
                const PointCloudShared& query_reg = *query.registration_cloud;
                const PointCloudShared& from_reg_shared = *from.registration_cloud;

                const auto gicp_begin = Clock::now();
                const auto reg_res = this->registration_.align(from_reg_shared, query_reg, *query_kdtree,
                                                               T_to_from_bnb.matrix());
                const double gicp_elapsed_ms =
                    std::chrono::duration<double, std::milli>(Clock::now() - gicp_begin).count();

                const float inlier_ratio =
                    from_reg_shared.size() > 0U
                        ? static_cast<float>(reg_res.inlier) / static_cast<float>(from_reg_shared.size())
                        : 0.0f;
                const Eigen::Isometry3f measured = reg_res.T;  // T_to_from
                const Eigen::Isometry3f delta = bnb_Z_from_to * measured;
                const float translation_change = delta.translation().norm();
                constexpr float kRadToDeg = 57.29577951308232f;
                const float rotation_change_deg = Eigen::AngleAxisf(delta.rotation()).angle() * kRadToDeg;

                attempt.gicp_ran = true;
                attempt.gicp_converged = reg_res.converged;
                attempt.gicp_inlier_ratio = inlier_ratio;
                attempt.gicp_translation_change = translation_change;
                attempt.gicp_rotation_change_deg = rotation_change_deg;
                attempt.gicp_elapsed_ms = gicp_elapsed_ms;

                if (!reg_res.converged || inlier_ratio < this->verification_.inlier_ratio_threshold ||
                    translation_change > this->verification_.max_translation_change ||
                    rotation_change_deg > this->verification_.max_rotation_change_deg) {
                    attempt.status = LoopClosureAttempt::Status::GICP_REJECTED;
                    this->last_attempts_.push_back(attempt);
                    continue;
                }

                const Eigen::Isometry3f edge_Z = measured.inverse();  // T_from_to
                algorithms::registration::LinearizedResult final_lin;
                final_lin.H = reg_res.H_raw;
                final_lin.error = reg_res.error_raw;
                final_lin.inlier = reg_res.inlier;
                try {
                    final_lin = this->registration_.compute_linearized_result(from_reg_shared, query_reg,
                                                                              *query_kdtree, measured.matrix());
                } catch (const std::exception&) {
                    // Fall back to the final alignment iteration linearization.
                }

                const auto s_sq = algorithms::graph::PoseGraphSolver::reduced_chi2_scale(
                    static_cast<double>(final_lin.error), final_lin.inlier);
                if (!s_sq.has_value()) {
                    attempt.status = LoopClosureAttempt::Status::INFORMATION_REJECTED;
                    this->last_attempts_.push_back(attempt);
                    continue;
                }
                const double calibrated_scale =
                    static_cast<double>(this->verification_.gicp_information_scale) / (*s_sq);
                const auto info = algorithms::graph::PoseGraphSolver::information_from_gicp_hessian(
                    final_lin.H, edge_Z, calibrated_scale);
                if (!info.has_value()) {
                    attempt.status = LoopClosureAttempt::Status::INFORMATION_REJECTED;
                    this->last_attempts_.push_back(attempt);
                    continue;
                }

                LoopClosureDetection det;
                det.from = from.id;
                det.to = query.id;
                det.Z = edge_Z;
                det.information = *info;
                det.inlier_ratio = inlier_ratio;
                det.translation_change = translation_change;
                det.rotation_change_deg = rotation_change_deg;
                det.error = reg_res.error;
                det.bnb_score_ratio = bnb_res.score_ratio;
                det.bnb_inlier = bnb_res.inlier;
                det.bnb_elapsed_ms = bnb_res.elapsed_ms;
                det.gicp_elapsed_ms = gicp_elapsed_ms;

                attempt.status = LoopClosureAttempt::Status::ACCEPTED;
                this->last_attempts_.push_back(attempt);
                this->verified_pairs_.insert({det.from, det.to});
                ++this->stats_.gicp_verified;
                detections.push_back(det);
            } catch (const std::exception&) {
                attempt.status = LoopClosureAttempt::Status::EXCEPTION;
                this->last_attempts_.push_back(attempt);
                continue;
            }
        }

        return finish_query();
    }

    const LoopClosureStats& stats() const { return this->stats_; }
    const std::vector<LoopClosureAttempt>& last_attempts() const { return this->last_attempts_; }
    size_t submap_count() const { return this->submaps_.size(); }

private:
    struct StoredSubmap {
        size_t id = 0U;
        Eigen::Isometry3f T_odom_S = Eigen::Isometry3f::Identity();
        Eigen::Isometry3f T_map_S = Eigen::Isometry3f::Identity();
        float travel_distance = 0.0f;
        bool usable = false;
        /// @brief Registration cloud with covariances (shared with the mapping thread when contexts match).
        PointCloudShared::ConstPtr registration_cloud = nullptr;
        /// @brief Downsampled points for BnB scoring (aliases `registration_cloud` when downsampling is disabled).
        PointCloudShared::ConstPtr bnb_cloud = nullptr;
        Eigen::Vector3f centroid = Eigen::Vector3f::Zero();

        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    };

    static algorithms::localization::BranchAndBoundParams make_effective_bnb_params(const LoopClosureParams& params) {
        auto bnb = params.bnb;
        bnb.auto_translation_range = false;
        bnb.min_translation = -params.bnb_search_translation;
        bnb.max_translation = params.bnb_search_translation;
        bnb.min_rpy = -params.bnb_search_rpy;
        bnb.max_rpy = params.bnb_search_rpy;
        return bnb;
    }

    static bool is_cancelled(const std::atomic<bool>* cancel) {
        return cancel != nullptr && cancel->load(std::memory_order_relaxed);
    }

    static Eigen::Vector3f compute_centroid(const PointContainerShared& points) {
        Eigen::Vector3d sum = Eigen::Vector3d::Zero();
        for (const auto& p : points) {
            sum += p.head<3>().cast<double>();
        }
        return (sum / static_cast<double>(points.size())).cast<float>();
    }

    static PointCloudCPU copy_to_host(const PointCloudShared& cloud) {
        PointCloudCPU out;
        if (!cloud.points) {
            return out;
        }
        out.points->assign(cloud.points->begin(), cloud.points->end());
        if (cloud.has_cov()) {
            out.covs->assign(cloud.covs->begin(), cloud.covs->end());
        }
        return out;
    }

    /// @brief Obtain a registration cloud usable with this detector's queue, avoiding copies when possible.
    PointCloudShared::ConstPtr resolve_registration_cloud(const LoopSubmapSnapshot& snapshot) const {
        if (snapshot.shared_registration_cloud) {
            const auto& shared = snapshot.shared_registration_cloud;
            if (shares_context(shared->queue, this->queue_)) {
                return shared;
            }
            // Different SYCL context: USM cannot be passed to our kernels, so copy once via host memory.
            return std::make_shared<PointCloudShared>(this->queue_, copy_to_host(*shared));
        }
        const auto& host = snapshot.registration_cloud;
        if (host.points && !host.points->empty()) {
            return std::make_shared<PointCloudShared>(this->queue_, host);
        }
        return nullptr;
    }

    PointCloudShared::ConstPtr build_bnb_cloud(const PointCloudShared::ConstPtr& registration_cloud) {
        if (!registration_cloud || registration_cloud->size() == 0U) {
            return nullptr;
        }
        if (!this->bnb_voxel_grid_) {
            // BnB only reads point positions, so the registration cloud can be used directly.
            return registration_cloud;
        }
        try {
            auto out = std::make_shared<PointCloudShared>(this->queue_);
            this->bnb_voxel_grid_->downsampling(*registration_cloud->points, *out->points);
            if (out->size() > 0U) {
                return out;
            }
        } catch (const std::exception&) {
            // Fall back to the full registration points if downsampling fails.
        }
        return registration_cloud;
    }

    sycl_utils::DeviceQueue queue_;
    LoopClosureParams params_;
    LoopVerificationParams verification_;
    algorithms::localization::BranchAndBoundLocalizer bnb_localizer_;
    algorithms::registration::Registration registration_;
    std::unique_ptr<algorithms::filter::VoxelGrid> bnb_voxel_grid_;

    std::map<size_t, StoredSubmap> submaps_;
    std::set<std::pair<size_t, size_t>> verified_pairs_;
    Eigen::Vector3f last_odom_translation_ = Eigen::Vector3f::Zero();
    bool has_last_odom_translation_ = false;
    float cumulative_travel_distance_ = 0.0f;
    LoopClosureStats stats_;
    std::vector<LoopClosureAttempt> last_attempts_;

public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

/// @brief Externally driven worker running LoopClosureDetector one queued query at a time.
class LoopClosureWorker {
public:
    LoopClosureWorker(const sycl_utils::DeviceQueue& queue, const LoopClosureParams& params = LoopClosureParams(),
                      const LoopVerificationParams& verification = LoopVerificationParams())
        : queue_(queue), detector_(queue_, params, verification), max_pending_queries_(params.max_pending_queries) {}

    LoopClosureWorker(const LoopClosureWorker&) = delete;
    LoopClosureWorker& operator=(const LoopClosureWorker&) = delete;
    LoopClosureWorker(LoopClosureWorker&&) = delete;
    LoopClosureWorker& operator=(LoopClosureWorker&&) = delete;

    ~LoopClosureWorker() { this->finish(true); }

    /// @brief Enqueue a finalized submap snapshot and trigger a loop-closure query for it.
    void enqueue_submap(LoopSubmapSnapshot snapshot) {
        const size_t id = snapshot.id;
        std::lock_guard<std::mutex> lock(this->input_mutex_);
        if (this->stop_after_drain_ || this->cancel_flag_.load(std::memory_order_relaxed)) {
            return;
        }
        this->pending_submaps_.push_back(std::move(snapshot));
        this->pending_query_ids_.push_back(id);
        ++this->submaps_enqueued_;
        if (this->max_pending_queries_ > 0U && this->pending_query_ids_.size() > this->max_pending_queries_) {
            this->pending_query_ids_.pop_front();
            ++this->queries_dropped_;
        }
    }

    /// @brief Push updated map-frame submap poses after pose-graph optimization.
    void update_poses(std::vector<std::pair<size_t, Eigen::Isometry3f>> poses) {
        if (poses.empty()) {
            return;
        }
        std::lock_guard<std::mutex> lock(this->input_mutex_);
        if (this->stop_after_drain_ || this->cancel_flag_.load(std::memory_order_relaxed)) {
            return;
        }
        this->latest_poses_ = std::move(poses);
        this->has_pending_poses_ = true;
    }

    /// @brief Check whether queued submaps, pose updates, or queries are waiting to be processed.
    bool has_pending_work() const {
        std::lock_guard<std::mutex> lock(this->input_mutex_);
        return !this->cancel_flag_.load(std::memory_order_relaxed) &&
               (!this->pending_submaps_.empty() || this->has_pending_poses_ || !this->pending_query_ids_.empty());
    }

    /// @brief Request immediate cancellation of any in-flight loop-closure search.
    void request_cancel() { this->cancel_flag_.store(true, std::memory_order_release); }

    /// @brief Process pending submap snapshots, pose updates, and at most one loop-closure query.
    /// @return true if any work was processed.
    bool process_next() {
        if (this->cancel_flag_.load(std::memory_order_acquire)) {
            return false;
        }
        std::lock_guard<std::mutex> process_lock(this->process_mutex_);

        std::deque<LoopSubmapSnapshot> local_submaps;
        bool apply_poses = false;
        std::vector<std::pair<size_t, Eigen::Isometry3f>> local_poses;
        bool has_query = false;
        size_t query_id = 0U;

        {
            std::lock_guard<std::mutex> lock(this->input_mutex_);
            if (this->cancel_flag_.load(std::memory_order_relaxed)) {
                return false;
            }

            local_submaps.swap(this->pending_submaps_);
            if (this->has_pending_poses_) {
                local_poses.swap(this->latest_poses_);
                this->has_pending_poses_ = false;
                apply_poses = true;
            }
            if (!this->pending_query_ids_.empty()) {
                query_id = this->pending_query_ids_.front();
                this->pending_query_ids_.pop_front();
                has_query = true;
            }
            if (local_submaps.empty() && !apply_poses && !has_query) {
                return false;
            }
        }

        while (!local_submaps.empty()) {
            this->detector_.add_submap(std::move(local_submaps.front()));
            local_submaps.pop_front();
        }
        if (apply_poses) {
            this->detector_.update_poses(local_poses);
        }
        if (has_query) {
            auto detections = this->detector_.detect(query_id, &this->cancel_flag_);
            const auto& attempts = this->detector_.last_attempts();
            if (!detections.empty() || !attempts.empty()) {
                std::lock_guard<std::mutex> out_lock(this->output_mutex_);
                if (!detections.empty()) {
                    this->results_.insert(this->results_.end(), std::make_move_iterator(detections.begin()),
                                          std::make_move_iterator(detections.end()));
                    this->has_pending_results_.store(true, std::memory_order_release);
                }
                if (!attempts.empty()) {
                    for (const auto& attempt : attempts) {
                        this->attempts_.push_back(attempt);
                        while (this->attempts_.size() > kMaxBufferedAttempts) {
                            this->attempts_.pop_front();
                        }
                    }
                    this->has_pending_attempts_.store(true, std::memory_order_release);
                }
            }
        }
        {
            std::lock_guard<std::mutex> stats_lock(this->stats_mutex_);
            this->detector_stats_ = this->detector_.stats();
        }
        return true;
    }

    /// @brief Lock-free check indicating whether verified loop edges are ready to apply.
    bool has_pending_results() const { return this->has_pending_results_.load(std::memory_order_acquire); }

    /// @brief Drain all verified loop-closure detections produced so far.
    std::vector<LoopClosureDetection> drain_results() {
        std::lock_guard<std::mutex> lock(this->output_mutex_);
        std::vector<LoopClosureDetection> out;
        out.swap(this->results_);
        this->has_pending_results_.store(false, std::memory_order_release);
        return out;
    }

    /// @brief Lock-free check indicating whether candidate evaluation logs are ready to drain.
    bool has_pending_attempts() const { return this->has_pending_attempts_.load(std::memory_order_acquire); }

    /// @brief Drain diagnostic records for evaluated loop-closure candidates.
    std::vector<LoopClosureAttempt> drain_attempts() {
        std::lock_guard<std::mutex> lock(this->output_mutex_);
        std::vector<LoopClosureAttempt> out;
        out.reserve(this->attempts_.size());
        for (auto& attempt : this->attempts_) {
            out.push_back(std::move(attempt));
        }
        this->attempts_.clear();
        this->has_pending_attempts_.store(false, std::memory_order_release);
        return out;
    }

    /// @brief Finish worker processing, either cancelling remaining work or draining the queue first.
    void finish(const bool cancel = false) {
        if (cancel) {
            {
                std::lock_guard<std::mutex> lock(this->input_mutex_);
                this->cancel_flag_.store(true, std::memory_order_release);
                this->pending_query_ids_.clear();
                this->pending_submaps_.clear();
                this->has_pending_poses_ = false;
                this->latest_poses_.clear();
            }
            // Wait for any in-flight process_next() call on another thread to complete.
            std::lock_guard<std::mutex> process_lock(this->process_mutex_);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(this->input_mutex_);
            this->stop_after_drain_ = true;
        }
        while (this->process_next()) {
        }
    }

    /// @brief Read a thread-safe snapshot of loop-detection statistics.
    LoopClosureStats stats() const {
        LoopClosureStats snapshot;
        {
            std::lock_guard<std::mutex> stats_lock(this->stats_mutex_);
            snapshot = this->detector_stats_;
        }
        {
            std::lock_guard<std::mutex> input_lock(this->input_mutex_);
            snapshot.submaps_enqueued = this->submaps_enqueued_;
            snapshot.queries_dropped = this->queries_dropped_;
        }
        return snapshot;
    }

private:
    sycl_utils::DeviceQueue queue_;
    LoopClosureDetector detector_;
    size_t max_pending_queries_ = 4U;

    mutable std::mutex process_mutex_;
    mutable std::mutex input_mutex_;
    std::deque<LoopSubmapSnapshot> pending_submaps_;
    std::deque<size_t> pending_query_ids_;
    std::vector<std::pair<size_t, Eigen::Isometry3f>> latest_poses_;
    bool has_pending_poses_ = false;
    bool stop_after_drain_ = false;
    uint64_t submaps_enqueued_ = 0U;
    uint64_t queries_dropped_ = 0U;

    std::atomic<bool> cancel_flag_{false};

    mutable std::mutex output_mutex_;
    static constexpr size_t kMaxBufferedAttempts = 256U;
    std::vector<LoopClosureDetection> results_;
    std::deque<LoopClosureAttempt> attempts_;
    std::atomic<bool> has_pending_results_{false};
    std::atomic<bool> has_pending_attempts_{false};

    mutable std::mutex stats_mutex_;
    LoopClosureStats detector_stats_;
};

}  // namespace pipeline
}  // namespace sycl_points
