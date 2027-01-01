#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <deque>
#include <memory>

#include "sycl_points/algorithms/imu/imu_initial_alignment.hpp"
#include "sycl_points/algorithms/knn/kdtree.hpp"
#include "sycl_points/algorithms/registration/registration.hpp"
#include "sycl_points/pipeline/pointcloud_processing.hpp"
#include "sycl_points/points/point_cloud.hpp"

namespace sycl_points {
namespace pipeline {
namespace detail {

/// @brief Lightweight direct-anchor GICP motion checker used during startup initial alignment.
///
/// Classifies stationarity by registering the current scan directly against the oldest
/// snapshot in the alignment window (avoiding cumulative path-length drift). Frame-to-frame
/// GICP for initial velocity estimation is evaluated lazily only when motion is detected
/// or when the caller explicitly requests velocity (e.g. soft-start timeout).
///
/// All thresholds and solver parameters are supplied via
/// `imu::InitialAlignmentParams::LiDARMotionCheck`.
class InitialAlignmentMotionChecker {
public:
    InitialAlignmentMotionChecker(const sycl_utils::DeviceQueue& queue,
                                  const pointcloud_processing::PCProcessor::Ptr& pc_processor,
                                  const imu::InitialAlignmentParams::LiDARMotionCheck& params,
                                  float window_duration_sec)
        : queue_(queue),
          pc_processor_(pc_processor),
          params_(params),
          window_duration_sec_(std::max(params.min_window_duration_sec, window_duration_sec)) {
        algorithms::registration::RegistrationParams reg_params;
        reg_params.reg_type = algorithms::registration::RegType::GICP;
        reg_params.optimization_method = algorithms::registration::OptimizationMethod::LEVENBERG_MARQUARDT;
        reg_params.max_iterations = this->params_.max_iterations;
        reg_params.max_correspondence_distance = this->params_.max_correspondence_distance;
        reg_params.robust.type = algorithms::robust::RobustLossType::CAUCHY;
        reg_params.robust.default_scale = this->params_.robust_loss_scale;
        reg_params.rotation_constraint.enable = false;
        reg_params.criteria.translation = this->params_.criteria_translation;
        reg_params.criteria.rotation = this->params_.criteria_rotation;
        this->registration_ = std::make_shared<algorithms::registration::Registration>(queue, reg_params);
        this->scratch_prefiltered_ = std::make_shared<PointCloudShared>(queue);
    }

    /// @brief Ingest a raw startup scan and optionally evaluate anchor motion and velocity.
    ///
    /// When @p evaluate_motion is false (e.g. IMU buffer has not yet reached
    /// `required_duration_sec`), only the snapshot is buffered and no GICP is executed.
    /// Frame-to-frame GICP for initial velocity runs only when anchor registration
    /// classifies the scene as `moving` or @p estimate_velocity is true.
    ///
    /// @note Never throws and never mutates @p raw_scan.
    imu::LiDARMotionHint update(const PointCloudShared& raw_scan, double timestamp, bool evaluate_motion,
                                bool estimate_velocity) {
        imu::LiDARMotionHint hint;
        try {
            if (!this->pc_processor_ || !this->registration_ || !std::isfinite(timestamp) || raw_scan.size() == 0) {
                return hint;
            }
            if (!this->snapshots_.empty() && timestamp <= this->snapshots_.back().timestamp) {
                return hint;
            }

            if (!this->scratch_prefiltered_) {
                this->scratch_prefiltered_ = std::make_shared<PointCloudShared>(this->queue_);
            }
            this->pc_processor_->prefilter(raw_scan, *this->scratch_prefiltered_);
            if (this->scratch_prefiltered_->size() < this->params_.min_points) {
                return hint;
            }

            // Compute covariances on the full prefiltered cloud before subsampling so
            // local surface normals/covariances remain well-conditioned for GICP.
            auto ctx = this->pc_processor_->prepare_context(*this->scratch_prefiltered_);
            this->pc_processor_->compute_covariances(*this->scratch_prefiltered_, ctx);

            auto curr_cloud = std::make_shared<PointCloudShared>(this->queue_);
            if (this->scratch_prefiltered_->size() > this->params_.max_sample_points) {
                this->pc_processor_->random_sampling(*this->scratch_prefiltered_, *curr_cloud,
                                                     this->params_.max_sample_points);
            } else {
                *curr_cloud = PointCloudShared(*this->scratch_prefiltered_);
            }
            if (curr_cloud->size() < this->params_.min_points || !curr_cloud->has_cov()) {
                return hint;
            }

            // Prune snapshots older than window_duration_sec_ + window_keep_margin_sec,
            // while keeping one snapshot bracketing window_duration_sec_ when available.
            const double keep_after =
                timestamp - static_cast<double>(this->window_duration_sec_) - this->params_.window_keep_margin_sec;
            while (this->snapshots_.size() > 1 && this->snapshots_[1].timestamp <= keep_after) {
                this->snapshots_.pop_front();
            }
            while (this->params_.max_snapshots > 0 && this->snapshots_.size() >= this->params_.max_snapshots) {
                this->snapshots_.pop_front();
            }

            if (evaluate_motion && !this->snapshots_.empty()) {
                Snapshot& ref = this->snapshots_.front();
                const double dt = timestamp - ref.timestamp;
                if (dt >= this->params_.min_window_dt_sec && ref.cloud &&
                    ref.cloud->size() >= this->params_.min_points && ref.cloud->has_cov()) {
                    if (!ref.kdtree) {
                        ref.kdtree = algorithms::knn::KDTree::build(this->queue_, *ref.cloud);
                    }
                    const auto anchor_res = this->registration_->align(*curr_cloud, *ref.cloud, *ref.kdtree,
                                                                       TransformMatrix::Identity());
                    if (anchor_res.T.matrix().allFinite()) {
                        hint.dt_sec = dt;
                        hint.delta_translation_m = anchor_res.T.translation().norm();
                        hint.delta_rotation_rad = std::abs(Eigen::AngleAxisf(anchor_res.T.linear()).angle());
                        hint.inlier_ratio =
                            static_cast<float>(anchor_res.inlier) / static_cast<float>(curr_cloud->size());
                        hint.status = this->classify_motion(anchor_res, hint.delta_translation_m,
                                                            hint.delta_rotation_rad, hint.inlier_ratio);

                        const bool need_velocity =
                            (hint.status == imu::LiDARMotionStatus::moving) || estimate_velocity;
                        if (need_velocity) {
                            this->estimate_velocity_from_prev(*curr_cloud, timestamp, anchor_res, hint);
                        }
                    }
                }
            }

            this->snapshots_.push_back(Snapshot{timestamp, std::move(curr_cloud), nullptr});
        } catch (...) {
            return imu::LiDARMotionHint{};
        }
        return hint;
    }

    /// @brief Release buffered startup clouds and scratch memory after alignment completes.
    void reset() {
        this->snapshots_.clear();
        this->scratch_prefiltered_.reset();
    }

private:
    struct Snapshot {
        double timestamp = 0.0;
        PointCloudShared::Ptr cloud;
        algorithms::knn::KDTree::Ptr kdtree;
    };

    bool is_well_conditioned(const algorithms::registration::RegistrationResult& reg_res) const {
        if (reg_res.inlier < this->params_.min_points) {
            return false;
        }
        const Eigen::Matrix3f H_tt =
            0.5f * (reg_res.H_raw.block<3, 3>(3, 3) + reg_res.H_raw.block<3, 3>(3, 3).transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> eig(H_tt);
        if (eig.info() != Eigen::Success) {
            return false;
        }
        const float lambda_max = eig.eigenvalues().maxCoeff();
        const float lambda_min = eig.eigenvalues().minCoeff();
        return lambda_max > 0.0f && std::isfinite(lambda_max) &&
               (lambda_min / lambda_max) >= this->params_.min_eigenvalue_ratio;
    }

    imu::LiDARMotionStatus classify_motion(const algorithms::registration::RegistrationResult& anchor_res,
                                           float trans_m, float rot_rad, float inlier_ratio) const {
        if (inlier_ratio < this->params_.moving_min_inlier_ratio ||
            trans_m > this->params_.moving_max_translation_m || rot_rad > this->params_.moving_max_rotation_rad) {
            return imu::LiDARMotionStatus::moving;
        }
        if (this->is_well_conditioned(anchor_res) && inlier_ratio >= this->params_.stationary_min_inlier_ratio &&
            trans_m <= this->params_.stationary_max_translation_m &&
            rot_rad <= this->params_.stationary_max_rotation_rad) {
            return imu::LiDARMotionStatus::stationary;
        }
        return imu::LiDARMotionStatus::inconclusive;
    }

    void estimate_velocity_from_prev(const PointCloudShared& curr_cloud, double timestamp,
                                     const algorithms::registration::RegistrationResult& anchor_res,
                                     imu::LiDARMotionHint& hint) {
        if (this->snapshots_.empty()) {
            return;
        }
        Snapshot& prev = this->snapshots_.back();
        const double dt_prev = timestamp - prev.timestamp;
        if (!prev.cloud || prev.cloud->size() < this->params_.min_points || !prev.cloud->has_cov()) {
            return;
        }
        if (dt_prev < this->params_.min_velocity_dt_sec || dt_prev > this->params_.max_velocity_dt_sec) {
            return;
        }

        // Reuse the anchor registration result when there is only one snapshot buffered.
        algorithms::registration::RegistrationResult step_res;
        if (this->snapshots_.size() == 1) {
            step_res = anchor_res;
        } else {
            const bool created_kdtree = !prev.kdtree;
            if (created_kdtree) {
                prev.kdtree = algorithms::knn::KDTree::build(this->queue_, *prev.cloud);
            }
            step_res =
                this->registration_->align(curr_cloud, *prev.cloud, *prev.kdtree, TransformMatrix::Identity());
            if (created_kdtree && &prev != &this->snapshots_.front()) {
                prev.kdtree.reset();
            }
        }

        if (!step_res.T.matrix().allFinite()) {
            return;
        }
        const float step_inlier_ratio =
            static_cast<float>(step_res.inlier) / static_cast<float>(curr_cloud.size());
        if (step_inlier_ratio < this->params_.min_velocity_inlier_ratio) {
            return;
        }
        const Eigen::Vector3f v_curr =
            (step_res.T.linear().transpose() * step_res.T.translation()) / static_cast<float>(dt_prev);
        if (v_curr.allFinite() && v_curr.norm() <= this->params_.max_reasonable_speed_mps) {
            hint.has_velocity = true;
            hint.velocity_lidar = v_curr;
        }
    }

    sycl_utils::DeviceQueue queue_;
    pointcloud_processing::PCProcessor::Ptr pc_processor_;
    imu::InitialAlignmentParams::LiDARMotionCheck params_;
    float window_duration_sec_ = 1.0f;
    algorithms::registration::Registration::Ptr registration_;
    PointCloudShared::Ptr scratch_prefiltered_;
    std::deque<Snapshot> snapshots_;
};

}  // namespace detail
}  // namespace pipeline
}  // namespace sycl_points
