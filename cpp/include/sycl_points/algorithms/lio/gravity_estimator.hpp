#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <deque>
#include <numeric>
#include <vector>

#include "sycl_points/algorithms/imu/imu_preintegration.hpp"
#include "sycl_points/algorithms/lio/lio_factor.hpp"
#include "sycl_points/algorithms/lio/lio_registration_params.hpp"

namespace sycl_points {
namespace algorithms {
namespace lio {

/// @brief Sliding-window dynamic gravity estimator using triangular-window
///        integration and three-point central position differencing.
///
/// Linear and centripetal accelerations are cancelled by comparing the
/// triangular-weighted IMU specific force against the second-order finite
/// difference of the IMU world-frame position over a multi-second window.
/// Internal accumulation uses double precision to keep finite differences
/// numerically accurate even when odometry positions are stored in float.
class DynamicGravityEstimator {
public:
    DynamicGravityEstimator(const GravityPriorParams& params, const Eigen::Isometry3f& T_imu_to_lidar,
                            const Eigen::Vector3f& gravity_world, float accel_scale)
        : params_(params),
          R_lidar_imu_(T_imu_to_lidar.rotation().cast<double>()),
          t_lidar_imu_(T_imu_to_lidar.translation().cast<double>()),
          gravity_world_(gravity_world),
          accel_scale_(static_cast<double>(accel_scale)) {}

    /// @brief Reset the sliding window.
    void clear() { this->frames_.clear(); }

    /// @brief Update the raw accelerometer scale factor (e.g. after auto-detection).
    void set_accel_scale(float accel_scale) {
        if (std::isfinite(accel_scale) && accel_scale > 0.0f) {
            this->accel_scale_ = static_cast<double>(accel_scale);
        }
    }

    /// @brief Number of frame nodes currently stored in the window.
    size_t size() const { return this->frames_.size(); }

    /// @brief Whether the window spans the configured duration with enough nodes.
    bool ready() const {
        return std::isfinite(this->accel_scale_) && this->accel_scale_ > 0.0 &&
               std::isfinite(this->params_.window_duration_sec) && this->params_.window_duration_sec > 0.0f &&
               this->frames_.size() >= 3 &&
               (this->frames_.back().timestamp - this->frames_.front().timestamp) >=
                   static_cast<double>(this->params_.window_duration_sec);
    }

    /// @brief Push a newly accepted LiDAR frame and its bracketing IMU batch.
    void push_frame(double timestamp, const Eigen::Vector3f& lidar_position, const Eigen::Matrix3f& R_world_lidar,
                    const std::vector<imu::IMUMeasurement>& imu_batch) {
        if (!std::isfinite(this->accel_scale_) || this->accel_scale_ <= 0.0 ||
            !std::isfinite(this->params_.window_duration_sec) || this->params_.window_duration_sec <= 0.0f) {
            this->clear();
            return;
        }
        if (!std::isfinite(timestamp) || !lidar_position.allFinite() || !R_world_lidar.allFinite()) {
            this->clear();
            return;
        }

        const Eigen::Matrix3d R_wl = R_world_lidar.cast<double>();
        const Eigen::Vector3d p_wl = lidar_position.cast<double>();

        WindowNode node;
        node.timestamp = timestamp;
        node.imu_position_world = p_wl + R_wl * this->t_lidar_imu_;
        node.R_world_imu = R_wl * this->R_lidar_imu_;

        if (this->frames_.empty()) {
            this->frames_.push_back(node);
            return;
        }

        const WindowNode& prev = this->frames_.back();
        const double dt = timestamp - prev.timestamp;
        if (dt <= 0.0 ||
            (this->params_.max_frame_gap_sec > 0.0f && dt > static_cast<double>(this->params_.max_frame_gap_sec)) ||
            imu_batch.size() < 2) {
            this->clear();
            this->frames_.push_back(node);
            return;
        }

        const Eigen::Quaterniond q_prev = Eigen::Quaterniond(prev.R_world_imu).normalized();
        const Eigen::Quaterniond q_curr = Eigen::Quaterniond(node.R_world_imu).normalized();
        const double max_imu_gap = static_cast<double>(this->params_.max_imu_gap_sec);

        double covered = prev.timestamp;
        for (size_t i = 1; i < imu_batch.size(); ++i) {
            const auto& m0 = imu_batch[i - 1];
            const auto& m1 = imu_batch[i];
            if (!std::isfinite(m0.timestamp) || !std::isfinite(m1.timestamp) || !m0.accel.allFinite() ||
                !m1.accel.allFinite() || m1.timestamp <= m0.timestamp) {
                break;
            }
            if (m1.timestamp <= prev.timestamp) continue;
            if (m0.timestamp >= timestamp) break;
            if (max_imu_gap > 0.0 && (m1.timestamp - m0.timestamp) > max_imu_gap) {
                break;
            }

            const double lo = std::max(m0.timestamp, prev.timestamp);
            const double hi = std::min(m1.timestamp, timestamp);
            if (hi <= lo) continue;
            if (std::abs(lo - covered) > 1e-5) {
                break;
            }

            const double t_mid = std::midpoint(lo, hi);
            const double alpha = (t_mid - m0.timestamp) / (m1.timestamp - m0.timestamp);
            const Eigen::Vector3d a0 = m0.accel.cast<double>() * this->accel_scale_;
            const Eigen::Vector3d a1 = m1.accel.cast<double>() * this->accel_scale_;
            const Eigen::Vector3d a_mid = a0 + alpha * (a1 - a0);

            const double u = std::clamp((t_mid - prev.timestamp) / dt, 0.0, 1.0);
            const Eigen::Matrix3d R_mid = q_prev.slerp(u, q_curr).toRotationMatrix();

            const double weight = (hi - lo) / dt;
            node.interval_force_world.noalias() += weight * (R_mid * a_mid);
            node.interval_rot_world.noalias() += weight * R_mid;
            covered = hi;
        }

        if (std::abs(covered - timestamp) > 1e-5) {
            this->clear();
            node.interval_force_world.setZero();
            node.interval_rot_world.setZero();
            this->frames_.push_back(node);
            return;
        }

        this->frames_.push_back(node);
        const double window_dur = static_cast<double>(this->params_.window_duration_sec);
        while (this->frames_.size() > 3 && (timestamp - this->frames_[1].timestamp) >= window_dur) {
            this->frames_.pop_front();
        }
    }

    /// @brief Estimate the gravity-up vector in the current IMU body frame.
    ///
    /// @param accel_bias  Current estimated accelerometer bias [m/s^2].
    /// @param delta_R_imu Preintegrated relative IMU rotation from the latest
    ///                    accepted frame to the current frame.
    GravityMeasurement estimate(const Eigen::Vector3f& accel_bias,
                                const Eigen::Matrix3f& delta_R_imu = Eigen::Matrix3f::Identity()) const {
        GravityMeasurement meas;
        if (!this->ready() || !accel_bias.allFinite() || !delta_R_imu.allFinite()) {
            return meas;
        }

        const WindowNode& first = this->frames_.front();
        const WindowNode& last = this->frames_.back();
        const double t_target = std::midpoint(first.timestamp, last.timestamp);

        size_t mid_idx = 1;
        double best_dist = std::abs(this->frames_[1].timestamp - t_target);
        for (size_t i = 2; i + 1 < this->frames_.size(); ++i) {
            const double dist = std::abs(this->frames_[i].timestamp - t_target);
            if (dist < best_dist) {
                best_dist = dist;
                mid_idx = i;
            }
        }

        const double L = this->frames_[mid_idx].timestamp - first.timestamp;
        const double R = last.timestamp - this->frames_[mid_idx].timestamp;
        const double A = 0.5 * (L + R);
        if (L <= 1e-6 || R <= 1e-6 || A <= 1e-6) {
            return meas;
        }

        Eigen::Vector3d F_world = Eigen::Vector3d::Zero();
        Eigen::Matrix3d B_world = Eigen::Matrix3d::Zero();
        for (size_t i = 1; i < this->frames_.size(); ++i) {
            const double t0 = this->frames_[i - 1].timestamp;
            const double t1 = this->frames_[i].timestamp;
            const double dt_i = t1 - t0;
            const double tau_i = std::midpoint(t0, t1);
            const double h_i = (i <= mid_idx) ? (tau_i - first.timestamp) / L : (last.timestamp - tau_i) / R;
            const double w_i = h_i * dt_i / A;
            F_world.noalias() += w_i * this->frames_[i].interval_force_world;
            B_world.noalias() += w_i * this->frames_[i].interval_rot_world;
        }

        const Eigen::Vector3d v_left =
            (this->frames_[mid_idx].imu_position_world - first.imu_position_world) / L;
        const Eigen::Vector3d v_right =
            (last.imu_position_world - this->frames_[mid_idx].imu_position_world) / R;
        const Eigen::Vector3d a_lin_world = (v_right - v_left) / A;

        const Eigen::Vector3d g_up_world = F_world - a_lin_world - B_world * accel_bias.cast<double>();
        const Eigen::Vector3d g_up_last_imu = last.R_world_imu.transpose() * g_up_world;
        const Eigen::Vector3d g_up_curr_imu = delta_R_imu.cast<double>().transpose() * g_up_last_imu;

        if (!g_up_curr_imu.allFinite()) {
            return meas;
        }

        meas.valid = true;
        meas.gravity_up_imu = g_up_curr_imu.cast<float>();
        meas.gravity_world = this->gravity_world_;
        meas.R_lidar_imu = this->R_lidar_imu_.cast<float>();
        return meas;
    }

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

private:
    struct WindowNode {
        double timestamp = 0.0;
        Eigen::Vector3d imu_position_world = Eigen::Vector3d::Zero();
        Eigen::Matrix3d R_world_imu = Eigen::Matrix3d::Identity();
        Eigen::Vector3d interval_force_world = Eigen::Vector3d::Zero();
        Eigen::Matrix3d interval_rot_world = Eigen::Matrix3d::Zero();

        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    };

    GravityPriorParams params_;
    Eigen::Matrix3d R_lidar_imu_ = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_lidar_imu_ = Eigen::Vector3d::Zero();
    Eigen::Vector3f gravity_world_ = Eigen::Vector3f(0.0f, 0.0f, -9.80665f);
    double accel_scale_ = 1.0;
    std::deque<WindowNode> frames_;
};

}  // namespace lio
}  // namespace algorithms
}  // namespace sycl_points
