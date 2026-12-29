#pragma once

#include <Eigen/Dense>
#include <cmath>
#include <cstdint>
#include <deque>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numbers>
#include <sstream>
#include <string>

#include "sycl_points/algorithms/imu/imu_preintegration.hpp"

namespace sycl_points {
namespace imu {

/// @brief Parameters for stationary-IMU initial roll/pitch alignment.
struct InitialAlignmentParams {
    /// Enable automatic gravity-aligned roll/pitch estimation at startup.
    bool enable = true;

    /// Required time span [s] of IMU samples in the buffer before alignment is attempted.
    /// Must be ≤ buffer_duration_sec or alignment can never trigger.
    float required_duration_sec = 1.0f;

    /// Maximum per-axis gyroscope standard deviation [rad/s] for the stationarity check.
    /// MEMS at rest is typically below 0.01 rad/s; loosen for noisier sensors.
    float max_gyro_std = 0.01f;

    /// Maximum per-axis accelerometer standard deviation [m/s²] for the stationarity check.
    /// MEMS at rest is typically below 0.1 m/s²; raise if engine vibration is unavoidable.
    float max_accel_std = 0.2f;

    /// Allowed deviation of ||a_mean|| from |gravity_world| [m/s²].
    /// Detects large unmodelled accel bias or that the robot is not actually at rest.
    float max_accel_norm_error = 0.5f;

    /// Replace the configured gyro bias with the mean gyro reading on successful alignment.
    bool estimate_gyro_bias = true;

    /// Maximum time [s] to keep waiting for a stationary window before forcing alignment.
    /// Counted from the first scan that triggered alignment.  Set ≤ 0 to wait indefinitely.
    /// Once exceeded, the stationarity checks are bypassed and alignment is computed from
    /// whatever samples are in the buffer (the gyro bias estimate may be polluted).
    float max_wait_sec = 5.0f;
};

/// @brief Result of an alignment attempt.  R_world_imu is the rotation that maps IMU body
///        vectors into the world frame so that the body-frame "up" direction aligns with
///        the negated gravity vector.  Yaw is intentionally not constrained by gravity and
///        is left as the minimum-rotation yaw (essentially zero by construction of
///        FromTwoVectors, which produces a rotation whose axis lies in the gravity-orthogonal
///        plane).
struct InitialAlignmentResult {
    bool success = false;
    Eigen::Matrix3f R_world_imu = Eigen::Matrix3f::Identity();
    Eigen::Vector3f gyro_bias = Eigen::Vector3f::Zero();
    Eigen::Vector3f accel_mean = Eigen::Vector3f::Zero();
    Eigen::Vector3f gyro_std = Eigen::Vector3f::Zero();
    Eigen::Vector3f accel_std = Eigen::Vector3f::Zero();
    float accel_norm = 0.0f;
    float roll_rad = 0.0f;
    float pitch_rad = 0.0f;
    std::string error_message;
};

/// @brief Estimate the gravity-aligned roll/pitch of the IMU body frame from a window of
///        stationary IMU samples.
///
/// Physics:  for a stationary device,  a_meas - b_a  ≈  R_wb^T · (-g_world)
///         where the LHS is the specific-force reading in the body frame and  -g_world
///         points "up" in the world frame.  Normalising both sides gives a single
///         pair of unit vectors (one in body, one in world) and the minimum rotation
///         between them defines the gravity-aligned R_world_imu (yaw unobservable).
///
/// @param imu_buffer    Recent IMU samples (chronological order).  Latest sample sets the
///                      window end; samples within required_duration_sec of the end are used.
/// @param gravity_world Gravity vector in the world frame [m/s²].  May be non-(0,0,-g) for
///                      tilted-world setups; the magnitude is also used as the expected
///                      ||a_meas|| reference.
/// @param params        Stationarity and duration thresholds.
/// @param current_bias  Bias estimate to subtract from the mean accel before normalising.
///                      Pass the user-configured initial bias; accel_bias cannot be
///                      separated from gravity by this routine.
/// @param bypass_stationarity
///                      Skip variance/norm stationarity checks (e.g. on timeout).
/// @param accel_scale   Scale factor converting raw accel measurements to [m/s²].
inline InitialAlignmentResult estimate_initial_alignment(const std::deque<IMUMeasurement>& imu_buffer,
                                                         const Eigen::Vector3f& gravity_world,
                                                         const InitialAlignmentParams& params,
                                                         const IMUBias& current_bias,
                                                         bool bypass_stationarity = false,
                                                         float accel_scale = 1.0f) {
    InitialAlignmentResult res;

    const float gravity_norm = gravity_world.norm();
    if (!std::isfinite(gravity_norm) || gravity_norm < 1e-3f) {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(4) << "gravity vector is (near) zero (|g|=" << gravity_norm << ")";
        res.error_message = oss.str();
        return res;
    }

    if (!std::isfinite(accel_scale) || accel_scale <= 0.0f) {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(4)
            << "accel_scale must be finite and positive (accel_scale=" << accel_scale << ")";
        res.error_message = oss.str();
        return res;
    }

    if (imu_buffer.size() < 2) {
        std::ostringstream oss;
        oss << "IMU buffer has fewer than 2 samples (samples=" << imu_buffer.size() << ")";
        res.error_message = oss.str();
        return res;
    }

    // The buffer itself must span the required duration; the per-window filter below
    // will inevitably have a span ≤ required due to discrete sampling, so we cannot
    // check window_span ≥ required directly.
    const double t_end = imu_buffer.back().timestamp;
    const double buffer_span = t_end - imu_buffer.front().timestamp;
    if (buffer_span + 1e-6 < static_cast<double>(params.required_duration_sec)) {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(4)
            << "IMU buffer spans less than required_duration_sec (span=" << buffer_span
            << "s < required=" << params.required_duration_sec << "s, samples=" << imu_buffer.size() << ")";
        res.error_message = oss.str();
        return res;
    }

    // Collect samples in [t_end - required, t_end].  Extend by one earlier sample
    // when available so the window's effective span actually reaches `required`.
    const double t_required_start = t_end - static_cast<double>(params.required_duration_sec);
    std::vector<const IMUMeasurement*> window;
    window.reserve(imu_buffer.size());
    const IMUMeasurement* pre_sample = nullptr;
    for (const auto& m : imu_buffer) {
        if (m.timestamp >= t_required_start) {
            window.push_back(&m);
        } else {
            pre_sample = &m;
        }
    }
    if (window.empty()) {
        res.error_message = "no IMU samples in required window";
        return res;
    }
    if (pre_sample != nullptr && window.front()->timestamp > t_required_start + 1e-6) {
        window.insert(window.begin(), pre_sample);
    }

    // Mean.
    const double accel_scale_d = static_cast<double>(accel_scale);
    Eigen::Vector3d gyro_sum = Eigen::Vector3d::Zero();
    Eigen::Vector3d accel_sum = Eigen::Vector3d::Zero();
    for (const auto* m : window) {
        gyro_sum += m->gyro.cast<double>();
        accel_sum += m->accel.cast<double>() * accel_scale_d;
    }
    const double n = static_cast<double>(window.size());
    const Eigen::Vector3d gyro_mean = gyro_sum / n;
    const Eigen::Vector3d accel_mean = accel_sum / n;

    // Variance.
    Eigen::Vector3d gyro_var = Eigen::Vector3d::Zero();
    Eigen::Vector3d accel_var = Eigen::Vector3d::Zero();
    for (const auto* m : window) {
        const Eigen::Vector3d dg = m->gyro.cast<double>() - gyro_mean;
        const Eigen::Vector3d da = m->accel.cast<double>() * accel_scale_d - accel_mean;
        gyro_var += dg.cwiseProduct(dg);
        accel_var += da.cwiseProduct(da);
    }
    gyro_var /= n;
    accel_var /= n;
    const Eigen::Vector3f gyro_std = gyro_var.cwiseSqrt().cast<float>();
    const Eigen::Vector3f accel_std = accel_var.cwiseSqrt().cast<float>();

    if (!gyro_mean.allFinite() || !accel_mean.allFinite() || !gyro_std.allFinite() || !accel_std.allFinite()) {
        res.error_message = "non-finite IMU measurement encountered in alignment window";
        return res;
    }

    res.gyro_std = gyro_std;
    res.accel_std = accel_std;
    res.accel_mean = accel_mean.cast<float>();
    res.accel_norm = static_cast<float>(accel_mean.norm());

    // Stationarity checks.  Bypassed on timeout so alignment can still proceed.
    if (!bypass_stationarity) {
        if ((gyro_std.array() > params.max_gyro_std).any()) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(4)
                << "gyro_std exceeds threshold (max=" << gyro_std.maxCoeff() << ", std=[" << gyro_std.x() << ", "
                << gyro_std.y() << ", " << gyro_std.z() << "] > max_gyro_std=" << params.max_gyro_std
                << " rad/s; robot not stationary?)";
            res.error_message = oss.str();
            return res;
        }
        if ((accel_std.array() > params.max_accel_std).any()) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(4)
                << "accel_std exceeds threshold (max=" << accel_std.maxCoeff() << ", std=[" << accel_std.x() << ", "
                << accel_std.y() << ", " << accel_std.z() << "] > max_accel_std=" << params.max_accel_std
                << " m/s^2; robot not stationary?)";
            res.error_message = oss.str();
            return res;
        }
        const float accel_norm_error = std::abs(res.accel_norm - gravity_norm);
        if (accel_norm_error > params.max_accel_norm_error) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(4)
                << "|a_mean| - |gravity| exceeds threshold (diff=" << accel_norm_error
                << " > max_accel_norm_error=" << params.max_accel_norm_error
                << " m/s^2, |a_mean|=" << res.accel_norm << ", |g|=" << gravity_norm
                << " m/s^2; unmodelled accel bias?)";
            res.error_message = oss.str();
            return res;
        }
    }

    // Bias-corrected specific force points opposite to world gravity.
    const Eigen::Vector3f a_unbiased = res.accel_mean - current_bias.accel_bias;
    const float a_norm = a_unbiased.norm();
    if (!a_unbiased.allFinite() || !std::isfinite(a_norm) || a_norm < 1e-3f) {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(4)
            << "bias-corrected accel magnitude is (near) zero (|a - b_a|=" << a_norm << " m/s^2)";
        res.error_message = oss.str();
        return res;
    }

    // body_up (in IMU body frame) := bias-corrected specific force, normalised.
    // world_up (in world frame)    := -gravity_world, normalised.
    // R_world_imu * body_up  =  world_up   ⇒  use minimum rotation (FromTwoVectors).
    const Eigen::Vector3f body_up = a_unbiased / a_norm;
    const Eigen::Vector3f world_up = (-gravity_world).normalized();
    const Eigen::Quaternionf q = Eigen::Quaternionf::FromTwoVectors(body_up, world_up);
    res.R_world_imu = q.normalized().toRotationMatrix();

    // Diagnostics: roll/pitch (ZYX) of R_world_imu. Yaw is ≈ 0 by construction.
    res.roll_rad = std::atan2(res.R_world_imu(2, 1), res.R_world_imu(2, 2));
    res.pitch_rad = std::asin(-std::clamp(res.R_world_imu(2, 0), -1.0f, 1.0f));

    res.gyro_bias = params.estimate_gyro_bias ? gyro_mean.cast<float>() : current_bias.gyro_bias;
    res.success = true;
    return res;
}

namespace detail {

/// @brief Extract the yaw component (ZYX convention) of a rotation matrix using atan2 on
///        the first column.  Avoids gimbal-lock corner cases at pitch = ±π/2 by returning
///        0 when the horizontal projection of the first column collapses.
inline float yaw_from_rotation(const Eigen::Matrix3f& R) {
    const float cy = R(0, 0);
    const float sy = R(1, 0);
    // Rotation-matrix elements are bounded in [-1, 1], so a direct squared-sum
    // comparison is safe and avoids std::hypot's under/overflow guarding overhead.
    if ((cy * cy + sy * sy) < 1e-12f) return 0.0f;
    return std::atan2(sy, cy);
}

}  // namespace detail

/// @brief Stationary-IMU initial roll/pitch alignment.
///
/// Wraps estimate_initial_alignment and owns:
///   - the wait/timeout clock (started at the first try),
///   - the gravity-aligned LiDAR rotation (yaw ≈ 0).
///
/// The caller polls try_align() once per scan while is_done() is false.  On success
/// the result is applied by the caller to its own state (pose, gyro bias, IMU
/// preintegration reset) because state layouts differ between LO and LIO.
///
/// The returned R_gravity_lidar is the LiDAR's gravity-aligned rotation with yaw ≈ 0
/// (gravity constrains roll/pitch only).  The caller layers the user-specified yaw on
/// the left (Rz(yaw_user) * R_gravity_lidar) to obtain the initial T_odom_to_lidar in
/// the gravity-aligned odom/world frame.
class InitialAlignmentEstimator {
public:
    using Ptr = std::shared_ptr<InitialAlignmentEstimator>;

    enum class Status : std::int8_t {
        success = 0,
        waiting,  ///< not enough data / not stationary yet — keep polling
    };

    struct Output {
        Status status = Status::waiting;
        std::string error_message;  ///< populated on Status::waiting (diagnostic)

        // Valid only when status == success.
        /// Gravity-aligned LiDAR rotation with yaw ≈ 0 by construction (FromTwoVectors
        /// returns the minimum rotation that maps body_up → world_up, whose axis lies in
        /// the gravity-orthogonal plane).  The caller layers the user-specified yaw on
        /// the left to obtain the initial T_odom_to_lidar rotation.
        Eigen::Matrix3f R_gravity_lidar = Eigen::Matrix3f::Identity();
        Eigen::Vector3f gyro_bias = Eigen::Vector3f::Zero();
        float roll_rad = 0.0f;
        float pitch_rad = 0.0f;
        float accel_norm = 0.0f;
    };

    InitialAlignmentEstimator(const InitialAlignmentParams& params, const Eigen::Vector3f& gravity_world,
                              const Eigen::Isometry3f& T_imu_to_lidar, float accel_scale = 1.0f)
        : params_(params),
          gravity_world_(gravity_world),
          T_imu_to_lidar_(T_imu_to_lidar),
          accel_scale_(accel_scale) {}

    bool enabled() const { return this->params_.enable; }
    bool is_done() const { return this->done_; }

    /// @brief Attempt one alignment iteration.
    ///
    /// @param scan_timestamp      Timestamp of the current scan; used for the timeout clock.
    /// @param imu_buffer          Snapshot of buffered IMU samples (chronological).
    /// @param current_bias        Current IMU bias estimate (subtracted from mean accel).
    Output try_align(double scan_timestamp, const std::deque<IMUMeasurement>& imu_buffer,
                     const IMUBias& current_bias) {
        Output out;
        if (this->done_) {
            out.status = Status::success;
            return out;
        }

        if (this->alignment_start_timestamp_ < 0.0) {
            this->alignment_start_timestamp_ = scan_timestamp;
        }
        const double elapsed = scan_timestamp - this->alignment_start_timestamp_;
        const bool timeout_reached =
            this->params_.max_wait_sec > 0.0f && elapsed >= static_cast<double>(this->params_.max_wait_sec);

        auto result = estimate_initial_alignment(imu_buffer, this->gravity_world_, this->params_, current_bias,
                                                 /*bypass_stationarity=*/false, this->accel_scale_);

        if (!result.success && timeout_reached) {
            result = estimate_initial_alignment(imu_buffer, this->gravity_world_, this->params_, current_bias,
                                                /*bypass_stationarity=*/true, this->accel_scale_);
            if (result.success) {
                std::cerr << "[InitialAlignment] initial alignment FORCED after " << elapsed
                          << "s (robot was not detected stationary). gyro_bias may be biased; "
                          << "drift performance can degrade until convergence." << std::endl;
            }
        }

        if (!result.success) {
            out.status = Status::waiting;
            out.error_message = result.error_message;
            const double span =
                imu_buffer.size() >= 2 ? (imu_buffer.back().timestamp - imu_buffer.front().timestamp) : 0.0;
            std::cerr << "[InitialAlignment] waiting initial alignment: " << result.error_message
                      << " (samples=" << imu_buffer.size() << ", buffer_span=" << span
                      << "s, required=" << this->params_.required_duration_sec << "s, elapsed=" << elapsed << "s/"
                      << this->params_.max_wait_sec << "s, accel_mean_norm=" << result.accel_norm << ", gyro_std=["
                      << result.gyro_std.transpose() << "], accel_std=[" << result.accel_std.transpose() << "])"
                      << std::endl;
            return out;
        }

        // R_gravity_lidar = R_world_imu_aligned * R_imu_to_lidar^T.
        // The result's yaw is ≈ 0 because FromTwoVectors returns the minimum rotation
        // (whose axis lies in the gravity-orthogonal plane); user yaw is layered on the
        // left by the caller, not here.
        const Eigen::Matrix3f R_imu_to_lidar = this->T_imu_to_lidar_.linear();
        const Eigen::Matrix3f R_gravity_lidar = result.R_world_imu * R_imu_to_lidar.transpose();

        out.status = Status::success;
        out.R_gravity_lidar = R_gravity_lidar;
        out.gyro_bias = result.gyro_bias;
        out.roll_rad = result.roll_rad;
        out.pitch_rad = result.pitch_rad;
        out.accel_norm = result.accel_norm;

        this->done_ = true;

        std::cout << "[InitialAlignment] initial alignment done: "
                  << "roll=" << result.roll_rad * 180.0f / std::numbers::pi_v<float> << " deg, "
                  << "pitch=" << result.pitch_rad * 180.0f / std::numbers::pi_v<float> << " deg, "
                  << "|a|=" << result.accel_norm << " m/s^2, "
                  << "gyro_bias=[" << result.gyro_bias.transpose() << "]" << std::endl;
        return out;
    }

private:
    InitialAlignmentParams params_;
    Eigen::Vector3f gravity_world_;
    Eigen::Isometry3f T_imu_to_lidar_;
    float accel_scale_ = 1.0f;
    bool done_ = false;
    double alignment_start_timestamp_ = -1.0;
};

}  // namespace imu
}  // namespace sycl_points
