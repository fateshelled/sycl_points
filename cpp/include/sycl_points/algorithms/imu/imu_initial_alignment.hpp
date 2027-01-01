#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numbers>
#include <sstream>
#include <string>
#include <vector>

#include "sycl_points/algorithms/imu/imu_preintegration.hpp"

namespace sycl_points {
namespace imu {

/// @brief Parameters for adaptive IMU initial roll/pitch alignment.
///
/// Every threshold used by the IMU stationarity test, optional LiDAR motion check,
/// and posterior uncertainty assignment lives in a nested parameter struct with
/// sensible defaults. ROS 2 nodes expose only the top-level knobs and
/// `lidar_motion_check.enable` by default.
struct InitialAlignmentParams {
    /// @brief Scale-invariant IMU stationarity and unit-sanity thresholds.
    struct ImuStationarity {
        /// Minimum sample count required in the alignment window to run ANOVA.
        /// Fewer samples are treated as non-stationary.
        size_t min_anova_samples = 8;

        /// Minimum number of contiguous subwindows used by one-way ANOVA.
        size_t min_subwindows = 2;

        /// Maximum number of contiguous subwindows used by one-way ANOVA.
        size_t max_subwindows = 5;

        /// Maximum per-axis ANOVA F-ratio (MSB / (MSW + noise_floor^2)) for stationarity.
        float anova_f_threshold = 6.0f;

        /// Noise floor [rad/s] added to within-subwindow gyro variance to prevent division by zero.
        float gyro_noise_floor_rad_s = 1e-4f;

        /// Noise floor [m/s^2] added to within-subwindow accel variance to prevent division by zero.
        float accel_noise_floor_mps2 = 1e-3f;

        /// Maximum norm [rad/s] of (gyro_mean - current_bias.gyro_bias) allowed for stationarity
        /// and gyro bias estimation.
        float max_gyro_mean_rad_s = 0.25f;

        /// Maximum relative error | ||a - b_a|| - |g| | / |g| allowed for IMU stationarity.
        float max_accel_rel_norm_error = 0.20f;

        /// Maximum relative error | ||a - b_a|| - |g| | / |g| enforced even during soft start
        /// to catch gross unit mismatches (e.g. G vs m/s^2).
        float max_unit_sanity_rel_norm_error = 0.50f;
    };

    /// @brief Parameters for the optional startup LiDAR direct-anchor GICP motion checker.
    struct LiDARMotionCheck {
        /// Use lightweight startup LiDAR registration as a cross-modal stationarity oracle
        /// and initial-velocity estimator.
        bool enable = true;

        /// Minimum point count required for prefiltered/sampled clouds and inliers.
        size_t min_points = 10;

        /// Maximum number of points kept per startup snapshot after covariance computation.
        size_t max_sample_points = 1024;

        /// Maximum number of snapshots retained during startup alignment.
        size_t max_snapshots = 30;

        /// Minimum window duration [s] clamped onto the snapshot retention horizon.
        float min_window_duration_sec = 0.1f;

        /// Extra retention margin [s] kept beyond required_duration_sec for anchor bracketing.
        double window_keep_margin_sec = 0.3;

        /// Maximum GICP optimization iterations.
        size_t max_iterations = 15;

        /// Maximum GICP correspondence distance [m].
        float max_correspondence_distance = 2.0f;

        /// Cauchy robust loss scale used by startup GICP.
        float robust_loss_scale = 0.5f;

        /// GICP translation convergence criterion [m].
        float criteria_translation = 1e-3f;

        /// GICP rotation convergence criterion [rad].
        float criteria_rotation = 1e-3f;

        /// Minimum time span [s] between anchor snapshot and current scan to classify motion.
        double min_window_dt_sec = 0.10;

        /// Minimum translation Hessian eigenvalue ratio (lambda_min / lambda_max) for conditioning.
        float min_eigenvalue_ratio = 0.02f;

        /// Minimum inlier ratio required to confirm LiDAR stationarity.
        float stationary_min_inlier_ratio = 0.50f;

        /// Maximum anchor-to-current translation [m] to confirm LiDAR stationarity.
        float stationary_max_translation_m = 0.10f;

        /// Maximum anchor-to-current rotation [rad] to confirm LiDAR stationarity.
        float stationary_max_rotation_rad = 0.035f;

        /// Inlier ratio below which LiDAR classifies the scene as moving (tracking degraded).
        float moving_min_inlier_ratio = 0.35f;

        /// Anchor-to-current translation [m] above which LiDAR classifies motion.
        float moving_max_translation_m = 0.15f;

        /// Anchor-to-current rotation [rad] above which LiDAR classifies motion.
        float moving_max_rotation_rad = 0.05f;

        /// Minimum frame-to-frame dt [s] for initial velocity estimation.
        double min_velocity_dt_sec = 0.02;

        /// Maximum frame-to-frame dt [s] for initial velocity estimation.
        double max_velocity_dt_sec = 0.5;

        /// Minimum frame-to-frame inlier ratio required to accept initial velocity.
        float min_velocity_inlier_ratio = 0.45f;

        /// Upper bound [m/s] rejecting implausible initial velocity estimates.
        float max_reasonable_speed_mps = 30.0f;
    };

    /// @brief Posterior uncertainty floors emitted for downstream estimators (LIO / Graph LIO).
    struct Uncertainty {
        /// Lower clamp [rad] on stationary attitude sigma.
        float min_attitude_sigma_rad = 0.01f;

        /// Upper clamp [rad] on stationary attitude sigma.
        float max_attitude_sigma_rad = 0.50f;

        /// Floor [rad] applied to attitude sigma in stationary_noisy mode.
        float noisy_attitude_sigma_floor_rad = 0.05f;

        /// Multiplier applied to gyro bias standard error in stationary_noisy mode.
        float noisy_gyro_bias_sigma_scale = 3.0f;

        /// Relative gravity norm error above which accel_bias_sigma is populated.
        float accel_bias_rel_norm_trigger = 0.05f;

        /// Maximum relative gravity norm error for trusting accel-based tilt during soft start.
        /// Above this value, identity rotation is returned instead.
        float soft_max_gravity_rel_norm_error = 0.35f;

        /// Floor [rad] on attitude sigma when soft start uses gravity alignment.
        float soft_attitude_sigma_floor_rad = 0.20f;

        /// Attitude sigma [rad] when soft start falls back to identity rotation.
        float soft_identity_attitude_sigma_rad = 0.35f;

        /// Gyro bias sigma [rad/s] emitted during soft moving start.
        float soft_gyro_bias_sigma_rad_s = 0.05f;

        /// Accel bias sigma [m/s^2] emitted during soft moving start.
        float soft_accel_bias_sigma_mps2 = 0.20f;

        /// Velocity sigma [m/s] emitted during soft moving start with a LiDAR velocity seed.
        float soft_velocity_sigma_with_lidar_mps = 2.0f;

        /// Velocity sigma [m/s] emitted during soft moving start without a LiDAR velocity seed.
        float soft_velocity_sigma_without_lidar_mps = 5.0f;
    };

    /// Enable automatic gravity-aligned roll/pitch estimation at startup.
    bool enable = true;

    /// Required time span [s] of IMU samples in the buffer before alignment is attempted.
    /// Must be ≤ buffer_duration_sec or alignment can never trigger.
    float required_duration_sec = 1.0f;

    /// Replace the configured gyro bias with the stationary mean gyro reading on
    /// stationary alignment. Never overwrites gyro bias during soft moving start.
    bool estimate_gyro_bias = true;

    /// Maximum time [s] to keep waiting for a stationary window before falling back
    /// to soft_moving initialization. Counted from the first scan that triggered
    /// alignment. Set ≤ 0 to wait indefinitely.
    float max_wait_sec = 2.0f;

    ImuStationarity imu_stationarity;
    LiDARMotionCheck lidar_motion_check;
    Uncertainty uncertainty;
};

/// @brief Alignment mode selected by the cross-modal / scale-invariant estimator.
enum class AlignmentMode : std::int8_t {
    stationary_verified = 0,  ///< Stationary confirmed by IMU ANOVA (and LiDAR if available)
    stationary_noisy,         ///< LiDAR confirmed stationary despite IMU vibration/non-stationarity
    soft_moving,              ///< Moving start: gyro bias preserved, widened uncertainty, optional velocity seed
};

inline const char* to_string(AlignmentMode mode) {
    switch (mode) {
        case AlignmentMode::stationary_verified:
            return "stationary_verified";
        case AlignmentMode::stationary_noisy:
            return "stationary_noisy";
        case AlignmentMode::soft_moving:
            return "soft_moving";
    }
    return "unknown";
}

/// @brief High-level motion classification produced by an external LiDAR motion checker.
enum class LiDARMotionStatus : std::int8_t {
    unavailable = 0,  ///< No LiDAR motion check available for this frame
    inconclusive,     ///< Registration ran, but result was degenerate or in the hysteresis band
    stationary,       ///< Anchor registration confirmed the platform is stationary
    moving,           ///< Anchor registration detected platform motion (or tracking loss)
};

inline const char* to_string(LiDARMotionStatus status) {
    switch (status) {
        case LiDARMotionStatus::unavailable:
            return "unavailable";
        case LiDARMotionStatus::inconclusive:
            return "inconclusive";
        case LiDARMotionStatus::stationary:
            return "stationary";
        case LiDARMotionStatus::moving:
            return "moving";
    }
    return "unknown";
}

/// @brief Cross-modal motion hint passed into the IMU initial alignment estimator.
///
/// Motion classification is performed by the LiDAR motion checker so the IMU layer
/// stays free of LiDAR-specific registration thresholds.
struct LiDARMotionHint {
    LiDARMotionStatus status = LiDARMotionStatus::unavailable;
    float delta_translation_m = 0.0f;                          ///< Diagnostic anchor translation norm [m]
    float delta_rotation_rad = 0.0f;                           ///< Diagnostic anchor rotation magnitude [rad]
    double dt_sec = 0.0;                                       ///< Diagnostic time span between compared scans [s]
    float inlier_ratio = 0.0f;                                 ///< Diagnostic registration inlier ratio [0, 1]
    bool has_velocity = false;                                 ///< True when instantaneous velocity was estimated
    Eigen::Vector3f velocity_lidar = Eigen::Vector3f::Zero();  ///< Velocity in current scan's LiDAR frame [m/s]

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

/// @brief Result of an alignment attempt. R_world_imu maps IMU body vectors into the world
///        frame so that body-frame "up" aligns with negated gravity. Yaw is left unconstrained
///        (minimum rotation via FromTwoVectors).
struct InitialAlignmentResult {
    bool success = false;
    AlignmentMode mode = AlignmentMode::stationary_verified;
    Eigen::Matrix3f R_world_imu = Eigen::Matrix3f::Identity();
    Eigen::Vector3f gyro_bias = Eigen::Vector3f::Zero();
    bool gyro_bias_estimated = false;
    Eigen::Vector3f accel_mean = Eigen::Vector3f::Zero();
    Eigen::Vector3f gyro_std = Eigen::Vector3f::Zero();
    Eigen::Vector3f accel_std = Eigen::Vector3f::Zero();
    Eigen::Vector3f gyro_f_ratio = Eigen::Vector3f::Zero();
    Eigen::Vector3f accel_f_ratio = Eigen::Vector3f::Zero();
    float accel_norm = 0.0f;
    float roll_rad = 0.0f;
    float pitch_rad = 0.0f;
    float attitude_sigma_rad = 0.0f;
    float gyro_bias_sigma = 0.0f;
    float accel_bias_sigma = 0.0f;
    float velocity_sigma = 0.0f;
    bool has_initial_velocity = false;
    Eigen::Vector3f initial_velocity_lidar = Eigen::Vector3f::Zero();
    std::string error_message;

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

namespace detail {

/// @brief Extract the yaw component (ZYX convention) of a rotation matrix using atan2 on
///        the first column. Avoids gimbal-lock corner cases at pitch = ±π/2 by returning
///        0 when the horizontal projection of the first column collapses.
inline float yaw_from_rotation(const Eigen::Matrix3f& R) {
    const float cy = R(0, 0);
    const float sy = R(1, 0);
    if ((cy * cy + sy * sy) < 1e-12f) return 0.0f;
    return std::atan2(sy, cy);
}

/// @brief Check whether @p imu_buffer spans at least @p required_duration_sec.
inline bool has_required_imu_span(const std::deque<IMUMeasurement>& imu_buffer, float required_duration_sec) {
    if (imu_buffer.size() < 2) {
        return false;
    }
    const double span = imu_buffer.back().timestamp - imu_buffer.front().timestamp;
    return span + 1e-6 >= static_cast<double>(required_duration_sec);
}

/// @brief Collect samples in [t_end - required, t_end], extending by one earlier sample
///        when available so the window's effective span reaches `required_duration_sec`.
inline std::vector<const IMUMeasurement*> extract_alignment_window(const std::deque<IMUMeasurement>& imu_buffer,
                                                                   float required_duration_sec) {
    const double t_end = imu_buffer.back().timestamp;
    const double t_required_start = t_end - static_cast<double>(required_duration_sec);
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
    if (!window.empty() && pre_sample != nullptr && window.front()->timestamp > t_required_start + 1e-6) {
        window.insert(window.begin(), pre_sample);
    }
    return window;
}

struct AnovaFRatioResult {
    bool valid = false;
    Eigen::Vector3f gyro_f_ratio = Eigen::Vector3f::Zero();
    Eigen::Vector3f accel_f_ratio = Eigen::Vector3f::Zero();
};

/// @brief Compute per-axis one-way ANOVA F-ratios (between-subwindow / within-subwindow variance)
///        for gyroscope and accelerometer samples.
inline AnovaFRatioResult compute_anova_f_ratio(const std::vector<const IMUMeasurement*>& window,
                                               double accel_scale_d,
                                               const Eigen::Vector3d& gyro_mean,
                                               const Eigen::Vector3d& accel_mean,
                                               const InitialAlignmentParams::ImuStationarity& st) {
    AnovaFRatioResult out;
    const size_t n = window.size();
    const size_t min_samples = std::max<size_t>(4, st.min_anova_samples);
    if (n < min_samples) {
        return out;
    }

    const size_t min_k = std::max<size_t>(2, st.min_subwindows);
    const size_t max_k = std::min<size_t>(n - 1, std::max(min_k, st.max_subwindows));
    if (min_k > max_k) {
        return out;
    }
    const size_t k = std::clamp<size_t>(n / 4, min_k, max_k);
    const size_t base_size = n / k;
    const size_t remainder = n % k;

    std::vector<Eigen::Vector3d> sub_gyro_mean(k, Eigen::Vector3d::Zero());
    std::vector<Eigen::Vector3d> sub_accel_mean(k, Eigen::Vector3d::Zero());
    std::vector<size_t> sub_sizes(k, 0);

    size_t offset = 0;
    for (size_t g = 0; g < k; ++g) {
        const size_t sz = base_size + (g < remainder ? 1 : 0);
        sub_sizes[g] = sz;
        Eigen::Vector3d g_sum = Eigen::Vector3d::Zero();
        Eigen::Vector3d a_sum = Eigen::Vector3d::Zero();
        for (size_t i = 0; i < sz; ++i) {
            const auto* m = window[offset + i];
            g_sum += m->gyro.cast<double>();
            a_sum += m->accel.cast<double>() * accel_scale_d;
        }
        const double sz_d = static_cast<double>(sz);
        sub_gyro_mean[g] = g_sum / sz_d;
        sub_accel_mean[g] = a_sum / sz_d;
        offset += sz;
    }

    Eigen::Vector3d gyro_ssb = Eigen::Vector3d::Zero();
    Eigen::Vector3d accel_ssb = Eigen::Vector3d::Zero();
    Eigen::Vector3d gyro_ssw = Eigen::Vector3d::Zero();
    Eigen::Vector3d accel_ssw = Eigen::Vector3d::Zero();

    offset = 0;
    for (size_t g = 0; g < k; ++g) {
        const size_t sz = sub_sizes[g];
        const double sz_d = static_cast<double>(sz);
        const Eigen::Vector3d dg_b = sub_gyro_mean[g] - gyro_mean;
        const Eigen::Vector3d da_b = sub_accel_mean[g] - accel_mean;
        gyro_ssb += sz_d * dg_b.cwiseProduct(dg_b);
        accel_ssb += sz_d * da_b.cwiseProduct(da_b);

        for (size_t i = 0; i < sz; ++i) {
            const auto* m = window[offset + i];
            const Eigen::Vector3d dg_w = m->gyro.cast<double>() - sub_gyro_mean[g];
            const Eigen::Vector3d da_w = m->accel.cast<double>() * accel_scale_d - sub_accel_mean[g];
            gyro_ssw += dg_w.cwiseProduct(dg_w);
            accel_ssw += da_w.cwiseProduct(da_w);
        }
        offset += sz;
    }

    const double df_between = static_cast<double>(k - 1);
    const double df_within = static_cast<double>(n - k);
    const Eigen::Vector3d gyro_msb = gyro_ssb / df_between;
    const Eigen::Vector3d accel_msb = accel_ssb / df_between;
    const Eigen::Vector3d gyro_msw = gyro_ssw / df_within;
    const Eigen::Vector3d accel_msw = accel_ssw / df_within;

    const double gyro_floor_sq =
        static_cast<double>(st.gyro_noise_floor_rad_s) * static_cast<double>(st.gyro_noise_floor_rad_s);
    const double accel_floor_sq =
        static_cast<double>(st.accel_noise_floor_mps2) * static_cast<double>(st.accel_noise_floor_mps2);
    for (int d = 0; d < 3; ++d) {
        out.gyro_f_ratio(d) = static_cast<float>(gyro_msb(d) / (gyro_msw(d) + gyro_floor_sq));
        out.accel_f_ratio(d) = static_cast<float>(accel_msb(d) / (accel_msw(d) + accel_floor_sq));
    }
    out.valid = out.gyro_f_ratio.allFinite() && out.accel_f_ratio.allFinite();
    return out;
}

struct WindowStatistics {
    bool finite = false;
    Eigen::Vector3d gyro_mean = Eigen::Vector3d::Zero();
    Eigen::Vector3d accel_mean = Eigen::Vector3d::Zero();
    Eigen::Vector3f gyro_std = Eigen::Vector3f::Zero();
    Eigen::Vector3f accel_std = Eigen::Vector3f::Zero();
    Eigen::Vector3f gyro_se = Eigen::Vector3f::Zero();
    Eigen::Vector3f accel_se = Eigen::Vector3f::Zero();
    AnovaFRatioResult anova;
};

inline WindowStatistics compute_window_statistics(const std::vector<const IMUMeasurement*>& window,
                                                  double accel_scale_d,
                                                  const InitialAlignmentParams::ImuStationarity& st) {
    WindowStatistics stats;
    Eigen::Vector3d gyro_sum = Eigen::Vector3d::Zero();
    Eigen::Vector3d accel_sum = Eigen::Vector3d::Zero();
    for (const auto* m : window) {
        gyro_sum += m->gyro.cast<double>();
        accel_sum += m->accel.cast<double>() * accel_scale_d;
    }
    const double n = static_cast<double>(window.size());
    stats.gyro_mean = gyro_sum / n;
    stats.accel_mean = accel_sum / n;

    Eigen::Vector3d gyro_var = Eigen::Vector3d::Zero();
    Eigen::Vector3d accel_var = Eigen::Vector3d::Zero();
    for (const auto* m : window) {
        const Eigen::Vector3d dg = m->gyro.cast<double>() - stats.gyro_mean;
        const Eigen::Vector3d da = m->accel.cast<double>() * accel_scale_d - stats.accel_mean;
        gyro_var += dg.cwiseProduct(dg);
        accel_var += da.cwiseProduct(da);
    }
    gyro_var /= n;
    accel_var /= n;
    stats.gyro_std = gyro_var.cwiseSqrt().cast<float>();
    stats.accel_std = accel_var.cwiseSqrt().cast<float>();

    if (!stats.gyro_mean.allFinite() || !stats.accel_mean.allFinite() || !stats.gyro_std.allFinite() ||
        !stats.accel_std.allFinite()) {
        return stats;
    }

    const float sqrt_n = std::sqrt(static_cast<float>(window.size()));
    stats.gyro_se = stats.gyro_std / sqrt_n;
    stats.accel_se = stats.accel_std / sqrt_n;
    stats.anova = compute_anova_f_ratio(window, accel_scale_d, stats.gyro_mean, stats.accel_mean, st);
    stats.finite = true;
    return stats;
}

/// @brief Evaluate IMU-only stationarity. Insufficient samples for ANOVA (anova.valid == false)
///        conservatively evaluate to non-stationary.
inline bool evaluate_imu_stationarity(const WindowStatistics& stats, float gyro_mean_diff, float rel_norm_err,
                                      const InitialAlignmentParams::ImuStationarity& st) {
    if (!stats.anova.valid) {
        return false;
    }
    return (stats.anova.gyro_f_ratio.maxCoeff() <= st.anova_f_threshold) &&
           (stats.anova.accel_f_ratio.maxCoeff() <= st.anova_f_threshold) &&
           (gyro_mean_diff <= st.max_gyro_mean_rad_s) && (rel_norm_err <= st.max_accel_rel_norm_error);
}

inline Eigen::Matrix3f compute_gravity_rotation(const Eigen::Vector3f& specific_force,
                                                const Eigen::Vector3f& gravity_world) {
    const Eigen::Vector3f body_up = specific_force.normalized();
    const Eigen::Vector3f world_up = (-gravity_world).normalized();
    return Eigen::Quaternionf::FromTwoVectors(body_up, world_up).normalized().toRotationMatrix();
}

inline void fill_roll_pitch(const Eigen::Matrix3f& R, float& roll_rad, float& pitch_rad) {
    roll_rad = std::atan2(R(2, 1), R(2, 2));
    pitch_rad = std::asin(-std::clamp(R(2, 0), -1.0f, 1.0f));
}

inline InitialAlignmentResult build_stationary_result(InitialAlignmentResult res, AlignmentMode mode,
                                                      const WindowStatistics& stats,
                                                      const Eigen::Vector3f& a_unbiased, float a_unbiased_norm,
                                                      const Eigen::Vector3f& gravity_world, float gravity_norm,
                                                      float rel_norm_err, float gyro_mean_diff,
                                                      const IMUBias& current_bias,
                                                      const InitialAlignmentParams& params) {
    const auto& st = params.imu_stationarity;
    const auto& unc = params.uncertainty;

    res.mode = mode;
    res.R_world_imu = compute_gravity_rotation(a_unbiased, gravity_world);
    fill_roll_pitch(res.R_world_imu, res.roll_rad, res.pitch_rad);

    const bool can_estimate_gyro = params.estimate_gyro_bias && (gyro_mean_diff <= st.max_gyro_mean_rad_s);
    res.gyro_bias = can_estimate_gyro ? stats.gyro_mean.cast<float>() : current_bias.gyro_bias;
    res.gyro_bias_estimated = can_estimate_gyro;

    const float tilt_sigma = std::clamp(std::hypot(stats.accel_se.norm() / a_unbiased_norm, 0.5f * rel_norm_err),
                                        unc.min_attitude_sigma_rad, unc.max_attitude_sigma_rad);
    res.attitude_sigma_rad =
        (mode == AlignmentMode::stationary_noisy) ? std::max(tilt_sigma, unc.noisy_attitude_sigma_floor_rad) : tilt_sigma;
    res.gyro_bias_sigma =
        stats.gyro_se.maxCoeff() * (mode == AlignmentMode::stationary_noisy ? unc.noisy_gyro_bias_sigma_scale : 1.0f);
    res.accel_bias_sigma =
        (rel_norm_err > unc.accel_bias_rel_norm_trigger) ? std::abs(a_unbiased_norm - gravity_norm) : 0.0f;
    res.velocity_sigma = 0.0f;
    res.has_initial_velocity = false;
    res.initial_velocity_lidar = Eigen::Vector3f::Zero();
    res.success = true;
    return res;
}

inline InitialAlignmentResult build_soft_moving_result(InitialAlignmentResult res, const Eigen::Vector3f& a_unbiased,
                                                       const Eigen::Vector3f& gravity_world, float rel_norm_err,
                                                       const IMUBias& current_bias,
                                                       const LiDARMotionHint& lidar_hint,
                                                       const InitialAlignmentParams& params) {
    const auto& unc = params.uncertainty;

    res.mode = AlignmentMode::soft_moving;
    res.gyro_bias = current_bias.gyro_bias;
    res.gyro_bias_estimated = false;
    if (rel_norm_err <= unc.soft_max_gravity_rel_norm_error) {
        res.R_world_imu = compute_gravity_rotation(a_unbiased, gravity_world);
        res.attitude_sigma_rad = std::max(unc.soft_attitude_sigma_floor_rad, rel_norm_err);
    } else {
        res.R_world_imu = Eigen::Matrix3f::Identity();
        res.attitude_sigma_rad = unc.soft_identity_attitude_sigma_rad;
    }
    fill_roll_pitch(res.R_world_imu, res.roll_rad, res.pitch_rad);
    res.gyro_bias_sigma = unc.soft_gyro_bias_sigma_rad_s;
    res.accel_bias_sigma = unc.soft_accel_bias_sigma_mps2;
    if (lidar_hint.status != LiDARMotionStatus::unavailable && lidar_hint.has_velocity &&
        lidar_hint.velocity_lidar.allFinite()) {
        res.has_initial_velocity = true;
        res.initial_velocity_lidar = lidar_hint.velocity_lidar;
        res.velocity_sigma = unc.soft_velocity_sigma_with_lidar_mps;
    } else {
        res.has_initial_velocity = false;
        res.initial_velocity_lidar = Eigen::Vector3f::Zero();
        res.velocity_sigma = unc.soft_velocity_sigma_without_lidar_mps;
    }
    res.success = true;
    return res;
}

}  // namespace detail

/// @brief Estimate the initial roll/pitch (and optionally gyro bias / initial velocity)
///        using scale-invariant IMU ANOVA statistics, optional LiDAR motion hint, and
///        soft-start fallback.
inline InitialAlignmentResult estimate_initial_alignment(const std::deque<IMUMeasurement>& imu_buffer,
                                                         const Eigen::Vector3f& gravity_world,
                                                         const InitialAlignmentParams& params,
                                                         const IMUBias& current_bias,
                                                         bool allow_soft_start = false,
                                                         float accel_scale = 1.0f,
                                                         const LiDARMotionHint& lidar_hint = LiDARMotionHint{}) {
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

    if (!detail::has_required_imu_span(imu_buffer, params.required_duration_sec)) {
        const double buffer_span = imu_buffer.back().timestamp - imu_buffer.front().timestamp;
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(4)
            << "IMU buffer spans less than required_duration_sec (span=" << buffer_span
            << "s < required=" << params.required_duration_sec << "s, samples=" << imu_buffer.size() << ")";
        res.error_message = oss.str();
        return res;
    }

    const auto window = detail::extract_alignment_window(imu_buffer, params.required_duration_sec);
    if (window.empty()) {
        res.error_message = "no IMU samples in required window";
        return res;
    }

    const auto stats =
        detail::compute_window_statistics(window, static_cast<double>(accel_scale), params.imu_stationarity);
    if (!stats.finite) {
        res.error_message = "non-finite IMU measurement encountered in alignment window";
        return res;
    }

    res.gyro_std = stats.gyro_std;
    res.accel_std = stats.accel_std;
    res.accel_mean = stats.accel_mean.cast<float>();
    res.gyro_f_ratio = stats.anova.gyro_f_ratio;
    res.accel_f_ratio = stats.anova.accel_f_ratio;

    const Eigen::Vector3f a_unbiased = res.accel_mean - current_bias.accel_bias;
    const float a_unbiased_norm = a_unbiased.norm();
    res.accel_norm = a_unbiased_norm;
    if (!a_unbiased.allFinite() || !std::isfinite(a_unbiased_norm) || a_unbiased_norm < 1e-3f) {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(4)
            << "bias-corrected accel magnitude is (near) zero (|a - b_a|=" << a_unbiased_norm << " m/s^2)";
        res.error_message = oss.str();
        return res;
    }

    // Unit sanity check (always enforced, even during soft start, to catch G vs m/s^2 mismatch).
    const float rel_norm_err = std::abs(a_unbiased_norm - gravity_norm) / gravity_norm;
    if (rel_norm_err > params.imu_stationarity.max_unit_sanity_rel_norm_error) {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(4) << "|a - b_a| vs |g| mismatch exceeds "
            << (params.imu_stationarity.max_unit_sanity_rel_norm_error * 100.0f)
            << "% (|a - b_a|=" << a_unbiased_norm << ", |g|=" << gravity_norm << " m/s^2; check imu/accel_unit)";
        res.error_message = oss.str();
        return res;
    }

    const float gyro_mean_diff = (stats.gyro_mean.cast<float>() - current_bias.gyro_bias).norm();
    const bool imu_stationary =
        detail::evaluate_imu_stationarity(stats, gyro_mean_diff, rel_norm_err, params.imu_stationarity);

    // Cross-modal fusion: LiDAR classification is computed upstream in InitialAlignmentMotionChecker.
    if (lidar_hint.status == LiDARMotionStatus::moving) {
        if (!allow_soft_start) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << "LiDAR detected motion (dt=" << lidar_hint.delta_translation_m
                << "m, dr=" << lidar_hint.delta_rotation_rad << "rad, inlier=" << lidar_hint.inlier_ratio << ")";
            res.error_message = oss.str();
            return res;
        }
        return detail::build_soft_moving_result(std::move(res), a_unbiased, gravity_world, rel_norm_err, current_bias,
                                                lidar_hint, params);
    }

    if (lidar_hint.status == LiDARMotionStatus::stationary) {
        const AlignmentMode mode =
            imu_stationary ? AlignmentMode::stationary_verified : AlignmentMode::stationary_noisy;
        return detail::build_stationary_result(std::move(res), mode, stats, a_unbiased, a_unbiased_norm, gravity_world,
                                               gravity_norm, rel_norm_err, gyro_mean_diff, current_bias, params);
    }

    // LiDAR unavailable or inconclusive: rely on scale-invariant IMU statistics.
    if (imu_stationary) {
        return detail::build_stationary_result(std::move(res), AlignmentMode::stationary_verified, stats, a_unbiased,
                                               a_unbiased_norm, gravity_world, gravity_norm, rel_norm_err,
                                               gyro_mean_diff, current_bias, params);
    }

    if (!allow_soft_start) {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(3) << "IMU non-stationary (samples=" << window.size()
            << ", anova_valid=" << (stats.anova.valid ? "true" : "false") << ", gyro_F=["
            << res.gyro_f_ratio.transpose() << "], accel_F=[" << res.accel_f_ratio.transpose()
            << "], |w|=" << gyro_mean_diff << "rad/s, rel_norm_err=" << rel_norm_err << ")";
        res.error_message = oss.str();
        return res;
    }

    return detail::build_soft_moving_result(std::move(res), a_unbiased, gravity_world, rel_norm_err, current_bias,
                                            lidar_hint, params);
}

/// @brief Stateful wrapper managing the startup wait/timeout clock and LiDAR-frame rotation.
class InitialAlignmentEstimator {
public:
    using Ptr = std::shared_ptr<InitialAlignmentEstimator>;

    enum class Status : std::int8_t {
        success = 0,
        waiting,  ///< not enough data / waiting for stationarity or soft-start timeout
    };

    struct Output {
        Status status = Status::waiting;
        std::string error_message;  ///< populated on Status::waiting (diagnostic)

        // Valid only when status == success.
        AlignmentMode mode = AlignmentMode::stationary_verified;
        Eigen::Matrix3f R_gravity_lidar = Eigen::Matrix3f::Identity();
        Eigen::Vector3f gyro_bias = Eigen::Vector3f::Zero();
        bool gyro_bias_estimated = false;
        float roll_rad = 0.0f;
        float pitch_rad = 0.0f;
        float accel_norm = 0.0f;
        float attitude_sigma_rad = 0.0f;
        float gyro_bias_sigma = 0.0f;
        float accel_bias_sigma = 0.0f;
        float velocity_sigma = 0.0f;
        bool has_initial_velocity = false;
        Eigen::Vector3f initial_velocity_lidar = Eigen::Vector3f::Zero();
        Eigen::Vector3f gyro_f_ratio = Eigen::Vector3f::Zero();
        Eigen::Vector3f accel_f_ratio = Eigen::Vector3f::Zero();
        Eigen::Vector3f gyro_std = Eigen::Vector3f::Zero();
        Eigen::Vector3f accel_std = Eigen::Vector3f::Zero();

        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    };

    InitialAlignmentEstimator(const InitialAlignmentParams& params, const Eigen::Vector3f& gravity_world,
                              const Eigen::Isometry3f& T_imu_to_lidar, float accel_scale = 1.0f)
        : params_(params),
          gravity_world_(gravity_world),
          T_imu_to_lidar_(T_imu_to_lidar),
          accel_scale_(accel_scale) {}

    bool enabled() const { return this->params_.enable; }
    bool is_done() const { return this->done_; }

    /// @brief Update the raw accelerometer scale factor (e.g. after auto-detection).
    void set_accel_scale(float accel_scale) {
        if (std::isfinite(accel_scale) && accel_scale > 0.0f) {
            this->accel_scale_ = accel_scale;
        }
    }

    /// @brief Return true once the soft-start timeout has elapsed for @p scan_timestamp.
    bool is_timeout_reached(double scan_timestamp) const {
        if (this->alignment_start_timestamp_ < 0.0 || this->params_.max_wait_sec <= 0.0f) {
            return false;
        }
        return (scan_timestamp - this->alignment_start_timestamp_) >= static_cast<double>(this->params_.max_wait_sec);
    }

    /// @brief Attempt one alignment iteration.
    Output try_align(double scan_timestamp, const std::deque<IMUMeasurement>& imu_buffer,
                     const IMUBias& current_bias, const LiDARMotionHint& lidar_hint = LiDARMotionHint{}) {
        Output out;
        if (this->done_) {
            out.status = Status::success;
            return out;
        }

        if (this->alignment_start_timestamp_ < 0.0) {
            this->alignment_start_timestamp_ = scan_timestamp;
        }
        const double elapsed = scan_timestamp - this->alignment_start_timestamp_;
        const bool timeout_reached = this->is_timeout_reached(scan_timestamp);

        auto result = estimate_initial_alignment(imu_buffer, this->gravity_world_, this->params_, current_bias,
                                                 /*allow_soft_start=*/false, this->accel_scale_, lidar_hint);

        if (!result.success && timeout_reached) {
            result = estimate_initial_alignment(imu_buffer, this->gravity_world_, this->params_, current_bias,
                                                /*allow_soft_start=*/true, this->accel_scale_, lidar_hint);
        }

        if (!result.success) {
            out.status = Status::waiting;
            out.error_message = result.error_message;
            const double span =
                imu_buffer.size() >= 2 ? (imu_buffer.back().timestamp - imu_buffer.front().timestamp) : 0.0;
            std::cerr << "[InitialAlignment] waiting initial alignment: " << result.error_message
                      << " (samples=" << imu_buffer.size() << ", buffer_span=" << span
                      << "s, required=" << this->params_.required_duration_sec << "s, elapsed=" << elapsed << "s/"
                      << this->params_.max_wait_sec << "s, accel_norm=" << result.accel_norm << ", lidar="
                      << to_string(lidar_hint.status) << ", gyro_F=[" << result.gyro_f_ratio.transpose()
                      << "], accel_F=[" << result.accel_f_ratio.transpose() << "])" << std::endl;
            return out;
        }

        const Eigen::Matrix3f R_imu_to_lidar = this->T_imu_to_lidar_.linear();
        const Eigen::Matrix3f R_gravity_lidar = result.R_world_imu * R_imu_to_lidar.transpose();

        out.status = Status::success;
        out.mode = result.mode;
        out.R_gravity_lidar = R_gravity_lidar;
        out.gyro_bias = result.gyro_bias;
        out.gyro_bias_estimated = result.gyro_bias_estimated;
        out.roll_rad = result.roll_rad;
        out.pitch_rad = result.pitch_rad;
        out.accel_norm = result.accel_norm;
        out.attitude_sigma_rad = result.attitude_sigma_rad;
        out.gyro_bias_sigma = result.gyro_bias_sigma;
        out.accel_bias_sigma = result.accel_bias_sigma;
        out.velocity_sigma = result.velocity_sigma;
        out.has_initial_velocity = result.has_initial_velocity;
        out.initial_velocity_lidar = result.initial_velocity_lidar;
        out.gyro_f_ratio = result.gyro_f_ratio;
        out.accel_f_ratio = result.accel_f_ratio;
        out.gyro_std = result.gyro_std;
        out.accel_std = result.accel_std;

        this->done_ = true;

        std::cout << "[InitialAlignment] initial alignment done (mode=" << to_string(result.mode)
                  << ", lidar=" << to_string(lidar_hint.status) << "): "
                  << "roll=" << result.roll_rad * 180.0f / std::numbers::pi_v<float> << " deg, "
                  << "pitch=" << result.pitch_rad * 180.0f / std::numbers::pi_v<float> << " deg, "
                  << "|a|=" << result.accel_norm << " m/s^2, "
                  << "gyro_F=[" << result.gyro_f_ratio.transpose() << "], "
                  << "accel_F=[" << result.accel_f_ratio.transpose() << "], "
                  << "gyro_bias=[" << result.gyro_bias.transpose() << "] ("
                  << (result.gyro_bias_estimated ? "estimated" : "preserved") << ")";
        if (result.has_initial_velocity) {
            std::cout << ", v0_lidar=[" << result.initial_velocity_lidar.transpose() << "] m/s";
        }
        std::cout << std::endl;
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
