#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace sycl_points {
namespace imu {

inline constexpr float kStandardGravityMps2 = 9.80665f;

/// @brief Mode controlling how raw accelerometer units are converted to [m/s^2].
enum class AccelUnitMode : std::int8_t {
    M_S2 = 0,  ///< Raw measurements are already in [m/s^2] (default)
    G,         ///< Raw measurements are in [G] (multiplied by gravity_scale)
    AUTO,      ///< Automatically detect [m/s^2] vs [G] from the median raw accel norm
};

inline const char* to_string(AccelUnitMode mode) {
    switch (mode) {
        case AccelUnitMode::M_S2:
            return "m_s2";
        case AccelUnitMode::G:
            return "G";
        case AccelUnitMode::AUTO:
            return "auto";
    }
    return "unknown";
}

/// @brief Parse an acceleration unit string ("m_s2", "m/s2", "mps2", "G", "auto").
inline AccelUnitMode accel_unit_mode_from_string(const std::string& str) {
    size_t first = 0;
    while (first < str.size() && std::isspace(static_cast<unsigned char>(str[first]))) {
        ++first;
    }
    size_t last = str.size();
    while (last > first && std::isspace(static_cast<unsigned char>(str[last - 1]))) {
        --last;
    }

    std::string upper;
    upper.reserve(last - first);
    for (size_t i = first; i < last; ++i) {
        upper.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(str[i]))));
    }

    if (upper == "M_S2" || upper == "M/S2" || upper == "MPS2") {
        return AccelUnitMode::M_S2;
    }
    if (upper == "G") {
        return AccelUnitMode::G;
    }
    if (upper == "AUTO") {
        return AccelUnitMode::AUTO;
    }
    throw std::invalid_argument("Invalid imu/accel_unit '" + str + "' (expected 'm_s2', 'G', or 'auto')");
}

/// @brief Parameters for automatic [m/s^2] vs [G] detection.
struct AccelUnitAutoDetectParams {
    /// Minimum number of finite raw accelerometer samples required before deciding.
    size_t min_samples = 10;

    /// Maximum number of recent sample norms retained while undecided.
    size_t max_window_samples = 128;

    /// Inclusive lower bound of median |a_raw| classified as [G].
    float g_unit_min_norm = 0.2f;

    /// Inclusive upper bound of median |a_raw| classified as [G].
    float g_unit_max_norm = 3.0f;

    /// Inclusive lower bound of median |a_raw| classified as [m/s^2].
    float m_s2_min_norm = 5.0f;

    /// Scale factor applied when [G] is detected or explicitly selected.
    float gravity_scale = kStandardGravityMps2;
};

/// @brief Streaming detector that resolves raw accelerometer scale ([m/s^2] vs [G]).
///
/// Uses the median norm of raw accelerometer samples so isolated shock spikes do not
/// misclassify the unit. Once resolved, the decision is latched for the session.
class AccelUnitDetector {
public:
    explicit AccelUnitDetector(AccelUnitMode mode = AccelUnitMode::M_S2, float initial_scale = 1.0f,
                               const AccelUnitAutoDetectParams& params = AccelUnitAutoDetectParams{})
        : configured_mode_(mode), params_(params) {
        const float safe_gravity_scale =
            (std::isfinite(params_.gravity_scale) && params_.gravity_scale > 0.0f) ? params_.gravity_scale
                                                                                    : kStandardGravityMps2;
        params_.gravity_scale = safe_gravity_scale;
        params_.max_window_samples = std::max<size_t>(1, params_.max_window_samples);
        params_.min_samples = std::min(std::max<size_t>(1, params_.min_samples), params_.max_window_samples);

        if (configured_mode_ == AccelUnitMode::AUTO) {
            resolved_ = false;
            resolved_mode_ = AccelUnitMode::M_S2;
            resolved_scale_ = (std::isfinite(initial_scale) && initial_scale > 0.0f) ? initial_scale : 1.0f;
            norms_.reserve(params_.max_window_samples);
        } else if (configured_mode_ == AccelUnitMode::G) {
            resolved_ = true;
            resolved_mode_ = AccelUnitMode::G;
            resolved_scale_ =
                (std::isfinite(initial_scale) && initial_scale > 0.0f && initial_scale != 1.0f)
                    ? initial_scale
                    : safe_gravity_scale;
        } else {
            // Preserve caller-specified initial_scale for backward compatibility when
            // accel_scale is configured directly without changing accel_unit_mode.
            resolved_ = true;
            resolved_mode_ = AccelUnitMode::M_S2;
            resolved_scale_ = (std::isfinite(initial_scale) && initial_scale > 0.0f) ? initial_scale : 1.0f;
        }
    }

    /// @brief Observe one raw accelerometer measurement.
    /// @return True on the call that resolves the unit for the first time.
    bool observe(const Eigen::Vector3f& raw_accel) {
        if (resolved_ || !raw_accel.allFinite()) {
            return false;
        }
        const float norm = raw_accel.norm();
        if (!std::isfinite(norm)) {
            return false;
        }

        const size_t max_window = params_.max_window_samples;
        if (norms_.size() >= max_window) {
            norms_.erase(norms_.begin());
        }
        norms_.push_back(norm);
        ++observed_samples_;

        const size_t min_samples = params_.min_samples;
        if (norms_.size() < min_samples) {
            return false;
        }

        std::vector<float> sorted = norms_;
        const size_t mid = sorted.size() / 2;
        std::nth_element(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(mid), sorted.end());
        float median_norm = sorted[mid];
        if ((sorted.size() % 2) == 0) {
            const float lower_max =
                *std::max_element(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(mid));
            median_norm = 0.5f * (lower_max + median_norm);
        }
        has_median_norm_ = true;
        last_median_norm_ = median_norm;

        if (median_norm >= params_.g_unit_min_norm && median_norm <= params_.g_unit_max_norm) {
            resolved_mode_ = AccelUnitMode::G;
            resolved_scale_ = params_.gravity_scale;
            resolved_ = true;
            norms_.clear();
            return true;
        }
        if (median_norm >= params_.m_s2_min_norm) {
            resolved_mode_ = AccelUnitMode::M_S2;
            resolved_scale_ = 1.0f;
            resolved_ = true;
            norms_.clear();
            return true;
        }
        return false;
    }

    bool is_auto() const { return configured_mode_ == AccelUnitMode::AUTO; }
    bool is_resolved() const { return resolved_; }
    float scale() const { return resolved_scale_; }
    AccelUnitMode resolved_mode() const { return resolved_mode_; }
    size_t observed_samples() const { return observed_samples_; }
    size_t min_samples() const { return params_.min_samples; }
    bool has_median_norm() const { return has_median_norm_; }
    float last_median_norm() const { return last_median_norm_; }

    /// @brief Format a concise status summary for waiting/diagnostic logs.
    std::string diagnostic_summary() const {
        std::ostringstream oss;
        oss << "samples=" << observed_samples_ << "/" << params_.min_samples;
        if (has_median_norm_) {
            oss << std::fixed << std::setprecision(3) << ", median_|a|=" << last_median_norm_;
        }
        return oss.str();
    }

private:
    AccelUnitMode configured_mode_ = AccelUnitMode::M_S2;
    AccelUnitMode resolved_mode_ = AccelUnitMode::M_S2;
    AccelUnitAutoDetectParams params_;
    bool resolved_ = true;
    float resolved_scale_ = 1.0f;
    size_t observed_samples_ = 0;
    bool has_median_norm_ = false;
    float last_median_norm_ = 0.0f;
    std::vector<float> norms_;
};

}  // namespace imu
}  // namespace sycl_points
