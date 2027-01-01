#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "sycl_points/algorithms/feature/covariance.hpp"
#include "sycl_points/algorithms/registration/degenerate_regularization.hpp"
#include "sycl_points/algorithms/registration/factor.hpp"
#include "sycl_points/algorithms/registration/map_prior.hpp"
#include "sycl_points/algorithms/robust/robust.hpp"

namespace sycl_points {
namespace algorithms {
namespace registration {

enum class OptimizationMethod {
    GAUSS_NEWTON = 0,
    LEVENBERG_MARQUARDT,
    POWELL_DOGLEG,
};

inline OptimizationMethod OptimizationMethod_from_string(const std::string& str) {
    std::string upper = str;
    std::transform(str.begin(), str.end(), upper.begin(), [](u_char c) { return std::toupper(c); });

    if (upper.compare("GN") == 0 || upper.compare("GAUSS_NEWTON") == 0) {
        return OptimizationMethod::GAUSS_NEWTON;
    } else if (upper.compare("LM") == 0 || upper.compare("LEVENBERG_MARQUARDT") == 0) {
        return OptimizationMethod::LEVENBERG_MARQUARDT;
    } else if (upper.compare("DOGLEG") == 0 || upper.compare("POWELL_DOGLEG") == 0) {
        return OptimizationMethod::POWELL_DOGLEG;
    }
    std::string error_str = "[OptimizationMethod_from_string] Invalid OptimizationMethod str [";
    error_str += str;
    error_str += "]";
    throw std::runtime_error(error_str);
}

struct RegistrationConvergenceCriteria {
    float translation = 1e-3f;  // translation tolerance [m]
    float rotation = 1e-3f;     // rotation tolerance [rad]
};

/// @brief Parameters used to build and evaluate an ICP factor.
struct RegistrationFactorParams {
    struct Robust {
        robust::RobustLossType type = robust::RobustLossType::NONE;  // robust loss function type
        float default_scale = 10.0f;                                 // default scale for robust loss function
    };
    struct GenZ {
        float planarity_threshold = 0.2f;
    };
    struct GICP {
        float min_eigenvalue = 1e-3f;  // minimum regularized covariance eigenvalue (normal direction)
        float max_eigenvalue = 20.0f;  // maximum regularized covariance eigenvalue (tangential / scattered direction)
    };
    struct RotationConstraint {
        struct Robust {
            float default_scale = 10.0f;  // default scale for robust loss function
        };

        bool enable = false;
        float weight = 1.0f;  // Scaling factor to balance constraint error with geometric error
        Robust robust;
    };

    RegType reg_type = RegType::GICP;
    float max_correspondence_distance = 2.0f;
    Robust robust;
    RotationConstraint rotation_constraint;
    GenZ genz;
    GICP gicp;
    bool verbose = false;
};

/// @brief Parameters selecting and configuring a nonlinear optimizer.
struct RegistrationOptimizationParams {
    struct GaussNewton {
        float lambda = 1.0f;  // damping factor
    };
    struct LevenbergMarquardt {
        size_t max_inner_iterations = 10;  // (for LM method)
        float lambda_factor = 2.0f;        // lambda increase factor (for LM method)
        float init_lambda = 1.0f;          // initial lambda (for LM method)
        float max_lambda = 1e3f;           // max lambda (for LM method)
        float min_lambda = 1e-6f;          // min lambda (for LM method)
    };
    struct Dogleg {
        float initial_trust_region_radius = 1.0f;  // Initial trust region radius (for Powell's dogleg method)
        float min_trust_region_radius = 1e-4f;     // Minimum trust region radius (for Powell's dogleg method)
        float max_trust_region_radius = 10.0f;     // Maximum trust region radius (for Powell's dogleg method)
        float eta1 = 0.25f;                        // Lower acceptance threshold for ratio (for Powell's dogleg method)
        float eta2 = 0.75f;                        // Upper acceptance threshold for ratio (for Powell's dogleg method)
        float gamma_decrease = 0.25f;              // Shrink factor for trust region (for Powell's dogleg method)
        float gamma_increase = 2.0f;               // Expand factor for trust region (for Powell's dogleg method)
    };

    GaussNewton gn;
    LevenbergMarquardt lm;
    Dogleg dogleg;
    OptimizationMethod optimization_method = OptimizationMethod::LEVENBERG_MARQUARDT;  // Optimization method selector
};

/// @brief Parameters for the complete LiDAR-only registration solver.
struct RegistrationParams : public RegistrationFactorParams, public RegistrationOptimizationParams {
    using Criteria = RegistrationConvergenceCriteria;

    RegistrationParams() = default;
    explicit RegistrationParams(const RegistrationFactorParams& factor_params,
                                const RegistrationOptimizationParams& optimization_params = {})
        : RegistrationFactorParams(factor_params), RegistrationOptimizationParams(optimization_params) {}

    size_t max_iterations = 20;
    Criteria criteria;

    DegenerateRegularizationParams degenerate_reg;  // Degenerate Regularization
    MapPriorParams map_prior;                       // MAP estimation prior using previous-frame Hessian
};

}  // namespace registration
}  // namespace algorithms
}  // namespace sycl_points
