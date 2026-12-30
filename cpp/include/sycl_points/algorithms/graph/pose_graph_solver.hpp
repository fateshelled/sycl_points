#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace sycl_points {
namespace algorithms {
namespace graph {

/// @brief Robust loss kernel applied to pose-graph edges (typically loop edges).
enum class PoseGraphRobustLoss {
    NONE = 0,
    HUBER,
    CAUCHY,
};

/// @brief Parse PoseGraphRobustLoss from string (case-insensitive).
inline PoseGraphRobustLoss pose_graph_robust_loss_from_string(const std::string& str) {
    std::string upper = str;
    std::transform(str.begin(), str.end(), upper.begin(),
                   [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    if (upper == "NONE") {
        return PoseGraphRobustLoss::NONE;
    }
    if (upper == "HUBER") {
        return PoseGraphRobustLoss::HUBER;
    }
    if (upper == "CAUCHY") {
        return PoseGraphRobustLoss::CAUCHY;
    }
    throw std::invalid_argument("[pose_graph_robust_loss_from_string] Invalid robust loss: '" + str + "'");
}

/// @brief Parameters for the sparse Levenberg-Marquardt SE(3) pose graph solver.
struct PoseGraphSolverParams {
    size_t max_iterations = 30U;
    size_t max_inner_iterations = 10U;
    double init_lambda = 1e-4;
    double min_lambda = 1e-9;
    double max_lambda = 1e9;
    double lambda_factor = 10.0;
    double convergence_rotation = 1e-5;       // [rad]
    double convergence_translation = 1e-5;    // [m]
    double convergence_relative_cost = 1e-7;  // relative cost reduction
    PoseGraphRobustLoss robust_loss = PoseGraphRobustLoss::NONE;
    double robust_scale = 1.0;
};

/// @brief Relative-pose edge connecting node `from` to node `to` via Z = T_from_to.
struct PoseGraphEdge {
    size_t from = 0U;
    size_t to = 0U;
    Eigen::Isometry3d Z = Eigen::Isometry3d::Identity();
    Eigen::Matrix<double, 6, 6> information = Eigen::Matrix<double, 6, 6>::Identity();
    bool use_robust_loss = false;

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

/// @brief Unary roll/pitch gravity-direction prior on a pose-graph node.
///        Constrains R_i^T * world_up == body_up_meas (yaw-invariant).
struct PoseGraphGravityPrior {
    size_t node = 0U;
    Eigen::Vector3d world_up = Eigen::Vector3d::UnitZ();
    Eigen::Vector3d body_up_meas = Eigen::Vector3d::UnitZ();
    double information = 0.0;      // 1 / sigma_rad^2 (> 0)
    double huber_delta_rad = 0.0;  // <= 0 disables Huber loss

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

/// @brief Optimization diagnostics returned by PoseGraphSolver::optimize().
struct PoseGraphSolverResult {
    enum class Status {
        CONVERGED = 0,
        MAX_ITERATIONS,
        NO_PROGRESS,
        INVALID_INPUT,
        DECOMPOSITION_FAILED,
        NON_FINITE,
    };

    Status status = Status::CONVERGED;
    bool converged = false;
    size_t iterations = 0U;
    size_t accepted_steps = 0U;
    double initial_cost = 0.0;
    double final_cost = 0.0;
    double final_lambda = 0.0;

    bool valid() const {
        return this->status == Status::CONVERGED || this->status == Status::MAX_ITERATIONS ||
               this->status == Status::NO_PROGRESS;
    }

    static const char* status_name(Status status) {
        switch (status) {
            case Status::CONVERGED:
                return "CONVERGED";
            case Status::MAX_ITERATIONS:
                return "MAX_ITERATIONS";
            case Status::NO_PROGRESS:
                return "NO_PROGRESS";
            case Status::INVALID_INPUT:
                return "INVALID_INPUT";
            case Status::DECOMPOSITION_FAILED:
                return "DECOMPOSITION_FAILED";
            case Status::NON_FINITE:
                return "NON_FINITE";
        }
        return "UNKNOWN";
    }
};

namespace detail {

/// @brief Skew-symmetric matrix of a 3D vector.
inline Eigen::Matrix3d skew_d(const Eigen::Vector3d& v) {
    Eigen::Matrix3d m;
    m << 0.0, -v.z(), v.y(),  //
        v.z(), 0.0, -v.x(),   //
        -v.y(), v.x(), 0.0;
    return m;
}

/// @brief SE(3) exponential map in double precision. Twist packing: [rot; trans].
inline Eigen::Isometry3d se3_exp_d(const Eigen::Matrix<double, 6, 1>& xi) {
    const Eigen::Vector3d omega = xi.head<3>();
    const Eigen::Vector3d rho = xi.tail<3>();
    const double theta_sq = omega.squaredNorm();
    const double theta = std::sqrt(theta_sq);
    const Eigen::Matrix3d Omega = skew_d(omega);
    const Eigen::Matrix3d Omega_sq = Omega * Omega;

    double A = 0.0;
    double B = 0.0;
    double C = 0.0;
    if (theta < 1e-7) {
        const double theta4 = theta_sq * theta_sq;
        A = 1.0 - theta_sq / 6.0 + theta4 / 120.0;
        B = 0.5 - theta_sq / 24.0 + theta4 / 720.0;
        C = 1.0 / 6.0 - theta_sq / 120.0 + theta4 / 5040.0;
    } else {
        A = std::sin(theta) / theta;
        B = (1.0 - std::cos(theta)) / theta_sq;
        C = (1.0 - A) / theta_sq;
    }

    const Eigen::Matrix3d I = Eigen::Matrix3d::Identity();
    const Eigen::Matrix3d R = I + A * Omega + B * Omega_sq;
    const Eigen::Matrix3d V = I + B * Omega + C * Omega_sq;

    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    T.linear() = R;
    T.translation() = V * rho;
    return T;
}

/// @brief SE(3) logarithm map in double precision. Twist packing: [rot; trans].
inline Eigen::Matrix<double, 6, 1> se3_log_d(const Eigen::Isometry3d& T) {
    Eigen::Quaterniond q(T.linear());
    q.normalize();
    if (q.w() < 0.0) {
        q.coeffs() = -q.coeffs();
    }

    const Eigen::Vector3d xyz = q.vec();
    const double xyz_norm = xyz.norm();
    const double w = q.w();

    Eigen::Vector3d omega;
    if (xyz_norm < 1e-7) {
        const double scale = (2.0 / w) * (1.0 + (xyz_norm * xyz_norm) / (6.0 * w * w));
        omega = scale * xyz;
    } else if (w < 1e-12) {
        omega = (EIGEN_PI / xyz_norm) * xyz;
    } else {
        const double theta = 2.0 * std::atan2(xyz_norm, w);
        omega = (theta / xyz_norm) * xyz;
    }

    const double theta = omega.norm();
    const double theta_sq = theta * theta;
    const Eigen::Matrix3d Omega = skew_d(omega);
    const Eigen::Matrix3d Omega_sq = Omega * Omega;

    Eigen::Matrix3d V_inv = Eigen::Matrix3d::Identity() - 0.5 * Omega;
    if (theta < 1e-7) {
        V_inv += (1.0 / 12.0 + theta_sq / 720.0) * Omega_sq;
    } else {
        const double half_theta = 0.5 * theta;
        const double coeff = (1.0 - theta * std::cos(half_theta) / (2.0 * std::sin(half_theta))) / theta_sq;
        V_inv += coeff * Omega_sq;
    }

    Eigen::Matrix<double, 6, 1> xi;
    xi.head<3>() = omega;
    xi.tail<3>() = V_inv * T.translation();
    return xi;
}

/// @brief Adjoint matrix of SE(3) element T on twists packed [rot; trans]: [[R, 0], [[t]_x R, R]].
inline Eigen::Matrix<double, 6, 6> se3_adjoint_d(const Eigen::Isometry3d& T) {
    Eigen::Matrix<double, 6, 6> ad = Eigen::Matrix<double, 6, 6>::Zero();
    ad.block<3, 3>(0, 0) = T.linear();
    ad.block<3, 3>(3, 0) = skew_d(T.translation()) * T.linear();
    ad.block<3, 3>(3, 3) = T.linear();
    return ad;
}

/// @brief Adjoint matrix of a twist xi = [rot; trans]: [[w^, 0], [v^, w^]].
inline Eigen::Matrix<double, 6, 6> se3_adjoint_twist_d(const Eigen::Matrix<double, 6, 1>& xi) {
    const Eigen::Matrix3d w_hat = skew_d(xi.head<3>());
    const Eigen::Matrix3d v_hat = skew_d(xi.tail<3>());
    Eigen::Matrix<double, 6, 6> ad = Eigen::Matrix<double, 6, 6>::Zero();
    ad.block<3, 3>(0, 0) = w_hat;
    ad.block<3, 3>(3, 0) = v_hat;
    ad.block<3, 3>(3, 3) = w_hat;
    return ad;
}

/// @brief SE(3) left Jacobian Jl(xi) = sum_{k=0}^terms ad(xi)^k / (k+1)!.
inline Eigen::Matrix<double, 6, 6> se3_left_jacobian_d(const Eigen::Matrix<double, 6, 1>& xi) {
    const int terms = xi.head<3>().norm() > 1.0 ? 28 : 16;
    const Eigen::Matrix<double, 6, 6> a = se3_adjoint_twist_d(xi);
    Eigen::Matrix<double, 6, 6> result = Eigen::Matrix<double, 6, 6>::Identity();
    Eigen::Matrix<double, 6, 6> power = Eigen::Matrix<double, 6, 6>::Identity();
    double factorial = 1.0;
    for (int k = 1; k <= terms; ++k) {
        power = power * a;
        factorial *= static_cast<double>(k + 1);
        result += power / factorial;
    }
    return result;
}

/// @brief SE(3) left Jacobian inverse Jl(xi)^-1.
inline Eigen::Matrix<double, 6, 6> se3_left_jacobian_inverse_d(const Eigen::Matrix<double, 6, 1>& xi) {
    static constexpr double kBernoulli[17] = {
        1.0,
        -0.5,
        1.0 / 6.0,
        0.0,
        -1.0 / 30.0,
        0.0,
        1.0 / 42.0,
        0.0,
        -1.0 / 30.0,
        0.0,
        5.0 / 66.0,
        0.0,
        -691.0 / 2730.0,
        0.0,
        7.0 / 6.0,
        0.0,
        -3617.0 / 510.0,
    };

    const double theta = xi.head<3>().norm();
    if (theta < 1.0) {
        const Eigen::Matrix<double, 6, 6> a = se3_adjoint_twist_d(xi);
        Eigen::Matrix<double, 6, 6> result = Eigen::Matrix<double, 6, 6>::Zero();
        Eigen::Matrix<double, 6, 6> power = Eigen::Matrix<double, 6, 6>::Identity();
        double factorial = 1.0;
        for (int k = 0; k <= 16; ++k) {
            if (k > 0) {
                power = power * a;
                factorial *= static_cast<double>(k);
            }
            result += (kBernoulli[k] / factorial) * power;
        }
        return result;
    }

    const Eigen::Matrix<double, 6, 6> jl = se3_left_jacobian_d(xi);
    const Eigen::PartialPivLU<Eigen::Matrix<double, 6, 6>> lu(jl);
    return lu.inverse();
}

/// @brief SE(3) right Jacobian inverse Jr(r)^-1 = Jl(-r)^-1.
inline Eigen::Matrix<double, 6, 6> se3_right_jacobian_inverse_d(const Eigen::Matrix<double, 6, 1>& r) {
    return se3_left_jacobian_inverse_d(-r);
}

/// @brief Re-orthonormalize the rotation block of an Isometry3d.
inline void normalize_isometry_d(Eigen::Isometry3d& T) {
    Eigen::Quaterniond q(T.linear());
    q.normalize();
    T.linear() = q.toRotationMatrix();
}

/// @brief Evaluate robust loss value and IRLS weight from residual norm s >= 0.
inline void evaluate_robust_kernel(PoseGraphRobustLoss loss_type, double scale, double s, double s_sq,
                                   double& cost_out, double& weight_out) {
    if (loss_type == PoseGraphRobustLoss::HUBER) {
        if (s <= scale) {
            cost_out = 0.5 * s_sq;
            weight_out = 1.0;
        } else {
            cost_out = scale * (s - 0.5 * scale);
            weight_out = scale / s;
        }
        return;
    }
    if (loss_type == PoseGraphRobustLoss::CAUCHY) {
        const double inv_c2 = 1.0 / (scale * scale);
        const double denom = 1.0 + s_sq * inv_c2;
        cost_out = 0.5 * (scale * scale) * std::log(denom);
        weight_out = 1.0 / denom;
        return;
    }
    cost_out = 0.5 * s_sq;
    weight_out = 1.0;
}

}  // namespace detail

/// @brief Sparse SE(3) pose graph optimizer backed by Eigen::SimplicialLDLT and Levenberg-Marquardt.
class PoseGraphSolver {
public:
    explicit PoseGraphSolver(const PoseGraphSolverParams& params = PoseGraphSolverParams()) : params_(params) {
        this->validate_params();
    }

    const PoseGraphSolverParams& params() const { return this->params_; }

    /// @brief Validate and sanitize a 6x6 information matrix into a symmetric PSD matrix.
    ///        Rejects matrices with negative eigenvalues beyond `1e-12 * max(1, |max_eig|)`;
    ///        tiny negative eigenvalues within that tolerance are clipped to zero so cost,
    ///        gradient, and Hessian always see the exact same PSD matrix.
    static std::optional<Eigen::Matrix<double, 6, 6>> sanitize_information_matrix(
        const Eigen::Matrix<double, 6, 6>& information, bool require_nonzero = false) {
        if (!information.allFinite()) {
            return std::nullopt;
        }
        const Eigen::Matrix<double, 6, 6> sym = 0.5 * (information + information.transpose());
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> eig(sym);
        if (eig.info() != Eigen::Success) {
            return std::nullopt;
        }
        const double min_eig = eig.eigenvalues().minCoeff();
        const double max_eig = eig.eigenvalues().maxCoeff();
        if (!std::isfinite(min_eig) || !std::isfinite(max_eig)) {
            return std::nullopt;
        }
        const double tol = -1e-12 * std::max(1.0, std::abs(max_eig));
        if (min_eig < tol) {
            return std::nullopt;
        }
        if (require_nonzero && max_eig <= 1e-12) {
            return std::nullopt;
        }
        if (min_eig < 0.0) {
            const Eigen::Matrix<double, 6, 1> clipped = eig.eigenvalues().cwiseMax(0.0);
            Eigen::Matrix<double, 6, 6> psd =
                eig.eigenvectors() * clipped.asDiagonal() * eig.eigenvectors().transpose();
            psd = 0.5 * (psd + psd.transpose());
            if (!psd.allFinite()) {
                return std::nullopt;
            }
            return psd;
        }
        return sym;
    }

    /// @brief Verify that the symmetrized 6x6 information matrix is finite and positive semi-definite.
    static bool is_valid_information_matrix(const Eigen::Matrix<double, 6, 6>& information,
                                            bool require_nonzero = false) {
        return sanitize_information_matrix(information, require_nonzero).has_value();
    }

    /// @brief Construct a diagonal 6x6 information matrix from rotation [rad] and translation [m] sigmas.
    static Eigen::Matrix<double, 6, 6> make_diagonal_information(double sigma_rotation, double sigma_translation) {
        if (!std::isfinite(sigma_rotation) || sigma_rotation <= 0.0 ||
            !std::isfinite(sigma_translation) || sigma_translation <= 0.0) {
            throw std::invalid_argument("[PoseGraphSolver::make_diagonal_information] sigmas must be positive");
        }
        Eigen::Matrix<double, 6, 6> omega = Eigen::Matrix<double, 6, 6>::Zero();
        omega.block<3, 3>(0, 0) =
            Eigen::Matrix3d::Identity() / (sigma_rotation * sigma_rotation);
        omega.block<3, 3>(3, 3) =
            Eigen::Matrix3d::Identity() / (sigma_translation * sigma_translation);
        return omega;
    }

    /// @brief Compute reduced chi-squared variance scale s^2 = max(1.0, 2 * error / (3 * inlier - 6))
    ///        matching MapPrior calibration. Returns nullopt when DOF <= 0 or error is invalid.
    static std::optional<double> reduced_chi2_scale(double error, uint32_t inlier) {
        const double dof = 3.0 * static_cast<double>(inlier) - 6.0;
        if (dof <= 0.0 || !std::isfinite(error) || error < 0.0) {
            return std::nullopt;
        }
        return std::max(1.0, 2.0 * error / dof);
    }

    /// @brief Project a GICP registration Hessian H_reg (right-perturbation of T_to_from) into the
    ///        pose-graph relative-pose information matrix for Z = T_from_to = T_to_from^-1.
    ///
    /// With T_to_from = Z^-1 Exp(delta_reg) and r = Log(Z^-1 T_from_to) = -Ad(Z^-1) delta_reg,
    /// delta_reg = -Ad(Z) r, so:
    ///     1/2 delta_reg^T H_reg delta_reg = 1/2 r^T (Ad(Z)^T H_reg Ad(Z)) r.
    /// Negative eigenvalues from float round-off are clipped to zero so degenerate directions stay
    /// unconstrained and the resulting matrix is guaranteed symmetric PSD.
    static std::optional<Eigen::Matrix<double, 6, 6>> information_from_gicp_hessian(
        const Eigen::Matrix<float, 6, 6>& H_reg, const Eigen::Isometry3f& Z_from_to, double scale = 1.0) {
        if (!H_reg.allFinite() || !Z_from_to.matrix().allFinite() || !std::isfinite(scale) || scale <= 0.0) {
            return std::nullopt;
        }

        const Eigen::Matrix<double, 6, 6> H_d = H_reg.cast<double>();
        const Eigen::Matrix<double, 6, 6> H_sym = 0.5 * (H_d + H_d.transpose());

        Eigen::Isometry3d Z_d = Z_from_to.cast<double>();
        detail::normalize_isometry_d(Z_d);
        const Eigen::Matrix<double, 6, 6> ad_Z = detail::se3_adjoint_d(Z_d);

        Eigen::Matrix<double, 6, 6> omega = scale * (ad_Z.transpose() * H_sym * ad_Z);
        omega = 0.5 * (omega + omega.transpose());
        if (!omega.allFinite()) {
            return std::nullopt;
        }

        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> eig(omega);
        if (eig.info() != Eigen::Success) {
            return std::nullopt;
        }
        const double max_eig = eig.eigenvalues().maxCoeff();
        if (!std::isfinite(max_eig) || max_eig <= 1e-12) {
            return std::nullopt;
        }

        const Eigen::Matrix<double, 6, 1> clipped = eig.eigenvalues().cwiseMax(0.0);
        omega = eig.eigenvectors() * clipped.asDiagonal() * eig.eigenvectors().transpose();
        omega = 0.5 * (omega + omega.transpose());
        if (!omega.allFinite()) {
            return std::nullopt;
        }
        return omega;
    }

    /// @brief Optimize poses in place using sparse Levenberg-Marquardt.
    /// @param poses Node poses T_map_node (updated only when optimization succeeds or improves).
    /// @param edges Relative-pose constraints.
    /// @param fixed_nodes Node indices held fixed (defaults to {0} when empty).
    /// @param gravity_priors Optional unary roll/pitch gravity-direction priors on nodes.
    PoseGraphSolverResult optimize(std::vector<Eigen::Isometry3d>& poses,
                                   const std::vector<PoseGraphEdge>& edges,
                                   const std::vector<size_t>& fixed_nodes = {0U},
                                   const std::vector<PoseGraphGravityPrior>& gravity_priors = {}) const {
        PoseGraphSolverResult result;
        const size_t num_nodes = poses.size();
        if (num_nodes == 0U) {
            result.status = PoseGraphSolverResult::Status::CONVERGED;
            result.converged = true;
            return result;
        }

        for (const auto& pose : poses) {
            if (!pose.matrix().allFinite()) {
                result.status = PoseGraphSolverResult::Status::INVALID_INPUT;
                return result;
            }
        }
        std::vector<Eigen::Matrix<double, 6, 6>> sanitized_omegas;
        sanitized_omegas.reserve(edges.size());
        for (const auto& edge : edges) {
            if (edge.from >= num_nodes || edge.to >= num_nodes || edge.from == edge.to ||
                !edge.Z.matrix().allFinite()) {
                result.status = PoseGraphSolverResult::Status::INVALID_INPUT;
                return result;
            }
            const auto omega = sanitize_information_matrix(edge.information);
            if (!omega.has_value()) {
                result.status = PoseGraphSolverResult::Status::INVALID_INPUT;
                return result;
            }
            sanitized_omegas.push_back(*omega);
        }

        std::vector<PoseGraphGravityPrior> sanitized_priors;
        sanitized_priors.reserve(gravity_priors.size());
        for (const auto& prior : gravity_priors) {
            if (prior.node >= num_nodes || !prior.world_up.allFinite() || !prior.body_up_meas.allFinite() ||
                !std::isfinite(prior.information) || prior.information <= 0.0 ||
                !std::isfinite(prior.huber_delta_rad) || prior.huber_delta_rad < 0.0) {
                result.status = PoseGraphSolverResult::Status::INVALID_INPUT;
                return result;
            }
            const double world_norm = prior.world_up.norm();
            const double body_norm = prior.body_up_meas.norm();
            if (!std::isfinite(world_norm) || world_norm <= 1e-6 ||
                !std::isfinite(body_norm) || body_norm <= 1e-6) {
                result.status = PoseGraphSolverResult::Status::INVALID_INPUT;
                return result;
            }
            PoseGraphGravityPrior clean = prior;
            clean.world_up /= world_norm;
            clean.body_up_meas /= body_norm;
            sanitized_priors.push_back(clean);
        }

        std::vector<bool> is_fixed(num_nodes, false);
        if (fixed_nodes.empty()) {
            is_fixed[0] = true;
        } else {
            for (const size_t idx : fixed_nodes) {
                if (idx >= num_nodes) {
                    result.status = PoseGraphSolverResult::Status::INVALID_INPUT;
                    return result;
                }
                is_fixed[idx] = true;
            }
        }

        std::vector<int> free_index(num_nodes, -1);
        int num_free = 0;
        for (size_t i = 0; i < num_nodes; ++i) {
            if (!is_fixed[i]) {
                free_index[i] = num_free++;
            }
        }

        const double initial_cost = this->evaluate_cost(poses, edges, sanitized_omegas, sanitized_priors);
        if (!std::isfinite(initial_cost)) {
            result.status = PoseGraphSolverResult::Status::NON_FINITE;
            return result;
        }
        result.initial_cost = initial_cost;
        result.final_cost = initial_cost;
        result.final_lambda = this->params_.init_lambda;

        if (num_free == 0 || (edges.empty() && sanitized_priors.empty())) {
            result.status = PoseGraphSolverResult::Status::CONVERGED;
            result.converged = true;
            return result;
        }

        const Eigen::Index dim = static_cast<Eigen::Index>(num_free) * 6;
        double lambda = this->params_.init_lambda;
        double current_cost = initial_cost;

        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>, Eigen::Lower> ldlt;
        bool pattern_analyzed = false;

        std::vector<Eigen::Triplet<double>> triplets;
        // Per edge: up to 2 diagonal blocks (21 lower entries each) + 1 off-diagonal block (36 entries),
        // per gravity prior: 1 rotation 3x3 lower diagonal block (6 entries),
        // plus 6*num_free structural diagonal zero entries.
        triplets.reserve(edges.size() * 78U + sanitized_priors.size() * 6U + static_cast<size_t>(dim));

        Eigen::SparseMatrix<double> H(dim, dim);
        Eigen::SparseMatrix<double> H_reg(dim, dim);
        Eigen::VectorXd b(dim);

        for (size_t iter = 0; iter < this->params_.max_iterations; ++iter) {
            triplets.clear();
            for (Eigen::Index k = 0; k < dim; ++k) {
                triplets.emplace_back(k, k, 0.0);
            }
            b.setZero();

            double assembled_cost = 0.0;
            for (size_t edge_idx = 0; edge_idx < edges.size(); ++edge_idx) {
                const auto& edge = edges[edge_idx];
                const Eigen::Isometry3d& Ti = poses[edge.from];
                const Eigen::Isometry3d& Tj = poses[edge.to];
                const Eigen::Matrix<double, 6, 6>& omega = sanitized_omegas[edge_idx];

                const Eigen::Isometry3d err_T = edge.Z.inverse() * (Ti.inverse() * Tj);
                const Eigen::Matrix<double, 6, 1> r = detail::se3_log_d(err_T);
                const double s_sq = std::max(0.0, static_cast<double>((r.transpose() * omega * r)(0, 0)));
                const double s = std::sqrt(s_sq);

                double edge_cost = 0.0;
                double weight = 1.0;
                const PoseGraphRobustLoss loss_type =
                    edge.use_robust_loss ? this->params_.robust_loss : PoseGraphRobustLoss::NONE;
                detail::evaluate_robust_kernel(loss_type, this->params_.robust_scale, s, s_sq, edge_cost, weight);
                assembled_cost += edge_cost;

                const int fi = free_index[edge.from];
                const int fj = free_index[edge.to];
                if (fi < 0 && fj < 0) {
                    continue;
                }

                const Eigen::Matrix<double, 6, 6> Jj = detail::se3_right_jacobian_inverse_d(r);
                const Eigen::Matrix<double, 6, 6> Ji = -Jj * detail::se3_adjoint_d(Tj.inverse() * Ti);
                const Eigen::Matrix<double, 6, 6> w_omega = weight * omega;

                if (fi >= 0) {
                    const Eigen::Matrix<double, 6, 6> Jit_omega = Ji.transpose() * w_omega;
                    const Eigen::Matrix<double, 6, 6> Hii = Jit_omega * Ji;
                    const Eigen::Matrix<double, 6, 1> bi = Jit_omega * r;
                    b.segment<6>(static_cast<Eigen::Index>(fi) * 6) += bi;
                    append_lower_diagonal_block(triplets, fi, Hii);
                }
                if (fj >= 0) {
                    const Eigen::Matrix<double, 6, 6> Jjt_omega = Jj.transpose() * w_omega;
                    const Eigen::Matrix<double, 6, 6> Hjj = Jjt_omega * Jj;
                    const Eigen::Matrix<double, 6, 1> bj = Jjt_omega * r;
                    b.segment<6>(static_cast<Eigen::Index>(fj) * 6) += bj;
                    append_lower_diagonal_block(triplets, fj, Hjj);
                }
                if (fi >= 0 && fj >= 0) {
                    const Eigen::Matrix<double, 6, 6> Hij = Ji.transpose() * w_omega * Jj;
                    if (fi > fj) {
                        append_lower_offdiag_block(triplets, fi, fj, Hij);
                    } else {
                        append_lower_offdiag_block(triplets, fj, fi, Hij.transpose());
                    }
                }
            }

            for (const auto& prior : sanitized_priors) {
                const Eigen::Vector3d u_pred = poses[prior.node].linear().transpose() * prior.world_up;
                const Eigen::Vector3d r = u_pred - prior.body_up_meas;
                const double e_sq = r.squaredNorm();
                const double e = std::sqrt(e_sq);

                double prior_cost = 0.0;
                double weight = 1.0;
                if (prior.huber_delta_rad > 0.0 && e > prior.huber_delta_rad) {
                    prior_cost = prior.information * prior.huber_delta_rad * (e - 0.5 * prior.huber_delta_rad);
                    weight = prior.huber_delta_rad / e;
                } else {
                    prior_cost = 0.5 * prior.information * e_sq;
                    weight = 1.0;
                }
                assembled_cost += prior_cost;

                const int fi = free_index[prior.node];
                if (fi < 0) {
                    continue;
                }

                // Right-perturbation Jacobian: (R * Exp(dphi))^T * world_up ~= u_pred + [u_pred]_x * dphi.
                const Eigen::Matrix3d J_rot = detail::skew_d(u_pred);
                const double eff_info = prior.information * weight;
                Eigen::Matrix3d H_rot = eff_info * (J_rot.transpose() * J_rot);
                H_rot = 0.5 * (H_rot + H_rot.transpose());
                const Eigen::Vector3d b_rot = eff_info * (J_rot.transpose() * r);

                const Eigen::Index base = static_cast<Eigen::Index>(fi) * 6;
                b.segment<3>(base) += b_rot;
                for (int col = 0; col < 3; ++col) {
                    for (int row = col; row < 3; ++row) {
                        triplets.emplace_back(base + row, base + col, H_rot(row, col));
                    }
                }
            }

            if (!std::isfinite(assembled_cost) || !b.allFinite()) {
                result.status = PoseGraphSolverResult::Status::NON_FINITE;
                result.final_cost = current_cost;
                result.final_lambda = lambda;
                return result;
            }
            current_cost = assembled_cost;

            H.setFromTriplets(triplets.begin(), triplets.end());
            H.makeCompressed();
            if (!pattern_analyzed) {
                ldlt.analyzePattern(H);
                if (ldlt.info() != Eigen::Success) {
                    result.status = PoseGraphSolverResult::Status::DECOMPOSITION_FAILED;
                    result.final_cost = current_cost;
                    result.final_lambda = lambda;
                    return result;
                }
                pattern_analyzed = true;
            }

            bool accepted = false;
            bool converged = false;
            bool saw_converged_rejected = false;
            for (size_t inner = 0; inner < this->params_.max_inner_iterations; ++inner) {
                H_reg = H;
                for (Eigen::Index k = 0; k < dim; ++k) {
                    double& diag = H_reg.coeffRef(k, k);
                    diag += lambda * std::max(diag, 1.0);
                }

                ldlt.factorize(H_reg);
                if (ldlt.info() == Eigen::Success && ldlt.vectorD().minCoeff() > 0.0) {
                    const Eigen::VectorXd delta = ldlt.solve(-b);
                    if (delta.allFinite()) {
                        double max_rot = 0.0;
                        double max_trans = 0.0;
                        std::vector<Eigen::Isometry3d> trial_poses = poses;
                        for (size_t i = 0; i < num_nodes; ++i) {
                            const int fi = free_index[i];
                            if (fi < 0) {
                                continue;
                            }
                            const Eigen::Matrix<double, 6, 1> d =
                                delta.segment<6>(static_cast<Eigen::Index>(fi) * 6);
                            max_rot = std::max(max_rot, d.head<3>().norm());
                            max_trans = std::max(max_trans, d.tail<3>().norm());
                            trial_poses[i] = poses[i] * detail::se3_exp_d(d);
                            detail::normalize_isometry_d(trial_poses[i]);
                        }

                        const bool step_small = max_rot <= this->params_.convergence_rotation &&
                                                max_trans <= this->params_.convergence_translation;
                        const double trial_cost =
                            this->evaluate_cost(trial_poses, edges, sanitized_omegas, sanitized_priors);
                        if (std::isfinite(trial_cost) && trial_cost <= current_cost) {
                            const double cost_reduction = current_cost - trial_cost;
                            const bool rel_cost_small =
                                cost_reduction <=
                                this->params_.convergence_relative_cost * std::max(1.0, current_cost);
                            poses.swap(trial_poses);
                            current_cost = trial_cost;
                            ++result.accepted_steps;
                            accepted = true;
                            lambda = std::max(lambda / this->params_.lambda_factor, this->params_.min_lambda);
                            if (step_small || (rel_cost_small && max_rot <= 10.0 * this->params_.convergence_rotation &&
                                               max_trans <= 10.0 * this->params_.convergence_translation)) {
                                converged = true;
                            }
                            break;
                        }
                        if (step_small) {
                            saw_converged_rejected = true;
                        }
                    }
                }

                lambda = std::min(lambda * this->params_.lambda_factor, this->params_.max_lambda);
            }

            result.iterations = iter + 1U;
            result.final_cost = current_cost;
            result.final_lambda = lambda;

            if (!accepted) {
                if (saw_converged_rejected) {
                    result.status = PoseGraphSolverResult::Status::CONVERGED;
                    result.converged = true;
                } else {
                    result.status = PoseGraphSolverResult::Status::NO_PROGRESS;
                    result.converged = false;
                }
                return result;
            }

            if (converged) {
                result.status = PoseGraphSolverResult::Status::CONVERGED;
                result.converged = true;
                return result;
            }
        }

        result.status = PoseGraphSolverResult::Status::MAX_ITERATIONS;
        result.converged = false;
        return result;
    }

private:
    PoseGraphSolverParams params_;

    void validate_params() const {
        if (this->params_.max_iterations == 0U || this->params_.max_inner_iterations == 0U) {
            throw std::invalid_argument("[PoseGraphSolver] max_iterations and max_inner_iterations must be positive");
        }
        if (!std::isfinite(this->params_.init_lambda) || !std::isfinite(this->params_.min_lambda) ||
            !std::isfinite(this->params_.max_lambda) || !std::isfinite(this->params_.lambda_factor) ||
            this->params_.min_lambda <= 0.0 || this->params_.init_lambda < this->params_.min_lambda ||
            this->params_.init_lambda > this->params_.max_lambda || this->params_.lambda_factor <= 1.0) {
            throw std::invalid_argument("[PoseGraphSolver] invalid LM lambda parameters");
        }
        if (!std::isfinite(this->params_.convergence_rotation) || this->params_.convergence_rotation < 0.0 ||
            !std::isfinite(this->params_.convergence_translation) || this->params_.convergence_translation < 0.0 ||
            !std::isfinite(this->params_.convergence_relative_cost) ||
            this->params_.convergence_relative_cost < 0.0) {
            throw std::invalid_argument("[PoseGraphSolver] invalid convergence thresholds");
        }
        if (!std::isfinite(this->params_.robust_scale) || this->params_.robust_scale <= 0.0) {
            throw std::invalid_argument("[PoseGraphSolver] robust_scale must be finite and positive");
        }
    }

    double evaluate_cost(const std::vector<Eigen::Isometry3d>& poses,
                         const std::vector<PoseGraphEdge>& edges,
                         const std::vector<Eigen::Matrix<double, 6, 6>>& sanitized_omegas,
                         const std::vector<PoseGraphGravityPrior>& sanitized_priors) const {
        double total = 0.0;
        for (size_t edge_idx = 0; edge_idx < edges.size(); ++edge_idx) {
            const auto& edge = edges[edge_idx];
            const Eigen::Isometry3d err_T = edge.Z.inverse() * (poses[edge.from].inverse() * poses[edge.to]);
            const Eigen::Matrix<double, 6, 1> r = detail::se3_log_d(err_T);
            const Eigen::Matrix<double, 6, 6>& omega = sanitized_omegas[edge_idx];
            const double s_sq = std::max(0.0, static_cast<double>((r.transpose() * omega * r)(0, 0)));
            const double s = std::sqrt(s_sq);

            double edge_cost = 0.0;
            double weight = 1.0;
            const PoseGraphRobustLoss loss_type =
                edge.use_robust_loss ? this->params_.robust_loss : PoseGraphRobustLoss::NONE;
            detail::evaluate_robust_kernel(loss_type, this->params_.robust_scale, s, s_sq, edge_cost, weight);
            total += edge_cost;
            if (!std::isfinite(total)) {
                return total;
            }
        }
        for (const auto& prior : sanitized_priors) {
            const Eigen::Vector3d u_pred = poses[prior.node].linear().transpose() * prior.world_up;
            const Eigen::Vector3d r = u_pred - prior.body_up_meas;
            const double e_sq = r.squaredNorm();
            if (prior.huber_delta_rad > 0.0) {
                const double e = std::sqrt(e_sq);
                if (e > prior.huber_delta_rad) {
                    total += prior.information * prior.huber_delta_rad * (e - 0.5 * prior.huber_delta_rad);
                } else {
                    total += 0.5 * prior.information * e_sq;
                }
            } else {
                total += 0.5 * prior.information * e_sq;
            }
            if (!std::isfinite(total)) {
                return total;
            }
        }
        return total;
    }

    static void append_lower_diagonal_block(std::vector<Eigen::Triplet<double>>& triplets, int free_idx,
                                            const Eigen::Matrix<double, 6, 6>& block) {
        const Eigen::Index base = static_cast<Eigen::Index>(free_idx) * 6;
        for (int col = 0; col < 6; ++col) {
            for (int row = col; row < 6; ++row) {
                triplets.emplace_back(base + row, base + col, block(row, col));
            }
        }
    }

    static void append_lower_offdiag_block(std::vector<Eigen::Triplet<double>>& triplets, int row_free_idx,
                                           int col_free_idx, const Eigen::Matrix<double, 6, 6>& block) {
        const Eigen::Index row_base = static_cast<Eigen::Index>(row_free_idx) * 6;
        const Eigen::Index col_base = static_cast<Eigen::Index>(col_free_idx) * 6;
        for (int col = 0; col < 6; ++col) {
            for (int row = 0; row < 6; ++row) {
                triplets.emplace_back(row_base + row, col_base + col, block(row, col));
            }
        }
    }
};

}  // namespace graph
}  // namespace algorithms
}  // namespace sycl_points
