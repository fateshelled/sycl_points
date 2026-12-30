#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cmath>
#include <random>
#include <vector>

#include "sycl_points/algorithms/graph/pose_graph_solver.hpp"

namespace {

using sycl_points::algorithms::graph::PoseGraphEdge;
using sycl_points::algorithms::graph::PoseGraphRobustLoss;
using sycl_points::algorithms::graph::PoseGraphSolver;
using sycl_points::algorithms::graph::PoseGraphSolverParams;
using sycl_points::algorithms::graph::PoseGraphSolverResult;
namespace detail = sycl_points::algorithms::graph::detail;

Eigen::Isometry3d MakePose(const double rx, const double ry, const double rz, const double tx, const double ty,
                           const double tz) {
    Eigen::Matrix<double, 6, 1> xi;
    xi << rx, ry, rz, tx, ty, tz;
    return detail::se3_exp_d(xi);
}

double RotationDistanceRad(const Eigen::Isometry3d& a, const Eigen::Isometry3d& b) {
    const Eigen::AngleAxisd aa((a.inverse() * b).linear());
    return std::abs(aa.angle());
}

}  // namespace

TEST(PoseGraphSolverTest, LieOperationsRoundTripAndJacobians) {
    std::vector<Eigen::Matrix<double, 6, 1>> twists;
    {
        Eigen::Matrix<double, 6, 1> t0;
        t0 << 1e-9, -2e-9, 3e-9, 0.05, -0.02, 0.01;
        twists.push_back(t0);
    }
    {
        Eigen::Matrix<double, 6, 1> t1;
        t1 << 0.25, -0.4, 0.65, 1.2, -0.8, 0.45;
        twists.push_back(t1);
    }
    {
        Eigen::Matrix<double, 6, 1> t2;
        t2 << 1.3, -1.1, 0.9, -2.5, 1.7, 0.3;
        twists.push_back(t2);
    }
    {
        // Large rotation near pi (||omega|| ~= 3.036 rad) with non-trivial translation.
        Eigen::Matrix<double, 6, 1> t3;
        t3 << 2.1, -1.6, 1.5, 3.2, -2.4, 1.8;
        twists.push_back(t3);
    }

    for (const auto& xi : twists) {
        const Eigen::Isometry3d T = detail::se3_exp_d(xi);
        const Eigen::Matrix<double, 6, 1> recovered = detail::se3_log_d(T);
        EXPECT_TRUE(recovered.isApprox(xi, 1e-9)) << "xi=" << xi.transpose() << " recovered=" << recovered.transpose();
    }

    auto verify_jacobians = [](const Eigen::Isometry3d& Ti, const Eigen::Isometry3d& Tj, const Eigen::Isometry3d& Z) {
        const Eigen::Matrix<double, 6, 1> r = detail::se3_log_d(Z.inverse() * (Ti.inverse() * Tj));
        const Eigen::Matrix<double, 6, 6> Jj_analytic = detail::se3_right_jacobian_inverse_d(r);
        const Eigen::Matrix<double, 6, 6> Ji_analytic = -Jj_analytic * detail::se3_adjoint_d(Tj.inverse() * Ti);

        constexpr double kEps = 1e-6;
        Eigen::Matrix<double, 6, 6> Ji_numeric = Eigen::Matrix<double, 6, 6>::Zero();
        Eigen::Matrix<double, 6, 6> Jj_numeric = Eigen::Matrix<double, 6, 6>::Zero();
        for (int col = 0; col < 6; ++col) {
            Eigen::Matrix<double, 6, 1> d = Eigen::Matrix<double, 6, 1>::Zero();
            d(col) = kEps;

            const Eigen::Isometry3d Ti_plus = Ti * detail::se3_exp_d(d);
            const Eigen::Isometry3d Ti_minus = Ti * detail::se3_exp_d(-d);
            const Eigen::Matrix<double, 6, 1> r_i_plus = detail::se3_log_d(Z.inverse() * (Ti_plus.inverse() * Tj));
            const Eigen::Matrix<double, 6, 1> r_i_minus = detail::se3_log_d(Z.inverse() * (Ti_minus.inverse() * Tj));
            Ji_numeric.col(col) = (r_i_plus - r_i_minus) / (2.0 * kEps);

            const Eigen::Isometry3d Tj_plus = Tj * detail::se3_exp_d(d);
            const Eigen::Isometry3d Tj_minus = Tj * detail::se3_exp_d(-d);
            const Eigen::Matrix<double, 6, 1> r_j_plus = detail::se3_log_d(Z.inverse() * (Ti.inverse() * Tj_plus));
            const Eigen::Matrix<double, 6, 1> r_j_minus = detail::se3_log_d(Z.inverse() * (Ti.inverse() * Tj_minus));
            Jj_numeric.col(col) = (r_j_plus - r_j_minus) / (2.0 * kEps);
        }

        EXPECT_TRUE(Ji_analytic.isApprox(Ji_numeric, 1e-6));
        EXPECT_TRUE(Jj_analytic.isApprox(Jj_numeric, 1e-6));
    };

    // Check analytic right-perturbation Jacobians for both moderate and near-pi residuals.
    verify_jacobians(MakePose(0.2, -0.15, 0.4, 1.5, -0.7, 0.3),
                     MakePose(-0.3, 0.25, -0.1, 3.1, 1.2, -0.5),
                     MakePose(0.05, -0.08, 0.12, 1.4, 1.9, -0.7));
    verify_jacobians(MakePose(0.5, -0.3, 0.2, 2.0, -1.0, 0.5),
                     MakePose(-1.4, 1.1, 1.7, -3.5, 2.2, 1.1),
                     MakePose(0.1, -0.2, 0.15, 0.4, -0.6, 0.2));
}

TEST(PoseGraphSolverTest, InformationFromGicpHessianMatchesQuadraticForm) {
    const Eigen::Isometry3f Z = MakePose(0.15, -0.22, 0.48, 2.3, -1.4, 0.8).cast<float>();

    Eigen::Matrix<float, 6, 6> A = Eigen::Matrix<float, 6, 6>::Zero();
    A << 4.0f, 0.3f, -0.2f, 0.5f, 0.1f, -0.4f,  //
        0.3f, 5.0f, 0.4f, -0.2f, 0.6f, 0.2f,    //
        -0.2f, 0.4f, 6.0f, 0.1f, -0.3f, 0.5f,   //
        0.5f, -0.2f, 0.1f, 8.0f, 0.2f, -0.1f,   //
        0.1f, 0.6f, -0.3f, 0.2f, 9.0f, 0.3f,    //
        -0.4f, 0.2f, 0.5f, -0.1f, 0.3f, 10.0f;
    const Eigen::Matrix<float, 6, 6> H_reg = A.transpose() * A;

    const auto maybe_omega = PoseGraphSolver::information_from_gicp_hessian(H_reg, Z, 0.75);
    ASSERT_TRUE(maybe_omega.has_value());
    const Eigen::Matrix<double, 6, 6>& omega = *maybe_omega;
    EXPECT_TRUE(omega.isApprox(omega.transpose(), 1e-12));

    Eigen::Matrix<double, 6, 1> delta_reg;
    delta_reg << 0.002, -0.003, 0.0015, 0.01, -0.008, 0.004;

    // T_to_from = Z^-1 * Exp(delta_reg)  =>  T_from_to = T_to_from^-1
    const Eigen::Isometry3d Z_d = Z.cast<double>();
    const Eigen::Isometry3d T_to_from = Z_d.inverse() * detail::se3_exp_d(delta_reg);
    const Eigen::Isometry3d T_from_to = T_to_from.inverse();
    const Eigen::Matrix<double, 6, 1> r = detail::se3_log_d(Z_d.inverse() * T_from_to);

    const double quad_reg = 0.75 * 0.5 * (delta_reg.transpose() * H_reg.cast<double>() * delta_reg)(0, 0);
    const double quad_pg = 0.5 * (r.transpose() * omega * r)(0, 0);
    EXPECT_NEAR(quad_reg, quad_pg, 1e-8);

    // Negative eigenvalues must be clipped to zero while preserving PSD property; all-zero / non-finite must reject.
    Eigen::Matrix<float, 6, 6> H_indef = Eigen::Matrix<float, 6, 6>::Zero();
    H_indef(0, 0) = 5.0f;
    H_indef(3, 3) = -1e-4f;
    const auto clipped_omega = PoseGraphSolver::information_from_gicp_hessian(H_indef, Z, 1.0);
    ASSERT_TRUE(clipped_omega.has_value());
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> eig(*clipped_omega);
    EXPECT_GE(eig.eigenvalues().minCoeff(), -1e-12);

    Eigen::Matrix<float, 6, 6> H_zero = Eigen::Matrix<float, 6, 6>::Zero();
    EXPECT_FALSE(PoseGraphSolver::information_from_gicp_hessian(H_zero, Z).has_value());
    H_zero(0, 0) = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FALSE(PoseGraphSolver::information_from_gicp_hessian(H_zero, Z).has_value());

    // Reduced chi-squared calibration checks.
    EXPECT_FALSE(PoseGraphSolver::reduced_chi2_scale(10.0, 2U).has_value());
    EXPECT_FALSE(PoseGraphSolver::reduced_chi2_scale(-1.0, 100U).has_value());
    const auto s2_clamped = PoseGraphSolver::reduced_chi2_scale(5.0, 100U);
    ASSERT_TRUE(s2_clamped.has_value());
    EXPECT_DOUBLE_EQ(*s2_clamped, 1.0);
    // DOF = 3 * 102 - 6 = 300; 2 * 450 / 300 = 3.0.
    const auto s2_scaled = PoseGraphSolver::reduced_chi2_scale(450.0, 102U);
    ASSERT_TRUE(s2_scaled.has_value());
    EXPECT_DOUBLE_EQ(*s2_scaled, 3.0);
}

TEST(PoseGraphSolverTest, OptimizesDrifted3DLoopClosure) {
    constexpr size_t kN = 12U;
    std::vector<Eigen::Isometry3d> gt_poses(kN, Eigen::Isometry3d::Identity());
    for (size_t i = 1; i < kN; ++i) {
        const double angle = 2.0 * EIGEN_PI * static_cast<double>(i) / static_cast<double>(kN);
        const double x = 5.0 * std::cos(angle) - 5.0;
        const double y = 5.0 * std::sin(angle);
        const double z = 0.5 * std::sin(2.0 * angle);
        const Eigen::Isometry3d delta_rot = MakePose(0.05 * std::sin(angle), -0.04 * std::cos(angle), angle, 0.0, 0.0, 0.0);
        gt_poses[i].linear() = delta_rot.linear();
        gt_poses[i].translation() = Eigen::Vector3d(x, y, z);
    }

    const Eigen::Matrix<double, 6, 6> odom_info = PoseGraphSolver::make_diagonal_information(0.02, 0.05);
    const Eigen::Matrix<double, 6, 6> loop_info = PoseGraphSolver::make_diagonal_information(0.005, 0.01);

    std::vector<PoseGraphEdge> edges;
    std::vector<Eigen::Isometry3d> noisy_poses(kN, Eigen::Isometry3d::Identity());
    const Eigen::Isometry3d step_drift = MakePose(0.005, -0.004, 0.012, 0.08, -0.05, 0.03);
    for (size_t i = 0; i + 1 < kN; ++i) {
        PoseGraphEdge e;
        e.from = i;
        e.to = i + 1U;
        e.Z = gt_poses[i].inverse() * gt_poses[i + 1U];
        e.information = odom_info;
        edges.push_back(e);

        noisy_poses[i + 1U] = noisy_poses[i] * e.Z * step_drift;
    }

    // Loop edge closes node kN-1 back to node 0 with exact measurement.
    PoseGraphEdge loop;
    loop.from = kN - 1U;
    loop.to = 0U;
    loop.Z = gt_poses[kN - 1U].inverse() * gt_poses[0U];
    loop.information = loop_info;
    edges.push_back(loop);

    PoseGraphSolver solver;
    const PoseGraphSolverResult res = solver.optimize(noisy_poses, edges, {0U});
    ASSERT_TRUE(res.valid());
    EXPECT_TRUE(res.converged);
    EXPECT_LT(res.final_cost, 1e-8);
    EXPECT_LT(res.final_cost, res.initial_cost);

    for (size_t i = 0; i < kN; ++i) {
        EXPECT_LT((noisy_poses[i].translation() - gt_poses[i].translation()).norm(), 1e-4);
        EXPECT_LT(RotationDistanceRad(noisy_poses[i], gt_poses[i]), 1e-4);
    }
}

TEST(PoseGraphSolverTest, AnisotropicInformationRespectsDegenerateDirections) {
    // Node 0 fixed at Identity. Node 1 has two conflicting measurements with orthogonal degenerate axes:
    // Edge A constrains only X translation (degenerate in Y, Z, and rotations).
    // Edge B constrains only Y translation (degenerate in X, Z, and rotations).
    Eigen::Matrix<double, 6, 6> info_x = Eigen::Matrix<double, 6, 6>::Zero();
    info_x(3, 3) = 1000.0;
    info_x(0, 0) = 100.0;
    info_x(1, 1) = 100.0;
    info_x(2, 2) = 100.0;

    Eigen::Matrix<double, 6, 6> info_y = Eigen::Matrix<double, 6, 6>::Zero();
    info_y(4, 4) = 1000.0;
    info_y(5, 5) = 1000.0;

    PoseGraphEdge ea;
    ea.from = 0U;
    ea.to = 1U;
    ea.Z = MakePose(0.0, 0.0, 0.0, 2.0, 99.0, 0.0);
    ea.information = info_x;

    PoseGraphEdge eb;
    eb.from = 0U;
    eb.to = 1U;
    eb.Z = MakePose(0.0, 0.0, 0.0, -50.0, 3.0, -1.5);
    eb.information = info_y;

    std::vector<Eigen::Isometry3d> poses = {
        Eigen::Isometry3d::Identity(),
        MakePose(0.1, -0.1, 0.1, 0.5, 0.5, 0.5),
    };

    PoseGraphSolver solver;
    const auto res = solver.optimize(poses, {ea, eb}, {0U});
    ASSERT_TRUE(res.valid());
    EXPECT_TRUE(res.converged);
    EXPECT_NEAR(poses[1].translation().x(), 2.0, 1e-4);
    EXPECT_NEAR(poses[1].translation().y(), 3.0, 1e-4);
    EXPECT_NEAR(poses[1].translation().z(), -1.5, 1e-4);
    EXPECT_LT(RotationDistanceRad(poses[1], Eigen::Isometry3d::Identity()), 1e-4);
}

TEST(PoseGraphSolverTest, RobustLossSuppressesOutlierLoopEdge) {
    constexpr size_t kN = 6U;
    std::vector<Eigen::Isometry3d> gt_poses(kN, Eigen::Isometry3d::Identity());
    for (size_t i = 1; i < kN; ++i) {
        gt_poses[i].translation() = Eigen::Vector3d(static_cast<double>(i), 0.0, 0.0);
    }

    const Eigen::Matrix<double, 6, 6> info = PoseGraphSolver::make_diagonal_information(0.02, 0.05);
    std::vector<PoseGraphEdge> edges;
    for (size_t i = 0; i + 1 < kN; ++i) {
        PoseGraphEdge e;
        e.from = i;
        e.to = i + 1U;
        e.Z = gt_poses[i].inverse() * gt_poses[i + 1U];
        e.information = info;
        edges.push_back(e);
    }

    // Gross outlier loop edge with high nominal information.
    PoseGraphEdge outlier;
    outlier.from = 0U;
    outlier.to = kN - 1U;
    outlier.Z = MakePose(0.0, 0.0, 0.0, 10.0, 8.0, 0.0);
    outlier.information = PoseGraphSolver::make_diagonal_information(0.005, 0.01);
    outlier.use_robust_loss = true;
    edges.push_back(outlier);

    auto run_with_loss = [&](PoseGraphRobustLoss loss) {
        PoseGraphSolverParams params;
        params.robust_loss = loss;
        params.robust_scale = 1.0;
        PoseGraphSolver solver(params);
        auto poses = gt_poses;
        const auto res = solver.optimize(poses, edges, {0U});
        EXPECT_TRUE(res.valid());
        return (poses.back().translation() - gt_poses.back().translation()).norm();
    };

    const double err_none = run_with_loss(PoseGraphRobustLoss::NONE);
    const double err_huber = run_with_loss(PoseGraphRobustLoss::HUBER);
    const double err_cauchy = run_with_loss(PoseGraphRobustLoss::CAUCHY);

    EXPECT_LT(err_huber, err_none * 0.5);
    EXPECT_LT(err_cauchy, err_huber * 0.2);
    EXPECT_LT(err_cauchy, 0.1);
}

TEST(PoseGraphSolverTest, ScalesToHundredsOfNodes) {
    constexpr size_t kN = 200U;
    std::vector<Eigen::Isometry3d> gt_poses(kN, Eigen::Isometry3d::Identity());
    for (size_t i = 1; i < kN; ++i) {
        const double angle = 2.0 * EIGEN_PI * static_cast<double>(i) / static_cast<double>(kN);
        gt_poses[i].linear() = MakePose(0.0, 0.0, angle, 0.0, 0.0, 0.0).linear();
        gt_poses[i].translation() = Eigen::Vector3d(20.0 * std::cos(angle) - 20.0, 20.0 * std::sin(angle),
                                                    0.2 * std::sin(4.0 * angle));
    }

    const Eigen::Matrix<double, 6, 6> info = PoseGraphSolver::make_diagonal_information(0.02, 0.05);
    std::vector<PoseGraphEdge> edges;
    edges.reserve(kN);
    std::vector<Eigen::Isometry3d> drifted_poses(kN, Eigen::Isometry3d::Identity());
    const Eigen::Isometry3d drift = MakePose(0.0, 0.0, 0.002, 0.01, -0.005, 0.002);
    for (size_t i = 0; i + 1 < kN; ++i) {
        PoseGraphEdge e;
        e.from = i;
        e.to = i + 1U;
        e.Z = gt_poses[i].inverse() * gt_poses[i + 1U];
        e.information = info;
        edges.push_back(e);
        drifted_poses[i + 1U] = drifted_poses[i] * e.Z * drift;
    }

    PoseGraphEdge loop;
    loop.from = kN - 1U;
    loop.to = 0U;
    loop.Z = gt_poses[kN - 1U].inverse() * gt_poses[0U];
    loop.information = PoseGraphSolver::make_diagonal_information(0.005, 0.01);
    edges.push_back(loop);

    PoseGraphSolver solver;
    const auto res = solver.optimize(drifted_poses, edges, {0U});
    ASSERT_TRUE(res.valid());
    EXPECT_TRUE(res.converged);
    EXPECT_LT(res.final_cost, 1e-6);

    double max_trans_err = 0.0;
    for (size_t i = 0; i < kN; ++i) {
        max_trans_err = std::max(max_trans_err, (drifted_poses[i].translation() - gt_poses[i].translation()).norm());
    }
    EXPECT_LT(max_trans_err, 1e-3);
}

TEST(PoseGraphSolverTest, HandlesEdgeCasesSafely) {
    PoseGraphSolver solver;

    // Empty graph
    std::vector<Eigen::Isometry3d> empty_poses;
    const auto empty_res = solver.optimize(empty_poses, {});
    EXPECT_EQ(empty_res.status, PoseGraphSolverResult::Status::CONVERGED);
    EXPECT_TRUE(empty_res.converged);

    // Single node
    std::vector<Eigen::Isometry3d> single_pose = {MakePose(0.1, 0.2, 0.3, 1.0, 2.0, 3.0)};
    const Eigen::Isometry3d single_before = single_pose[0];
    const auto single_res = solver.optimize(single_pose, {});
    EXPECT_EQ(single_res.status, PoseGraphSolverResult::Status::CONVERGED);
    EXPECT_TRUE(single_pose[0].matrix().isApprox(single_before.matrix()));

    // Out-of-range edge -> INVALID_INPUT and poses untouched
    std::vector<Eigen::Isometry3d> two_poses = {Eigen::Isometry3d::Identity(), MakePose(0.0, 0.0, 0.0, 1.0, 0.0, 0.0)};
    PoseGraphEdge bad_edge;
    bad_edge.from = 0U;
    bad_edge.to = 5U;
    const auto bad_res = solver.optimize(two_poses, {bad_edge});
    EXPECT_EQ(bad_res.status, PoseGraphSolverResult::Status::INVALID_INPUT);
    EXPECT_FALSE(bad_res.valid());
    EXPECT_TRUE(two_poses[1].translation().isApprox(Eigen::Vector3d(1.0, 0.0, 0.0)));

    // Self-loop edge -> INVALID_INPUT
    bad_edge.to = 0U;
    EXPECT_EQ(solver.optimize(two_poses, {bad_edge}).status, PoseGraphSolverResult::Status::INVALID_INPUT);

    // Negative-definite or indefinite information matrix -> INVALID_INPUT and poses untouched
    PoseGraphEdge neg_edge;
    neg_edge.from = 0U;
    neg_edge.to = 1U;
    neg_edge.Z = MakePose(0.0, 0.0, 0.0, 2.0, 0.0, 0.0);
    neg_edge.information = -0.5 * Eigen::Matrix<double, 6, 6>::Identity();
    const auto neg_res = solver.optimize(two_poses, {neg_edge});
    EXPECT_EQ(neg_res.status, PoseGraphSolverResult::Status::INVALID_INPUT);
    EXPECT_FALSE(neg_res.valid());
    EXPECT_TRUE(two_poses[1].translation().isApprox(Eigen::Vector3d(1.0, 0.0, 0.0)));

    PoseGraphEdge indef_edge = neg_edge;
    indef_edge.information = Eigen::Matrix<double, 6, 6>::Identity();
    indef_edge.information(3, 3) = -1e-2;
    const auto indef_res = solver.optimize(two_poses, {indef_edge});
    EXPECT_EQ(indef_res.status, PoseGraphSolverResult::Status::INVALID_INPUT);
    EXPECT_FALSE(indef_res.valid());
    EXPECT_TRUE(two_poses[1].translation().isApprox(Eigen::Vector3d(1.0, 0.0, 0.0)));

    // Large positive eigenvalue (1e9) paired with -0.5 negative eigenvalue must be rejected
    // rather than silently accepted and overriding valid odometry constraints.
    PoseGraphEdge odom_edge;
    odom_edge.from = 0U;
    odom_edge.to = 1U;
    odom_edge.Z = MakePose(0.0, 0.0, 0.0, 1.0, 0.0, 0.0);
    odom_edge.information = PoseGraphSolver::make_diagonal_information(0.02, 0.05);

    PoseGraphEdge ill_scaled_neg_edge;
    ill_scaled_neg_edge.from = 0U;
    ill_scaled_neg_edge.to = 1U;
    ill_scaled_neg_edge.Z = Eigen::Isometry3d::Identity();
    ill_scaled_neg_edge.information = Eigen::Matrix<double, 6, 6>::Zero();
    ill_scaled_neg_edge.information.block<3, 3>(0, 0) = 1e9 * Eigen::Matrix3d::Identity();
    ill_scaled_neg_edge.information(3, 3) = -0.5;
    ill_scaled_neg_edge.information(4, 4) = 100.0;
    ill_scaled_neg_edge.information(5, 5) = 100.0;

    std::vector<Eigen::Isometry3d> repro_poses = {Eigen::Isometry3d::Identity(), Eigen::Isometry3d::Identity()};
    const auto repro_res = solver.optimize(repro_poses, {odom_edge, ill_scaled_neg_edge}, {0U});
    EXPECT_EQ(repro_res.status, PoseGraphSolverResult::Status::INVALID_INPUT);
    EXPECT_FALSE(repro_res.valid());
    EXPECT_TRUE(repro_poses[1].translation().isApprox(Eigen::Vector3d::Zero()));

    // Tiny negative eigenvalue within tolerance (1e6 max eig, -1e-7 min eig) is clipped to zero
    // consistently for both cost and gradient/Hessian so the valid odometry edge moves X to 1 m.
    PoseGraphEdge tiny_neg_edge = ill_scaled_neg_edge;
    tiny_neg_edge.information.block<3, 3>(0, 0) = 1e6 * Eigen::Matrix3d::Identity();
    tiny_neg_edge.information(3, 3) = -1e-7;
    std::vector<Eigen::Isometry3d> clipped_poses = {Eigen::Isometry3d::Identity(), Eigen::Isometry3d::Identity()};
    const auto clipped_res = solver.optimize(clipped_poses, {odom_edge, tiny_neg_edge}, {0U});
    ASSERT_TRUE(clipped_res.valid());
    EXPECT_TRUE(clipped_res.converged);
    EXPECT_NEAR(clipped_poses[1].translation().x(), 1.0, 1e-4);
}

TEST(PoseGraphSolverTest, GravityPriorNumericalJacobianAndCost) {
    using sycl_points::algorithms::graph::PoseGraphGravityPrior;

    const Eigen::Isometry3d pose = MakePose(0.18, -0.12, 0.75, 1.5, -2.0, 0.3);
    const Eigen::Vector3d world_up = Eigen::Vector3d(0.05, -0.03, 1.0).normalized();
    const Eigen::Vector3d body_up_meas = Eigen::Vector3d(-0.08, 0.11, 0.99).normalized();
    const Eigen::Vector3d u_pred = pose.linear().transpose() * world_up;
    const Eigen::Vector3d r = u_pred - body_up_meas;
    const Eigen::Matrix3d J_analytic = detail::skew_d(u_pred);

    constexpr double kEps = 1e-6;
    Eigen::Matrix3d J_numeric = Eigen::Matrix3d::Zero();
    for (int col = 0; col < 3; ++col) {
        Eigen::Matrix<double, 6, 1> d = Eigen::Matrix<double, 6, 1>::Zero();
        d(col) = kEps;
        const Eigen::Isometry3d p_plus = pose * detail::se3_exp_d(d);
        const Eigen::Isometry3d p_minus = pose * detail::se3_exp_d(-d);
        const Eigen::Vector3d r_plus = p_plus.linear().transpose() * world_up - body_up_meas;
        const Eigen::Vector3d r_minus = p_minus.linear().transpose() * world_up - body_up_meas;
        J_numeric.col(col) = (r_plus - r_minus) / (2.0 * kEps);
    }
    EXPECT_TRUE(J_analytic.isApprox(J_numeric, 1e-6));
    EXPECT_GT(r.norm(), 1e-3);

    // Without Huber: optimize a single free node purely by its gravity prior.
    PoseGraphGravityPrior prior;
    prior.node = 1U;
    prior.world_up = world_up;
    prior.body_up_meas = body_up_meas;
    prior.information = 1.0 / (0.02 * 0.02);
    prior.huber_delta_rad = 0.0;

    std::vector<Eigen::Isometry3d> poses = {Eigen::Isometry3d::Identity(), pose};
    PoseGraphSolver solver;
    const auto res_l2 = solver.optimize(poses, {}, {0U}, {prior});
    ASSERT_TRUE(res_l2.valid());
    EXPECT_TRUE(res_l2.converged);
    EXPECT_LT(res_l2.final_cost, 1e-8);
    EXPECT_LT((poses[1].linear().transpose() * world_up - body_up_meas).norm(), 1e-5);

    // With Huber: still converges cleanly to the same minimum.
    prior.huber_delta_rad = 0.05;
    poses[1] = pose;
    const auto res_huber = solver.optimize(poses, {}, {0U}, {prior});
    ASSERT_TRUE(res_huber.valid());
    EXPECT_TRUE(res_huber.converged);
    EXPECT_LT(res_huber.final_cost, 1e-8);
    EXPECT_LT((poses[1].linear().transpose() * world_up - body_up_meas).norm(), 1e-5);
}

TEST(PoseGraphSolverTest, GravityPriorSuppressesTiltDriftInLongChain) {
    using sycl_points::algorithms::graph::PoseGraphGravityPrior;

    constexpr size_t kN = 20U;
    std::vector<Eigen::Isometry3d> gt_poses(kN, Eigen::Isometry3d::Identity());
    for (size_t i = 1; i < kN; ++i) {
        gt_poses[i] = MakePose(0.0, 0.0, 0.08 * static_cast<double>(i), 2.0 * static_cast<double>(i), 0.0, 0.0);
    }

    const Eigen::Matrix<double, 6, 6> odom_info = PoseGraphSolver::make_diagonal_information(0.03, 0.05);
    const Eigen::Isometry3d tilt_drift = MakePose(0.02, -0.025, 0.0, 0.0, 0.0, 0.0);

    std::vector<PoseGraphEdge> edges;
    std::vector<Eigen::Isometry3d> poses_no_grav(kN, Eigen::Isometry3d::Identity());
    std::vector<PoseGraphGravityPrior> priors;
    for (size_t i = 0; i + 1 < kN; ++i) {
        PoseGraphEdge e;
        e.from = i;
        e.to = i + 1U;
        e.Z = gt_poses[i].inverse() * gt_poses[i + 1U] * tilt_drift;
        e.information = odom_info;
        edges.push_back(e);
        poses_no_grav[i + 1U] = poses_no_grav[i] * e.Z;
    }
    for (size_t i = 0; i < kN; ++i) {
        PoseGraphGravityPrior p;
        p.node = i;
        p.world_up = Eigen::Vector3d::UnitZ();
        p.body_up_meas = gt_poses[i].linear().transpose() * Eigen::Vector3d::UnitZ();
        p.information = 1.0 / (0.01 * 0.01);
        p.huber_delta_rad = 0.05;
        priors.push_back(p);
    }

    std::vector<Eigen::Isometry3d> poses_with_grav = poses_no_grav;
    PoseGraphSolver solver;
    const auto res_no_grav = solver.optimize(poses_no_grav, edges, {0U});
    ASSERT_TRUE(res_no_grav.valid());
    const auto res_with_grav = solver.optimize(poses_with_grav, edges, {0U}, priors);
    ASSERT_TRUE(res_with_grav.valid());
    EXPECT_TRUE(res_with_grav.converged);

    auto tilt_error_rad = [](const Eigen::Isometry3d& T) {
        const Eigen::Vector3d z_world = T.linear() * Eigen::Vector3d::UnitZ();
        return std::acos(std::clamp(z_world.dot(Eigen::Vector3d::UnitZ()), -1.0, 1.0));
    };

    double max_tilt_no_grav = 0.0;
    double max_tilt_with_grav = 0.0;
    for (size_t i = 1; i < kN; ++i) {
        max_tilt_no_grav = std::max(max_tilt_no_grav, tilt_error_rad(poses_no_grav[i]));
        max_tilt_with_grav = std::max(max_tilt_with_grav, tilt_error_rad(poses_with_grav[i]));
    }
    EXPECT_GT(max_tilt_no_grav, 0.25);
    EXPECT_LT(max_tilt_with_grav, 0.05);

    // Yaw is not constrained by gravity: verify a pure yaw offset on a free node incurs zero cost change.
    const double yaw_angle = 0.7;
    std::vector<Eigen::Isometry3d> yaw_poses = {
        Eigen::Isometry3d::Identity(),
        MakePose(0.0, 0.0, yaw_angle, 0.0, 0.0, 0.0),
    };
    PoseGraphGravityPrior yaw_prior;
    yaw_prior.node = 1U;
    yaw_prior.world_up = Eigen::Vector3d::UnitZ();
    yaw_prior.body_up_meas = Eigen::Vector3d::UnitZ();
    yaw_prior.information = 100.0;
    const auto yaw_res = solver.optimize(yaw_poses, {}, {0U}, {yaw_prior});
    ASSERT_TRUE(yaw_res.valid());
    EXPECT_NEAR(yaw_res.initial_cost, 0.0, 1e-12);
    EXPECT_NEAR(yaw_res.final_cost, 0.0, 1e-12);
    EXPECT_LT(RotationDistanceRad(yaw_poses[1], MakePose(0.0, 0.0, yaw_angle, 0.0, 0.0, 0.0)), 1e-8);
}

TEST(PoseGraphSolverTest, GravityPriorHuberResistsOutlierAndRejectsInvalidInput) {
    using sycl_points::algorithms::graph::PoseGraphGravityPrior;

    PoseGraphSolver solver;
    std::vector<Eigen::Isometry3d> base_poses = {Eigen::Isometry3d::Identity(), Eigen::Isometry3d::Identity()};

    PoseGraphEdge odom;
    odom.from = 0U;
    odom.to = 1U;
    odom.Z = Eigen::Isometry3d::Identity();
    odom.information = PoseGraphSolver::make_diagonal_information(0.05, 0.05);

    PoseGraphGravityPrior outlier;
    outlier.node = 1U;
    outlier.world_up = Eigen::Vector3d::UnitZ();
    // Large outlier tilt (~60 deg).
    outlier.body_up_meas = MakePose(1.05, 0.0, 0.0, 0.0, 0.0, 0.0).linear().transpose() * Eigen::Vector3d::UnitZ();
    outlier.information = 1.0 / (0.05 * 0.05);

    std::vector<Eigen::Isometry3d> poses_l2 = base_poses;
    outlier.huber_delta_rad = 0.0;
    ASSERT_TRUE(solver.optimize(poses_l2, {odom}, {0U}, {outlier}).valid());

    std::vector<Eigen::Isometry3d> poses_huber = base_poses;
    outlier.huber_delta_rad = 0.05;
    ASSERT_TRUE(solver.optimize(poses_huber, {odom}, {0U}, {outlier}).valid());

    const double err_l2 = RotationDistanceRad(poses_l2[1], Eigen::Isometry3d::Identity());
    const double err_huber = RotationDistanceRad(poses_huber[1], Eigen::Isometry3d::Identity());
    EXPECT_LT(err_huber, err_l2);

    // Invalid inputs must be rejected cleanly with INVALID_INPUT.
    std::vector<Eigen::Isometry3d> invalid_poses = base_poses;
    PoseGraphGravityPrior bad = outlier;
    bad.node = 2U;
    EXPECT_EQ(solver.optimize(invalid_poses, {}, {0U}, {bad}).status, PoseGraphSolverResult::Status::INVALID_INPUT);

    bad = outlier;
    bad.information = 0.0;
    EXPECT_EQ(solver.optimize(invalid_poses, {}, {0U}, {bad}).status, PoseGraphSolverResult::Status::INVALID_INPUT);

    bad = outlier;
    bad.body_up_meas.setZero();
    EXPECT_EQ(solver.optimize(invalid_poses, {}, {0U}, {bad}).status, PoseGraphSolverResult::Status::INVALID_INPUT);

    bad = outlier;
    bad.world_up.x() = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(solver.optimize(invalid_poses, {}, {0U}, {bad}).status, PoseGraphSolverResult::Status::INVALID_INPUT);
}
