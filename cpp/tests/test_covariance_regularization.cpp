#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <array>
#include <cmath>
#include <limits>

#include "sycl_points/algorithms/feature/covariance.hpp"
#include "sycl_points/algorithms/registration/factor.hpp"

namespace {

using sycl_points::Covariance;
using sycl_points::PointType;
namespace cov_kernel = sycl_points::algorithms::covariance::kernel;
namespace reg_kernel = sycl_points::algorithms::registration::kernel;

Covariance make_covariance(const Eigen::Vector3f& eigenvalues, const Eigen::Matrix3f& rotation) {
    Covariance cov = Covariance::Zero();
    cov.block<3, 3>(0, 0) = rotation * eigenvalues.asDiagonal() * rotation.transpose();
    return cov;
}

Eigen::Vector3f sorted_eigenvalues(const Covariance& cov) {
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> solver(cov.block<3, 3>(0, 0));
    return solver.eigenvalues();
}

}  // namespace

TEST(CovarianceRegularization, PlanarCovariancePreservesNormalAndRelaxesTangents) {
    const Eigen::Matrix3f rot =
        Eigen::AngleAxisf(0.45f, Eigen::Vector3f(1.0f, -2.0f, 0.5f).normalized()).toRotationMatrix();
    Covariance cov = make_covariance({1e-4f, 1.0f, 1.0f}, rot);

    constexpr float min_ev = 1e-3f;
    constexpr float max_ev = 20.0f;
    cov_kernel::regularize_covariance_power(cov, min_ev, max_ev);

    const Eigen::Vector3f ev = sorted_eigenvalues(cov);
    const float expected_0 = min_ev * std::exp(std::log(max_ev / min_ev) * 1e-4f * 1e-4f);
    EXPECT_NEAR(ev(0), expected_0, 1e-4f);
    EXPECT_NEAR(ev(1), max_ev, 1e-3f);
    EXPECT_NEAR(ev(2), max_ev, 1e-3f);

    // Verify normal eigenvector is preserved up to sign.
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> solver(cov.block<3, 3>(0, 0));
    EXPECT_NEAR(std::abs(solver.eigenvectors().col(0).dot(rot.col(0))), 1.0f, 1e-4f);
}

TEST(CovarianceRegularization, AnisotropicWallDoesNotLockScanLines) {
    const Eigen::Matrix3f rot =
        Eigen::AngleAxisf(-0.7f, Eigen::Vector3f(0.3f, 1.0f, -0.4f).normalized()).toRotationMatrix();

    constexpr float min_ev = 1e-3f;
    constexpr float max_ev = 20.0f;

    for (const float mid_ev : {1e-4f, 0.02f}) {
        Covariance cov = make_covariance({1e-4f, mid_ev, 1.0f}, rot);
        cov_kernel::regularize_covariance_power(cov, min_ev, max_ev);

        const Eigen::Vector3f ev = sorted_eigenvalues(cov);
        const float expected_0 = min_ev * std::exp(std::log(max_ev / min_ev) * 1e-4f * 1e-4f);
        EXPECT_NEAR(ev(0), expected_0, 1e-4f);
        EXPECT_NEAR(ev(1), max_ev, 1e-3f);
        EXPECT_NEAR(ev(2), max_ev, 1e-3f);
    }
}

TEST(CovarianceRegularization, DoorframeAndCornerRetainStrongNormalConstraint) {
    constexpr float min_ev = 1e-3f;
    constexpr float max_ev = 20.0f;

    for (const float u0 : {0.05f, 0.15f, 0.25f}) {
        Covariance cov = make_covariance({u0, 1.0f, 1.0f}, Eigen::Matrix3f::Identity());
        cov_kernel::regularize_covariance_power(cov, min_ev, max_ev);

        const Eigen::Vector3f ev = sorted_eigenvalues(cov);
        const float expected_0 = min_ev * std::exp(std::log(max_ev / min_ev) * u0 * u0);
        EXPECT_NEAR(ev(0), expected_0, 1e-4f + 5e-3f * expected_0);
        EXPECT_NEAR(ev(1), max_ev, 1e-3f);
        EXPECT_NEAR(ev(2), max_ev, 1e-3f);
    }

    // At u0 = 0.20 (door/corner neighborhood), regularized normal eigenvalue stays < 0.002
    // so normal information stays strong (> 250) instead of collapsing.
    Covariance corner_cov = make_covariance({0.20f, 1.0f, 1.0f}, Eigen::Matrix3f::Identity());
    cov_kernel::regularize_covariance_power(corner_cov, min_ev, max_ev);
    EXPECT_LT(sorted_eigenvalues(corner_cov)(0), 0.002f);
}

TEST(CovarianceRegularization, ScatteredCovarianceDownweightsAllAxes) {
    Covariance cov = make_covariance({1.0f, 1.0f, 1.0f}, Eigen::Matrix3f::Identity());

    constexpr float min_ev = 1e-3f;
    constexpr float max_ev = 20.0f;
    cov_kernel::regularize_covariance_power(cov, min_ev, max_ev);

    const Eigen::Vector3f ev = sorted_eigenvalues(cov);
    EXPECT_NEAR(ev(0), max_ev, 1e-3f);
    EXPECT_NEAR(ev(1), max_ev, 1e-3f);
    EXPECT_NEAR(ev(2), max_ev, 1e-3f);
}

TEST(CovarianceRegularization, SmoothAndMonotonicAcrossRatios) {
    constexpr float min_ev = 1e-3f;
    constexpr float max_ev = 20.0f;
    float prev_ev0 = 0.0f;

    for (int step = 0; step <= 20; ++step) {
        const float u = static_cast<float>(step) / 20.0f;
        Covariance cov = make_covariance({u, 1.0f, 1.0f}, Eigen::Matrix3f::Identity());
        cov_kernel::regularize_covariance_power(cov, min_ev, max_ev);

        const Eigen::Vector3f ev = sorted_eigenvalues(cov);
        const float expected = min_ev * std::exp(std::log(max_ev / min_ev) * u * u);
        EXPECT_NEAR(ev(0), expected, 1e-3f + 1e-2f * expected);
        EXPECT_GE(ev(0), prev_ev0);
        prev_ev0 = ev(0);
    }
}

TEST(CovarianceRegularization, DegenerateZeroAndNaNCovarianceFallbackSafely) {
    constexpr float min_ev = 1e-3f;
    constexpr float max_ev = 20.0f;

    Covariance zero_cov = Covariance::Zero();
    cov_kernel::regularize_covariance_power(zero_cov, min_ev, max_ev);
    EXPECT_TRUE((zero_cov.block<3, 3>(0, 0).allFinite()));
    EXPECT_TRUE((zero_cov.block<3, 3>(0, 0).isApprox(Eigen::Matrix3f::Identity() * max_ev, 1e-5f)));

    Covariance nan_cov = Covariance::Zero();
    nan_cov.block<3, 3>(0, 0).setConstant(std::numeric_limits<float>::quiet_NaN());
    cov_kernel::regularize_covariance_power(nan_cov, min_ev, max_ev);
    EXPECT_TRUE((nan_cov.block<3, 3>(0, 0).allFinite()));
    EXPECT_TRUE((nan_cov.block<3, 3>(0, 0).isApprox(Eigen::Matrix3f::Identity() * max_ev, 1e-5f)));
}

TEST(CovarianceRegularization, GicpLinearizationReducesTangentialDragAndMatchesError) {
    const std::array<sycl::float4, 4> T_identity = {
        sycl::float4(1.0f, 0.0f, 0.0f, 0.0f),
        sycl::float4(0.0f, 1.0f, 0.0f, 0.0f),
        sycl::float4(0.0f, 0.0f, 1.0f, 0.0f),
        sycl::float4(0.0f, 0.0f, 0.0f, 1.0f),
    };

    // Plane with normal along X (small eigenvalue on X, large on Y and Z).
    const Covariance planar_cov = make_covariance({1e-4f, 1.0f, 1.0f}, Eigen::Matrix3f::Identity());
    const PointType source_pt(0.0f, 0.0f, 0.0f, 1.0f);
    const PointType target_pt(0.1f, -0.2f, 0.05f, 1.0f);

    constexpr float min_ev = 1e-3f;
    constexpr float max_ev = 20.0f;

    float residual_norm = 0.0f;
    const auto lin = reg_kernel::linearize_gicp(T_identity, source_pt, planar_cov, target_pt, planar_cov,
                                                residual_norm, min_ev, max_ev);
    const float err = reg_kernel::calculate_gicp_error(T_identity, source_pt, planar_cov, target_pt, planar_cov,
                                                       min_ev, max_ev);

    // At origin with identity T, translation block H(3..5, 3..5) equals Omega = (C_src + C_tgt)^-1.
    // Normal (X) weight ~ 1 / (2 * 1e-3) = 500; tangential (Y, Z) weight ~ 1 / (2 * 20) = 0.025.
    EXPECT_NEAR(lin.H(3, 3), 500.0f, 1.0f);
    EXPECT_NEAR(lin.H(4, 4), 0.025f, 1e-4f);
    EXPECT_NEAR(lin.H(5, 5), 0.025f, 1e-4f);
    EXPECT_NEAR(lin.squared_error, err, 1e-4f);
    EXPECT_NEAR(residual_norm, std::sqrt(err), 1e-4f);

    float residual_norm_50 = 0.0f;
    const auto lin_50 = reg_kernel::linearize_gicp(T_identity, source_pt, planar_cov, target_pt, planar_cov,
                                                   residual_norm_50, min_ev, 50.0f);
    EXPECT_NEAR(lin_50.H(3, 3), 500.0f, 1.0f);
    EXPECT_NEAR(lin_50.H(4, 4), 0.01f, 1e-4f);
    EXPECT_NEAR(lin_50.H(5, 5), 0.01f, 1e-4f);
}
