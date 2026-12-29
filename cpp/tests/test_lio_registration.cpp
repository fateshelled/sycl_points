#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <limits>

#include "sycl_points/algorithms/imu/imu_initial_alignment.hpp"
#include "sycl_points/algorithms/lio/gravity_estimator.hpp"
#include "sycl_points/algorithms/lio/lio_registration.hpp"
#include "sycl_points/pipeline/lidar_inertial_odometry_params.hpp"

namespace lio = sycl_points::algorithms::lio;
namespace imu = sycl_points::imu;
namespace pipeline = sycl_points::pipeline;

static constexpr float kEps = 1e-5f;

TEST(LioRegistration, DirectionalIcpWeightingTypeConversion) {
    EXPECT_EQ(lio::DirectionalIcpWeightingType_from_string("scale"), lio::DirectionalIcpWeightingType::scale);
    EXPECT_EQ(lio::DirectionalIcpWeightingType_from_string("TSVD"), lio::DirectionalIcpWeightingType::tsvd);
    EXPECT_THROW(lio::DirectionalIcpWeightingType_from_string("unknown"), std::runtime_error);
}

TEST(LioRegistration, DirectionalIcpWeightingAttenuatesWeakDirections) {
    lio::LIOLinearizedResult factor;
    factor.inlier = 100;
    factor.H(imu::State::kIdxPos, imu::State::kIdxPos) = 1.0f;
    factor.H(imu::State::kIdxPos + 1, imu::State::kIdxPos + 1) = 20.0f;
    factor.H(imu::State::kIdxRot, imu::State::kIdxRot) = 1.0f;
    factor.b(imu::State::kIdxPos) = 10.0f;
    factor.b(imu::State::kIdxPos + 1) = 20.0f;
    factor.b(imu::State::kIdxRot) = 10.0f;

    // IMU prior supplies 5.0 per inlier along translation x, so the threshold for
    // ratio 1.0 is 500; the ICP eigenvalue of 1.0 (per inlier 0.01) is weak.
    // Rotation has no IMU information and no floor, so the zero threshold keeps it.
    Eigen::Matrix<float, 15, 15> H_imu = Eigen::Matrix<float, 15, 15>::Zero();
    H_imu(imu::State::kIdxPos, imu::State::kIdxPos) = 500.0f;

    lio::DirectionalIcpWeightingParams params;
    params.trans_min_information_ratio = 1.0f;
    params.rot_min_information_ratio = 1.0f;
    params.trans_imu_information_floor_per_inlier = 0.0f;
    params.rot_imu_information_floor_per_inlier = 0.0f;
    params.trans_weak_direction_scale = 0.1f;
    params.rot_weak_direction_scale = 0.25f;

    lio::apply_directional_icp_weighting(factor, H_imu, params);

    // Translation uses the linear information ratio (1 / 500), clamped to the 0.1 floor.
    EXPECT_NEAR(factor.H(imu::State::kIdxPos, imu::State::kIdxPos), 0.1f, kEps);
    EXPECT_NEAR(factor.b(imu::State::kIdxPos), 1.0f, kEps);
    EXPECT_NEAR(factor.H(imu::State::kIdxPos + 1, imu::State::kIdxPos + 1), 20.0f, kEps);
    EXPECT_NEAR(factor.b(imu::State::kIdxPos + 1), 20.0f, kEps);
    EXPECT_NEAR(factor.H(imu::State::kIdxRot, imu::State::kIdxRot), 1.0f, kEps);
    EXPECT_NEAR(factor.b(imu::State::kIdxRot), 10.0f, kEps);
}

TEST(LioRegistration, DirectionalIcpWeightingUsesImuRelativeThreshold) {
    // Identical ICP information, different IMU prior: only the weak-IMU case is
    // attenuated, proving the decision is relative to the IMU information.
    Eigen::Matrix<float, 15, 15> H_imu_strong = Eigen::Matrix<float, 15, 15>::Zero();
    H_imu_strong(imu::State::kIdxPos, imu::State::kIdxPos) = 500.0f;
    Eigen::Matrix<float, 15, 15> H_imu_weak = Eigen::Matrix<float, 15, 15>::Zero();
    H_imu_weak(imu::State::kIdxPos, imu::State::kIdxPos) = 10.0f;

    lio::DirectionalIcpWeightingParams params;
    params.trans_min_information_ratio = 1.0f;
    params.rot_min_information_ratio = 0.0f;
    params.trans_imu_information_floor_per_inlier = 0.0f;
    params.rot_imu_information_floor_per_inlier = 0.0f;
    params.trans_weak_direction_scale = 0.1f;

    const auto weighted = [&](const Eigen::Matrix<float, 15, 15>& H_imu) {
        lio::LIOLinearizedResult factor;
        factor.inlier = 100;
        factor.H(imu::State::kIdxPos, imu::State::kIdxPos) = 100.0f;
        factor.b(imu::State::kIdxPos) = 10.0f;
        lio::apply_directional_icp_weighting(factor, H_imu, params);
        return factor.H(imu::State::kIdxPos, imu::State::kIdxPos);
    };

    // Strong IMU information raises the bar, so the same ICP information is
    // treated as weak; weak IMU information keeps the ICP contribution.
    EXPECT_NEAR(weighted(H_imu_strong), 20.0f, kEps);
    EXPECT_NEAR(weighted(H_imu_weak), 100.0f, kEps);
}

TEST(LioRegistration, DirectionalIcpWeightingFloorBlocksDegeneracyFeedback) {
    // With the measured IMU information collapsed (as it is when the previous
    // frame was degenerate), the per-inlier floor still provides a baseline.
    Eigen::Matrix<float, 15, 15> H_imu = Eigen::Matrix<float, 15, 15>::Zero();
    H_imu(imu::State::kIdxPos, imu::State::kIdxPos) = 0.5f;  // 0.005 per inlier, below the floor

    lio::LIOLinearizedResult factor;
    factor.inlier = 100;
    factor.H(imu::State::kIdxPos, imu::State::kIdxPos) = 100.0f;  // 1.0 per inlier, below 0.5 * 5.0
    factor.b(imu::State::kIdxPos) = 10.0f;

    lio::DirectionalIcpWeightingParams params;
    params.trans_min_information_ratio = 0.5f;
    params.rot_min_information_ratio = 0.0f;
    params.trans_imu_information_floor_per_inlier = 5.0f;
    params.trans_weak_direction_scale = 0.1f;

    lio::apply_directional_icp_weighting(factor, H_imu, params);

    // threshold = 0.5 * (5.0 * 100) = 250; scale = max(0.1, 100 / 250) = 0.4.
    EXPECT_NEAR(factor.H(imu::State::kIdxPos, imu::State::kIdxPos), 40.0f, kEps);
    EXPECT_NEAR(factor.b(imu::State::kIdxPos), 4.0f, kEps);
}

TEST(LioRegistration, DirectionalIcpWeightingVerboseLogsEigenvaluesPerInlier) {
    lio::LIOLinearizedResult factor;
    factor.inlier = 10;
    factor.H(imu::State::kIdxPos, imu::State::kIdxPos) = 10.0f;
    factor.H(imu::State::kIdxPos + 1, imu::State::kIdxPos + 1) = 20.0f;
    factor.H(imu::State::kIdxPos + 2, imu::State::kIdxPos + 2) = 30.0f;
    factor.H(imu::State::kIdxRot, imu::State::kIdxRot) = 40.0f;
    factor.H(imu::State::kIdxRot + 1, imu::State::kIdxRot + 1) = 50.0f;
    factor.H(imu::State::kIdxRot + 2, imu::State::kIdxRot + 2) = 60.0f;
    factor.b(imu::State::kIdxPos) = 7.0f;

    lio::DirectionalIcpWeightingParams params;
    params.verbose = true;
    testing::internal::CaptureStdout();
    lio::apply_directional_icp_weighting(factor, Eigen::Matrix<float, 15, 15>::Zero(), params);
    const std::string output = testing::internal::GetCapturedStdout();

    EXPECT_NE(output.find("[DirectionalIcpWeighting] translation eigenvalues/inlier:"), std::string::npos);
    EXPECT_NE(output.find("[DirectionalIcpWeighting] rotation eigenvalues/inlier:"), std::string::npos);
    EXPECT_NE(output.find("[DirectionalIcpWeighting] translation b/inlier:"), std::string::npos);
    EXPECT_NE(output.find("1 2 3"), std::string::npos);
    EXPECT_NE(output.find("4 5 6"), std::string::npos);
    EXPECT_NE(output.find("0.7"), std::string::npos);
}

TEST(LioRegistration, DirectionalIcpWeightingPreservesCoupledFactorStructure) {
    lio::LIOLinearizedResult factor;
    factor.inlier = 100;
    factor.H(imu::State::kIdxPos, imu::State::kIdxPos) = 1.0f;
    factor.H(imu::State::kIdxRot, imu::State::kIdxRot) = 1.0f;
    factor.H(imu::State::kIdxPos, imu::State::kIdxRot) = 0.5f;
    factor.H(imu::State::kIdxRot, imu::State::kIdxPos) = 0.5f;

    Eigen::Matrix<float, 15, 15> H_imu = Eigen::Matrix<float, 15, 15>::Zero();
    H_imu(imu::State::kIdxPos, imu::State::kIdxPos) = 500.0f;
    H_imu(imu::State::kIdxRot, imu::State::kIdxRot) = 500.0f;

    lio::DirectionalIcpWeightingParams params;
    params.trans_min_information_ratio = 1.0f;
    params.rot_min_information_ratio = 1.0f;
    params.trans_imu_information_floor_per_inlier = 0.0f;
    params.rot_imu_information_floor_per_inlier = 0.0f;
    params.trans_weak_direction_scale = 0.1f;
    params.rot_weak_direction_scale = 0.4f;

    lio::apply_directional_icp_weighting(factor, H_imu, params);

    EXPECT_NEAR(factor.H(imu::State::kIdxPos, imu::State::kIdxPos), 0.1f, kEps);
    EXPECT_NEAR(factor.H(imu::State::kIdxRot, imu::State::kIdxRot), 0.4f, kEps);
    EXPECT_NEAR(factor.H(imu::State::kIdxPos, imu::State::kIdxRot), 0.1f, kEps);
    EXPECT_NEAR(factor.H(imu::State::kIdxRot, imu::State::kIdxPos), 0.1f, kEps);
    const Eigen::Matrix<float, 6, 6> H_pose = factor.H.block<6, 6>(0, 0);
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<float, 6, 6>> solver(H_pose);
    EXPECT_TRUE(H_pose.isApprox(H_pose.transpose(), kEps));
    ASSERT_EQ(solver.info(), Eigen::Success);
    EXPECT_GE(solver.eigenvalues().minCoeff(), -kEps);
}

TEST(LioRegistration, ConstantVelocityPriorAnchorsOnlyDegenerateAxis) {
    // ICP position information is strong on x/z and weak on y (ratio 0.002 < 0.05).
    Eigen::Matrix3f icp_position_H = Eigen::Matrix3f::Zero();
    icp_position_H(0, 0) = 1000.0f;
    icp_position_H(1, 1) = 2.0f;
    icp_position_H(2, 2) = 1000.0f;

    lio::LIOLinearizedResult lio;
    const Eigen::Vector3f operating_velocity(1.0f, 2.0f, 0.0f);
    const Eigen::Vector3f anchor_velocity(1.0f, 0.0f, 0.0f);

    lio::ConstantVelocityPriorParams params;
    params.enable = true;
    params.min_eigenvalue_ratio = 0.05f;
    params.min_information_per_inlier = 0.5f;
    params.degenerate_velocity_sigma = 0.1f;  // information 100, absolute
    params.observable_velocity_sigma = 0.0f;

    const lio::ConstantVelocityPrior prior =
        lio::add_constant_velocity_prior(lio, icp_position_H, operating_velocity, anchor_velocity, 100, params);

    EXPECT_TRUE(prior.active);
    // Only the y axis is anchored: information 1 / 0.1^2 = 100.
    EXPECT_NEAR(lio.H(imu::State::kIdxVel, imu::State::kIdxVel), 0.0f, kEps);
    EXPECT_NEAR(lio.H(imu::State::kIdxVel + 1, imu::State::kIdxVel + 1), 100.0f, kEps);
    EXPECT_NEAR(lio.H(imu::State::kIdxVel + 2, imu::State::kIdxVel + 2), 0.0f, kEps);
    // Gradient uses r = v_op - v_anchor, so only the y component is non-zero.
    // Tolerance accounts for eigenvector rotation in single precision.
    EXPECT_NEAR(lio.b(imu::State::kIdxVel + 1), 100.0f * 2.0f, 1e-3f);

    const imu::State at_anchor = [&] {
        imu::State s;
        s.velocity = anchor_velocity;
        return s;
    }();
    const imu::State at_operating = [&] {
        imu::State s;
        s.velocity = operating_velocity;
        return s;
    }();
    EXPECT_NEAR(prior.cost(at_anchor), 0.0f, kEps);
    EXPECT_GT(prior.cost(at_operating), 0.0f);
}

TEST(LioRegistration, ConstantVelocityPriorDisabledLeavesVelocityUntouched) {
    Eigen::Matrix3f icp_position_H = Eigen::Matrix3f::Zero();
    icp_position_H(0, 0) = 1000.0f;
    icp_position_H(1, 1) = 2.0f;

    lio::LIOLinearizedResult lio;
    lio::ConstantVelocityPriorParams params;
    params.enable = false;

    const lio::ConstantVelocityPrior prior = lio::add_constant_velocity_prior(
        lio, icp_position_H, Eigen::Vector3f(1.0f, 2.0f, 0.0f), Eigen::Vector3f::Zero(), 100, params);

    EXPECT_FALSE(prior.active);
    EXPECT_TRUE(lio.H.isZero());
    EXPECT_TRUE(lio.b.isZero());
}

TEST(LioRegistration, ConstantVelocityPriorObservableInformationAppliesEverywhere) {
    Eigen::Matrix3f icp_position_H = Eigen::Matrix3f::Identity();
    lio::LIOLinearizedResult lio;

    lio::ConstantVelocityPriorParams params;
    params.enable = true;
    params.min_eigenvalue_ratio = 0.05f;
    params.degenerate_velocity_sigma = 0.1f;
    params.observable_velocity_sigma = 1.0f;  // information 1, absolute

    const lio::ConstantVelocityPrior prior = lio::add_constant_velocity_prior(
        lio, icp_position_H, Eigen::Vector3f::Zero(), Eigen::Vector3f::Zero(), 100, params);

    EXPECT_TRUE(prior.active);
    EXPECT_NEAR(lio.H(imu::State::kIdxVel, imu::State::kIdxVel), 1.0f, kEps);
    EXPECT_NEAR(lio.H(imu::State::kIdxVel + 1, imu::State::kIdxVel + 1), 1.0f, kEps);
    EXPECT_NEAR(lio.H(imu::State::kIdxVel + 2, imu::State::kIdxVel + 2), 1.0f, kEps);
}

TEST(LioRegistration, ConstantVelocityPriorAbsoluteGateSkipsWellConditionedFrame) {
    // z is relatively weak (40 < 0.05 * 1000 = 50) but still strong in absolute
    // terms (40 > 0.5 * 50 = 25), so the frame is well-conditioned and must not be
    // anchored.  The ratio gate alone would fire here.
    Eigen::Matrix3f icp_position_H = Eigen::Matrix3f::Zero();
    icp_position_H(0, 0) = 1000.0f;
    icp_position_H(1, 1) = 800.0f;
    icp_position_H(2, 2) = 40.0f;

    lio::LIOLinearizedResult lio;
    lio::ConstantVelocityPriorParams params;
    params.enable = true;
    params.min_eigenvalue_ratio = 0.05f;
    params.min_information_per_inlier = 0.5f;
    params.degenerate_velocity_sigma = 0.1f;
    params.observable_velocity_sigma = 0.0f;

    const lio::ConstantVelocityPrior prior = lio::add_constant_velocity_prior(
        lio, icp_position_H, Eigen::Vector3f::Zero(), Eigen::Vector3f::Zero(), 50, params);

    EXPECT_FALSE(prior.active);
    EXPECT_TRUE(lio.H.isZero());
}

TEST(LioRegistration, ConstantVelocityPriorAbsoluteGateStillCatchesCorridorAxis) {
    // z is relatively weak (20 < 0.05 * 1000 = 50) and also absolutely weak
    // (20 < 0.5 * 50 = 25), so the corridor axis is anchored.
    Eigen::Matrix3f icp_position_H = Eigen::Matrix3f::Zero();
    icp_position_H(0, 0) = 1000.0f;
    icp_position_H(1, 1) = 800.0f;
    icp_position_H(2, 2) = 20.0f;  // 0.4 per inlier at 50 inliers, below 0.5

    lio::LIOLinearizedResult lio;
    lio::ConstantVelocityPriorParams params;
    params.enable = true;
    params.min_eigenvalue_ratio = 0.05f;
    params.min_information_per_inlier = 0.5f;
    params.degenerate_velocity_sigma = 0.1f;
    params.observable_velocity_sigma = 0.0f;

    const lio::ConstantVelocityPrior prior = lio::add_constant_velocity_prior(
        lio, icp_position_H, Eigen::Vector3f::Zero(), Eigen::Vector3f::Zero(), 50, params);

    EXPECT_TRUE(prior.active);
    EXPECT_NEAR(lio.H(imu::State::kIdxVel + 2, imu::State::kIdxVel + 2), 100.0f, kEps);
}

TEST(LioRegistration, TsvdRemovesOnlyWeakIcpDirections) {
    lio::LIOLinearizedResult factor;
    factor.inlier = 100;
    factor.H(imu::State::kIdxPos, imu::State::kIdxPos) = 1.0f;
    factor.H(imu::State::kIdxPos + 1, imu::State::kIdxPos + 1) = 20.0f;
    factor.H(imu::State::kIdxRot, imu::State::kIdxRot) = 2.0f;
    factor.H(imu::State::kIdxRot + 1, imu::State::kIdxRot + 1) = 30.0f;
    factor.H(imu::State::kIdxPos, imu::State::kIdxRot) = 0.5f;
    factor.H(imu::State::kIdxRot, imu::State::kIdxPos) = 0.5f;
    factor.b(imu::State::kIdxPos) = 10.0f;
    factor.b(imu::State::kIdxPos + 1) = 20.0f;
    factor.b(imu::State::kIdxRot) = 5.0f;
    factor.b(imu::State::kIdxRot + 1) = 30.0f;

    // ratio 0.01 with IMU information 500 gives the same threshold of 5 as the
    // old absolute per-inlier value, so axis 0 is weak and axis 1 is strong.
    Eigen::Matrix<float, 15, 15> H_imu = Eigen::Matrix<float, 15, 15>::Zero();
    H_imu(imu::State::kIdxPos, imu::State::kIdxPos) = 500.0f;
    H_imu(imu::State::kIdxRot, imu::State::kIdxRot) = 500.0f;

    lio::DirectionalIcpWeightingParams params;
    params.type = lio::DirectionalIcpWeightingType::tsvd;
    params.trans_min_information_ratio = 0.01f;
    params.rot_min_information_ratio = 0.01f;
    params.trans_imu_information_floor_per_inlier = 0.0f;
    params.rot_imu_information_floor_per_inlier = 0.0f;

    lio::apply_directional_icp_weighting(factor, H_imu, params);

    EXPECT_NEAR(factor.H(imu::State::kIdxPos, imu::State::kIdxPos), 0.0f, kEps);
    EXPECT_NEAR(factor.H(imu::State::kIdxRot, imu::State::kIdxRot), 0.0f, kEps);
    EXPECT_NEAR(factor.H(imu::State::kIdxPos, imu::State::kIdxRot), 0.0f, kEps);
    EXPECT_NEAR(factor.b(imu::State::kIdxPos), 0.0f, kEps);
    EXPECT_NEAR(factor.b(imu::State::kIdxRot), 0.0f, kEps);
    EXPECT_NEAR(factor.H(imu::State::kIdxPos + 1, imu::State::kIdxPos + 1), 20.0f, kEps);
    EXPECT_NEAR(factor.H(imu::State::kIdxRot + 1, imu::State::kIdxRot + 1), 30.0f, kEps);
    EXPECT_NEAR(factor.b(imu::State::kIdxPos + 1), 20.0f, kEps);
    EXPECT_NEAR(factor.b(imu::State::kIdxRot + 1), 30.0f, kEps);
}

TEST(LioRegistration, TsvdLeavesImuPriorInTruncatedDirection) {
    lio::LIOLinearizedResult icp_factor;
    icp_factor.inlier = 10;
    icp_factor.H(imu::State::kIdxPos, imu::State::kIdxPos) = 1.0f;
    icp_factor.H(imu::State::kIdxPos + 1, imu::State::kIdxPos + 1) = 20.0f;
    icp_factor.b(imu::State::kIdxPos) = 3.0f;
    icp_factor.b(imu::State::kIdxPos + 1) = 4.0f;

    // ICP x information 1.0 with IMU information 0.2 and ratio 10 -> threshold 2.0,
    // so x is weak (removed) while y at 20.0 stays.
    Eigen::Matrix<float, 15, 15> H_prior = Eigen::Matrix<float, 15, 15>::Zero();
    H_prior(imu::State::kIdxPos, imu::State::kIdxPos) = 0.2f;

    lio::DirectionalIcpWeightingParams params;
    params.type = lio::DirectionalIcpWeightingType::tsvd;
    params.trans_min_information_ratio = 10.0f;
    params.rot_min_information_ratio = 0.0f;
    params.trans_imu_information_floor_per_inlier = 0.0f;
    params.rot_imu_information_floor_per_inlier = 0.0f;
    lio::apply_directional_icp_weighting(icp_factor, H_prior, params);

    Eigen::Matrix<float, 15, 15> H_imu = Eigen::Matrix<float, 15, 15>::Identity() * 2.0f;
    Eigen::Matrix<float, 15, 1> b_imu = Eigen::Matrix<float, 15, 1>::Ones();
    lio::add_imu_factor(icp_factor, H_imu, b_imu);

    EXPECT_NEAR(icp_factor.H(imu::State::kIdxPos, imu::State::kIdxPos), 2.0f, kEps);
    EXPECT_NEAR(icp_factor.b(imu::State::kIdxPos), 1.0f, kEps);
    EXPECT_NEAR(icp_factor.H(imu::State::kIdxPos + 1, imu::State::kIdxPos + 1), 22.0f, kEps);
    EXPECT_NEAR(icp_factor.b(imu::State::kIdxPos + 1), 5.0f, kEps);
}

TEST(LioRegistration, DirectionalIcpWeightingCeilingBlocksOverConfidentImu) {
    // The measured IMU information is far above the ceiling, and the ceiling sets
    // the weak threshold: x (1) is attenuated, y (5000) is kept.  Perpendicular to
    // H_imu (y) the baseline falls back to the floor.
    lio::LIOLinearizedResult factor;
    factor.inlier = 100;
    factor.H(imu::State::kIdxPos, imu::State::kIdxPos) = 1.0f;            // weak
    factor.H(imu::State::kIdxPos + 1, imu::State::kIdxPos + 1) = 5000.0f;  // observable
    factor.b(imu::State::kIdxPos) = 1.0f;

    Eigen::Matrix<float, 15, 15> H_imu = Eigen::Matrix<float, 15, 15>::Zero();
    H_imu(imu::State::kIdxPos, imu::State::kIdxPos) = 1.0e6f;

    lio::DirectionalIcpWeightingParams params;
    params.trans_min_information_ratio = 1.0f;
    params.rot_min_information_ratio = 0.0f;
    params.trans_imu_information_floor_per_inlier = 5.0f;
    params.trans_max_imu_information_per_inlier = 20.0f;
    params.rot_imu_information_floor_per_inlier = 0.0f;
    params.rot_max_imu_information_per_inlier = 0.0f;
    params.trans_weak_direction_scale = 0.1f;

    lio::apply_directional_icp_weighting(factor, H_imu, params);

    // x: threshold = 1.0 * clamp(1e6, 500, 2000) = 2000, scale = max(0.1, 1 / 2000) = 0.1.
    EXPECT_NEAR(factor.H(imu::State::kIdxPos, imu::State::kIdxPos), 0.1f, kEps);
    EXPECT_NEAR(factor.b(imu::State::kIdxPos), 0.1f, kEps);
    // y: threshold = 1.0 * clamp(0, 500, 2000) = 500, 5000 > 500 keeps scale 1.
    EXPECT_NEAR(factor.H(imu::State::kIdxPos + 1, imu::State::kIdxPos + 1), 5000.0f, kEps);
    EXPECT_NEAR(factor.b(imu::State::kIdxPos + 1), 0.0f, kEps);
}

TEST(LioRegistration, DirectionalIcpWeightingZeroCeilingKeepsFlooredBaseline) {
    // ceiling <= 0 disables the cap: the baseline is the floored IMU information,
    // so the huge x information raises the x threshold far above its eigenvalue,
    // while y falls back to the floor baseline and is kept.
    lio::LIOLinearizedResult factor;
    factor.inlier = 100;
    factor.H(imu::State::kIdxPos, imu::State::kIdxPos) = 1.0f;
    factor.H(imu::State::kIdxPos + 1, imu::State::kIdxPos + 1) = 5000.0f;
    factor.b(imu::State::kIdxPos) = 1.0f;

    Eigen::Matrix<float, 15, 15> H_imu = Eigen::Matrix<float, 15, 15>::Zero();
    H_imu(imu::State::kIdxPos, imu::State::kIdxPos) = 1.0e6f;

    lio::DirectionalIcpWeightingParams params;
    params.trans_min_information_ratio = 1.0f;
    params.rot_min_information_ratio = 0.0f;
    params.trans_imu_information_floor_per_inlier = 5.0f;
    params.trans_max_imu_information_per_inlier = 0.0f;
    params.trans_weak_direction_scale = 0.1f;

    lio::apply_directional_icp_weighting(factor, H_imu, params);

    // x: threshold 1e6, scale 0.1; y: threshold 500, 5000 > 500 stays.
    EXPECT_NEAR(factor.H(imu::State::kIdxPos, imu::State::kIdxPos), 0.1f, kEps);
    EXPECT_NEAR(factor.H(imu::State::kIdxPos + 1, imu::State::kIdxPos + 1), 5000.0f, kEps);
}

TEST(LioRegistration, PreintegrationCovarianceFloorsBoundEachDiagonalBlock) {
    Eigen::Matrix<float, 15, 15> covariance = Eigen::Matrix<float, 15, 15>::Zero();

    lio::apply_preintegration_covariance_floors(covariance, 0.2f, 0.3f, 0.4f);

    EXPECT_NEAR(covariance(imu::State::kIdxPos, imu::State::kIdxPos), 0.04f, kEps);
    EXPECT_NEAR(covariance(imu::State::kIdxPos + 1, imu::State::kIdxPos + 1), 0.04f, kEps);
    EXPECT_NEAR(covariance(imu::State::kIdxPos + 2, imu::State::kIdxPos + 2), 0.04f, kEps);
    EXPECT_NEAR(covariance(imu::State::kIdxVel, imu::State::kIdxVel), 0.09f, kEps);
    EXPECT_NEAR(covariance(imu::State::kIdxRot, imu::State::kIdxRot), 0.16f, kEps);
    EXPECT_NEAR(covariance(imu::State::kIdxRot + 1, imu::State::kIdxRot + 1), 0.16f, kEps);
    EXPECT_NEAR(covariance(imu::State::kIdxRot + 2, imu::State::kIdxRot + 2), 0.16f, kEps);
    EXPECT_NEAR(covariance(imu::State::kIdxAccBias, imu::State::kIdxAccBias), 0.0f, kEps);
}

TEST(LioRegistration, PreintegrationCovarianceFloorsKeepLargerCovariance) {
    Eigen::Matrix<float, 15, 15> covariance = Eigen::Matrix<float, 15, 15>::Zero();
    covariance.block<3, 3>(imu::State::kIdxPos, imu::State::kIdxPos) =
        0.25f * Eigen::Matrix3f::Identity();  // > 0.2^2

    lio::apply_preintegration_covariance_floors(covariance, 0.2f, 0.3f, 0.4f);

    EXPECT_NEAR(covariance(imu::State::kIdxPos, imu::State::kIdxPos), 0.29f, kEps);
    EXPECT_NEAR(covariance(imu::State::kIdxVel, imu::State::kIdxVel), 0.09f, kEps);
}

TEST(LioRegistration, PreintegrationResetDefaultsBoundPositionInformation) {
    // P_pred[p,p] >= fd_position_sigma^2 even when P_post is a perfect diagonal,
    // so the default floors keep H_imu[p,p] finite (~1e4 at 0.01 m).
    const pipeline::lidar_inertial_odometry::Parameters::LIO::PreintegrationReset reset;

    Eigen::Matrix<float, 15, 15> covariance = Eigen::Matrix<float, 15, 15>::Zero();
    lio::apply_preintegration_covariance_floors(covariance, reset.fd_position_sigma, reset.fd_velocity_sigma,
                                                reset.icp_rotation_sigma);

    EXPECT_NEAR(covariance(imu::State::kIdxPos, imu::State::kIdxPos), 1.0e-4f, 1e-9f);
    EXPECT_NEAR(covariance(imu::State::kIdxVel, imu::State::kIdxVel), 1.0e-2f, 1e-7f);
    EXPECT_NEAR(covariance(imu::State::kIdxRot, imu::State::kIdxRot), 1.0e-4f, 1e-9f);
}

TEST(LioRegistration, FixedBiasIsRemovedFromCoupledSolve) {
    Eigen::Matrix<float, 15, 15> H = Eigen::Matrix<float, 15, 15>::Identity();
    Eigen::Matrix<float, 15, 1> b = Eigen::Matrix<float, 15, 1>::Zero();
    H(imu::State::kIdxPos, imu::State::kIdxAccBias) = 0.5f;
    H(imu::State::kIdxAccBias, imu::State::kIdxPos) = 0.5f;
    b(imu::State::kIdxPos) = 1.0f;
    b(imu::State::kIdxAccBias) = 10.0f;

    Eigen::Matrix<float, 15, 1> delta;
    ASSERT_TRUE(lio::solve_ldlt(H, b, delta, nullptr, {false, true}));
    EXPECT_NEAR(delta(imu::State::kIdxPos), -1.0f, kEps);
    EXPECT_TRUE(delta.segment<3>(imu::State::kIdxAccBias).isZero(kEps));
}

TEST(LioRegistration, BiasMasksAreIndependent) {
    const Eigen::Matrix<float, 15, 15> H = Eigen::Matrix<float, 15, 15>::Identity();
    Eigen::Matrix<float, 15, 1> b = Eigen::Matrix<float, 15, 1>::Ones();
    Eigen::Matrix<float, 15, 1> delta;

    ASSERT_TRUE(lio::solve_ldlt(H, b, delta, nullptr, {true, false}));
    EXPECT_FALSE(delta.segment<3>(imu::State::kIdxAccBias).isZero(kEps));
    EXPECT_TRUE(delta.segment<3>(imu::State::kIdxGyrBias).isZero(kEps));
}

TEST(LioRegistration, SolveRejectsNonFiniteSystem) {
    Eigen::Matrix<float, 15, 15> H = Eigen::Matrix<float, 15, 15>::Identity();
    Eigen::Matrix<float, 15, 1> b = Eigen::Matrix<float, 15, 1>::Zero();
    H(0, 0) = std::numeric_limits<float>::quiet_NaN();
    Eigen::Matrix<float, 15, 1> delta = Eigen::Matrix<float, 15, 1>::Ones();
    EXPECT_FALSE(lio::solve_ldlt(H, b, delta));
    EXPECT_TRUE(delta.isZero());
}

TEST(LioRegistration, StatusSeparatesNoProgressFromInvalidResults) {
    lio::LIORegistrationResult result;
    result.status = lio::LIORegistrationStatus::no_progress;
    EXPECT_TRUE(result.valid());
    result.status = lio::LIORegistrationStatus::numeric_failure;
    EXPECT_FALSE(result.valid());
    result.status = lio::LIORegistrationStatus::invalid_imu;
    EXPECT_FALSE(result.valid());
}

TEST(LioRegistration, GravityPriorReducesPitchAndLeavesYawUnconstrained) {
    const Eigen::Matrix3f R_tilted =
        Eigen::AngleAxisf(0.1f, Eigen::Vector3f::UnitY()).toRotationMatrix();

    lio::GravityMeasurement meas;
    meas.valid = true;
    meas.gravity_up_imu = Eigen::Vector3f(0.0f, 0.0f, 9.80665f);
    meas.gravity_world = Eigen::Vector3f(0.0f, 0.0f, -9.80665f);
    meas.R_lidar_imu = Eigen::Matrix3f::Identity();

    // Test both pure quadratic (huber_delta_rad <= 0) and active Huber weighting.
    for (const float huber_delta : {0.0f, 0.03f}) {
        lio::GravityPriorParams params;
        params.enable = true;
        params.sigma_rad = 0.05f;
        params.huber_delta_rad = huber_delta;

        lio::LIOLinearizedResult factor;
        const lio::GravityPrior prior = lio::add_gravity_prior(factor, R_tilted, meas, params);
        ASSERT_TRUE(prior.active);

        // Yaw (Z-axis in body frame / world-up) must remain unconstrained.
        const Eigen::Vector3f u_lidar = R_tilted.transpose() * prior.world_up;
        EXPECT_NEAR(u_lidar.dot(prior.H_rot * u_lidar), 0.0f, 1e-4f);
        EXPECT_NEAR(u_lidar.dot(factor.b.segment<3>(imu::State::kIdxRot)), 0.0f, 1e-4f);

        // Numerical gradient check against cost(retract(state, dphi)).
        imu::State state;
        state.rotation = R_tilted;
        const float base_cost = prior.cost(state);
        constexpr float kDelta = 1e-3f;
        for (int axis = 0; axis < 3; ++axis) {
            Eigen::Matrix<float, 15, 1> eps = Eigen::Matrix<float, 15, 1>::Zero();
            eps(imu::State::kIdxRot + axis) = kDelta;
            const float cost_plus = prior.cost(lio::retract(state, eps));
            const float cost_minus = prior.cost(lio::retract(state, -eps));
            const float numerical_grad = (cost_plus - cost_minus) / (2.0f * kDelta);
            EXPECT_NEAR(factor.b(imu::State::kIdxRot + axis), numerical_grad, 1e-1f);
        }

        // Damped solve must reduce tilt residual and cost.
        Eigen::Matrix<float, 15, 15> H = factor.H + 1e-2f * Eigen::Matrix<float, 15, 15>::Identity();
        Eigen::Matrix<float, 15, 1> delta;
        ASSERT_TRUE(lio::solve_ldlt(H, factor.b, delta));
        const imu::State updated = lio::retract(state, delta);
        EXPECT_LT(prior.cost(updated), base_cost * 0.25f);
    }
}

TEST(LioRegistration, GravityPriorRespectsExtrinsicRotation) {
    // Non-identity extrinsic: IMU rotated 90 deg around Z and 90 deg around X relative to LiDAR.
    const Eigen::Matrix3f R_lidar_imu =
        (Eigen::AngleAxisf(0.5f * std::numbers::pi_v<float>, Eigen::Vector3f::UnitZ()) *
         Eigen::AngleAxisf(0.5f * std::numbers::pi_v<float>, Eigen::Vector3f::UnitX()))
            .toRotationMatrix();
    const Eigen::Vector3f gravity_world(0.0f, 0.0f, -9.80665f);
    // True LiDAR pose has arbitrary yaw and zero roll/pitch.
    const Eigen::Matrix3f R_world_lidar_true =
        Eigen::AngleAxisf(0.7f, Eigen::Vector3f::UnitZ()).toRotationMatrix();
    // Measured specific force in IMU body frame when upright.
    const Eigen::Vector3f accel_imu_true = R_lidar_imu.transpose() * (R_world_lidar_true.transpose() * (-gravity_world));

    lio::GravityMeasurement meas;
    meas.valid = true;
    meas.gravity_up_imu = accel_imu_true;
    meas.gravity_world = gravity_world;
    meas.R_lidar_imu = R_lidar_imu;

    lio::GravityPriorParams params;
    params.enable = true;
    params.sigma_rad = 0.05f;
    params.huber_delta_rad = 0.0f;

    // Zero cost at true orientation.
    lio::LIOLinearizedResult factor_true;
    const lio::GravityPrior prior_true = lio::add_gravity_prior(factor_true, R_world_lidar_true, meas, params);
    ASSERT_TRUE(prior_true.active);
    imu::State state_true;
    state_true.rotation = R_world_lidar_true;
    EXPECT_NEAR(prior_true.cost(state_true), 0.0f, 1e-6f);

    // Tilted orientation is pulled back toward zero cost.
    const Eigen::Matrix3f R_tilted =
        R_world_lidar_true * Eigen::AngleAxisf(0.12f, Eigen::Vector3f::UnitX()).toRotationMatrix();
    lio::LIOLinearizedResult factor_tilted;
    const lio::GravityPrior prior_tilted = lio::add_gravity_prior(factor_tilted, R_tilted, meas, params);
    ASSERT_TRUE(prior_tilted.active);

    imu::State state_tilted;
    state_tilted.rotation = R_tilted;
    Eigen::Matrix<float, 15, 15> H = factor_tilted.H + 1e-2f * Eigen::Matrix<float, 15, 15>::Identity();
    Eigen::Matrix<float, 15, 1> delta;
    ASSERT_TRUE(lio::solve_ldlt(H, factor_tilted.b, delta));
    EXPECT_LT(prior_tilted.cost(lio::retract(state_tilted, delta)), prior_tilted.cost(state_tilted) * 0.05f);
}

TEST(LioRegistration, GravityPriorNormGateAndAdaptiveWeighting) {
    lio::GravityMeasurement base_meas;
    base_meas.valid = true;
    base_meas.gravity_up_imu = Eigen::Vector3f(0.0f, 0.0f, 9.80665f);
    base_meas.gravity_world = Eigen::Vector3f(0.0f, 0.0f, -9.80665f);

    lio::GravityPriorParams params;
    params.enable = true;
    params.sigma_rad = 0.03f;
    params.max_accel_norm_error = 1.0f;
    params.huber_delta_rad = 0.05f;

    const Eigen::Matrix3f R_small_tilt =
        Eigen::AngleAxisf(0.02f, Eigen::Vector3f::UnitY()).toRotationMatrix();
    const Eigen::Matrix3f R_large_tilt =
        Eigen::AngleAxisf(0.25f, Eigen::Vector3f::UnitY()).toRotationMatrix();

    // Nominal norm error == 0 -> active with base information.
    lio::LIOLinearizedResult factor_nominal;
    const lio::GravityPrior prior_nominal = lio::add_gravity_prior(factor_nominal, R_small_tilt, base_meas, params);
    ASSERT_TRUE(prior_nominal.active);

    // Moderate norm error (< max_accel_norm_error) -> active, but adaptive variance lowers information.
    auto meas_moderate = base_meas;
    meas_moderate.gravity_up_imu = Eigen::Vector3f(0.0f, 0.0f, 9.80665f + 0.6f);
    lio::LIOLinearizedResult factor_moderate;
    const lio::GravityPrior prior_moderate =
        lio::add_gravity_prior(factor_moderate, R_small_tilt, meas_moderate, params);
    ASSERT_TRUE(prior_moderate.active);
    EXPECT_LT(prior_moderate.base_information, prior_nominal.base_information);

    // Excessive norm error (> max_accel_norm_error) -> gated out.
    auto meas_excess = base_meas;
    meas_excess.gravity_up_imu = Eigen::Vector3f(0.0f, 0.0f, 9.80665f + 1.5f);
    lio::LIOLinearizedResult factor_excess;
    EXPECT_FALSE(lio::add_gravity_prior(factor_excess, R_small_tilt, meas_excess, params).active);

    // Large tilt residual triggers Huber attenuation compared to small tilt residual.
    lio::LIOLinearizedResult factor_large;
    const lio::GravityPrior prior_large = lio::add_gravity_prior(factor_large, R_large_tilt, base_meas, params);
    ASSERT_TRUE(prior_large.active);
    EXPECT_LT(prior_large.H_rot.trace(), prior_nominal.H_rot.trace());
}

TEST(LioRegistration, GravityPriorNoOpWhenDisabledOrInvalid) {
    lio::GravityMeasurement meas;
    meas.valid = true;
    meas.gravity_up_imu = Eigen::Vector3f(0.0f, 0.0f, 9.80665f);

    lio::GravityPriorParams params;
    params.enable = false;

    lio::LIOLinearizedResult factor;
    const Eigen::Matrix3f R_tilted = Eigen::AngleAxisf(0.2f, Eigen::Vector3f::UnitY()).toRotationMatrix();
    EXPECT_FALSE(lio::add_gravity_prior(factor, R_tilted, meas, params).active);
    EXPECT_TRUE(factor.H.isZero());
    EXPECT_TRUE(factor.b.isZero());

    params.enable = true;
    meas.valid = false;
    EXPECT_FALSE(lio::add_gravity_prior(factor, R_tilted, meas, params).active);
    EXPECT_TRUE(factor.H.isZero());
    EXPECT_TRUE(factor.b.isZero());
}

TEST(LioRegistration, DynamicGravityEstimatorRemovesConstantLinearAccelerationWithLeverArm) {
    lio::GravityPriorParams params;
    params.enable = true;
    params.window_duration_sec = 2.0f;
    params.max_frame_gap_sec = 0.5f;
    params.max_imu_gap_sec = 0.1f;

    Eigen::Isometry3f T_i2l = Eigen::Isometry3f::Identity();
    T_i2l.linear() = Eigen::AngleAxisf(0.3f, Eigen::Vector3f::UnitZ()).toRotationMatrix();
    T_i2l.translation() = Eigen::Vector3f(0.25f, -0.15f, 0.1f);

    const Eigen::Vector3f gravity_world(0.0f, 0.0f, -9.80665f);
    lio::DynamicGravityEstimator estimator(params, T_i2l, gravity_world, 1.0f);

    const Eigen::Matrix3f R_world_lidar = Eigen::AngleAxisf(-0.15f, Eigen::Vector3f::UnitY()).toRotationMatrix();
    const Eigen::Matrix3f R_world_imu = R_world_lidar * T_i2l.rotation();
    const Eigen::Vector3f accel_lin(1.2f, -0.5f, 0.4f);
    const Eigen::Vector3f accel_bias(-0.22f, 0.14f, -0.09f);
    const Eigen::Vector3f measured_accel = R_world_imu.transpose() * (accel_lin - gravity_world) + accel_bias;

    for (int k = 0; k <= 20; ++k) {
        const double t = 0.1 * k;
        const Eigen::Vector3f p_lidar = 0.5f * static_cast<float>(t * t) * accel_lin;
        std::vector<imu::IMUMeasurement> batch;
        if (k > 0) {
            for (int j = 0; j <= 5; ++j) {
                imu::IMUMeasurement m;
                m.timestamp = 0.1 * (k - 1) + 0.02 * j;
                m.accel = measured_accel;
                batch.push_back(m);
            }
        }
        estimator.push_frame(t, p_lidar, R_world_lidar, batch);
    }

    ASSERT_TRUE(estimator.ready());
    const lio::GravityMeasurement meas = estimator.estimate(accel_bias);
    ASSERT_TRUE(meas.valid);

    const Eigen::Vector3f expected_up_imu = R_world_imu.transpose() * (-gravity_world);
    EXPECT_LT((meas.gravity_up_imu - expected_up_imu).norm(), 1e-3f);
}

TEST(LioRegistration, DynamicGravityEstimatorRemovesCentripetalAccelerationDuringTurn) {
    lio::GravityPriorParams params;
    params.enable = true;
    params.window_duration_sec = 2.0f;
    params.max_frame_gap_sec = 0.5f;
    params.max_imu_gap_sec = 0.1f;

    Eigen::Isometry3f T_i2l = Eigen::Isometry3f::Identity();
    T_i2l.translation() = Eigen::Vector3f(0.4f, 0.1f, 0.0f);

    const Eigen::Vector3f gravity_world(0.0f, 0.0f, -9.80665f);
    lio::DynamicGravityEstimator estimator(params, T_i2l, gravity_world, 1.0f);

    const float radius = 8.0f;
    const float omega = 0.4f;  // [rad/s], centripetal accel ~ 1.28 m/s^2
    const Eigen::Vector3f accel_bias = Eigen::Vector3f::Zero();

    const auto imu_specific_force_body = [&](double t) -> Eigen::Vector3f {
        const float theta = omega * static_cast<float>(t);
        const Eigen::Matrix3f R_wl = Eigen::AngleAxisf(theta, Eigen::Vector3f::UnitZ()).toRotationMatrix();
        // Second derivative of p_imu(t) = R(t) * ([radius, 0, 0]^T + t_lidar_imu)
        const Eigen::Vector3f r_eff = Eigen::Vector3f(radius, 0.0f, 0.0f) + T_i2l.translation();
        const Eigen::Vector3f a_world = -(omega * omega) * (R_wl * r_eff);
        return R_wl.transpose() * (a_world - gravity_world);
    };

    for (int k = 0; k <= 40; ++k) {
        const double t = 0.05 * k;
        const float theta = omega * static_cast<float>(t);
        const Eigen::Matrix3f R_wl = Eigen::AngleAxisf(theta, Eigen::Vector3f::UnitZ()).toRotationMatrix();
        const Eigen::Vector3f p_lidar(radius * std::cos(theta), radius * std::sin(theta), 0.0f);
        std::vector<imu::IMUMeasurement> batch;
        if (k > 0) {
            for (int j = 0; j <= 5; ++j) {
                const double tau = 0.05 * (k - 1) + 0.01 * j;
                imu::IMUMeasurement m;
                m.timestamp = tau;
                m.accel = imu_specific_force_body(tau);
                batch.push_back(m);
            }
        }
        estimator.push_frame(t, p_lidar, R_wl, batch);
    }

    ASSERT_TRUE(estimator.ready());
    const lio::GravityMeasurement meas = estimator.estimate(accel_bias);
    ASSERT_TRUE(meas.valid);

    const float cos_err = std::clamp(meas.gravity_up_imu.normalized().dot(Eigen::Vector3f::UnitZ()), -1.0f, 1.0f);
    const float tilt_err_deg = std::acos(cos_err) * 180.0f / std::numbers::pi_v<float>;
    EXPECT_LT(tilt_err_deg, 0.2f);
}

TEST(LioRegistration, DynamicGravityEstimatorAttenuatesRoadVibration) {
    lio::GravityPriorParams params;
    params.enable = true;
    params.window_duration_sec = 2.0f;

    const Eigen::Vector3f gravity_world(0.0f, 0.0f, -9.80665f);
    lio::DynamicGravityEstimator estimator(params, Eigen::Isometry3f::Identity(), gravity_world, 1.0f);

    const float freq_rad = 2.0f * std::numbers::pi_v<float> * 6.0f;  // 6 Hz road vibration
    const float amp = 1.5f;                                          // +/- 1.5 m/s^2 vertical/lateral bounce
    for (int k = 0; k <= 20; ++k) {
        const double t = 0.1 * k;
        std::vector<imu::IMUMeasurement> batch;
        if (k > 0) {
            for (int j = 0; j <= 10; ++j) {
                const double tau = 0.1 * (k - 1) + 0.01 * j;
                imu::IMUMeasurement m;
                m.timestamp = tau;
                const float vib = amp * std::sin(freq_rad * static_cast<float>(tau));
                m.accel = Eigen::Vector3f(vib, 0.5f * vib, 9.80665f + vib);
                batch.push_back(m);
            }
        }
        estimator.push_frame(t, Eigen::Vector3f(static_cast<float>(t) * 5.0f, 0.0f, 0.0f),
                             Eigen::Matrix3f::Identity(), batch);
    }

    ASSERT_TRUE(estimator.ready());
    const lio::GravityMeasurement meas = estimator.estimate(Eigen::Vector3f::Zero());
    ASSERT_TRUE(meas.valid);

    const float cos_err = std::clamp(meas.gravity_up_imu.normalized().dot(Eigen::Vector3f::UnitZ()), -1.0f, 1.0f);
    const float tilt_err_deg = std::acos(cos_err) * 180.0f / std::numbers::pi_v<float>;
    EXPECT_LT(tilt_err_deg, 0.5f);
}

TEST(LioRegistration, DynamicGravityEstimatorDetectsUniformTiltErrorWithoutDeadlock) {
    lio::GravityPriorParams params;
    params.enable = true;
    params.window_duration_sec = 2.0f;

    const Eigen::Vector3f gravity_world(0.0f, 0.0f, -9.80665f);
    lio::DynamicGravityEstimator estimator(params, Eigen::Isometry3f::Identity(), gravity_world, 1.0f);

    // Odometry frame is tilted by 5 degrees around Y relative to true world,
    // while vehicle drives along true X at constant acceleration.
    const float tilt_rad = 5.0f * std::numbers::pi_v<float> / 180.0f;
    const Eigen::Matrix3f R_odom_true = Eigen::AngleAxisf(tilt_rad, Eigen::Vector3f::UnitY()).toRotationMatrix();
    const Eigen::Matrix3f R_odom_body = R_odom_true;  // vehicle upright in true world -> tilted in odom
    const Eigen::Vector3f a_true(0.8f, 0.0f, 0.0f);
    const Eigen::Vector3f accel_body = a_true - gravity_world;  // upright body measures true specific force

    for (int k = 0; k <= 20; ++k) {
        const double t = 0.1 * k;
        const Eigen::Vector3f p_odom = R_odom_true * (0.5f * static_cast<float>(t * t) * a_true);
        std::vector<imu::IMUMeasurement> batch;
        if (k > 0) {
            for (int j = 0; j <= 5; ++j) {
                imu::IMUMeasurement m;
                m.timestamp = 0.1 * (k - 1) + 0.02 * j;
                m.accel = accel_body;
                batch.push_back(m);
            }
        }
        estimator.push_frame(t, p_odom, R_odom_body, batch);
    }

    ASSERT_TRUE(estimator.ready());
    const lio::GravityMeasurement meas = estimator.estimate(Eigen::Vector3f::Zero());
    ASSERT_TRUE(meas.valid);

    // Body-frame gravity-up must remain (0, 0, +g) despite odom tilt, so add_gravity_prior sees the 5 deg error.
    EXPECT_LT((meas.gravity_up_imu - (-gravity_world)).norm(), 1e-3f);

    lio::LIOLinearizedResult factor;
    lio::GravityPriorParams prior_params;
    prior_params.enable = true;
    prior_params.sigma_rad = 0.03f;
    const lio::GravityPrior prior = lio::add_gravity_prior(factor, R_odom_body, meas, prior_params);
    ASSERT_TRUE(prior.active);

    // Optimizing must pull R_odom_body back toward true vertical (Identity in true world).
    imu::State state;
    state.rotation = R_odom_body;
    Eigen::Matrix<float, 15, 15> H = factor.H + 1e-2f * Eigen::Matrix<float, 15, 15>::Identity();
    Eigen::Matrix<float, 15, 1> delta;
    ASSERT_TRUE(lio::solve_ldlt(H, factor.b, delta));
    const imu::State updated = lio::retract(state, delta);
    EXPECT_LT(prior.cost(updated), prior.cost(state) * 0.2f);
}

TEST(LioRegistration, DynamicGravityEstimatorPropagatesWithDeltaRAndResetsOnGaps) {
    lio::GravityPriorParams params;
    params.enable = true;
    params.window_duration_sec = 2.0f;
    params.max_frame_gap_sec = 0.5f;
    params.max_imu_gap_sec = 0.1f;

    const Eigen::Vector3f gravity_world(0.0f, 0.0f, -9.80665f);
    lio::DynamicGravityEstimator estimator(params, Eigen::Isometry3f::Identity(), gravity_world, 1.0f);

    for (int k = 0; k <= 20; ++k) {
        const double t = 0.1 * k;
        std::vector<imu::IMUMeasurement> batch;
        if (k > 0) {
            for (int j = 0; j <= 5; ++j) {
                imu::IMUMeasurement m;
                m.timestamp = 0.1 * (k - 1) + 0.02 * j;
                m.accel = -gravity_world;
                batch.push_back(m);
            }
        }
        estimator.push_frame(t, Eigen::Vector3f::Zero(), Eigen::Matrix3f::Identity(), batch);
    }
    ASSERT_TRUE(estimator.ready());

    // Propagate by 10 deg roll delta_R_imu.
    const Eigen::Matrix3f delta_R = Eigen::AngleAxisf(0.17f, Eigen::Vector3f::UnitX()).toRotationMatrix();
    const lio::GravityMeasurement meas_rot = estimator.estimate(Eigen::Vector3f::Zero(), delta_R);
    ASSERT_TRUE(meas_rot.valid);
    const Eigen::Vector3f expected = delta_R.transpose() * (-gravity_world);
    EXPECT_LT((meas_rot.gravity_up_imu - expected).norm(), 1e-4f);

    // Frame gap > max_frame_gap_sec resets window to 1 anchor node.
    std::vector<imu::IMUMeasurement> gap_batch;
    for (int j = 0; j <= 2; ++j) {
        imu::IMUMeasurement m;
        m.timestamp = 2.0 + 0.4 * j;
        m.accel = -gravity_world;
        gap_batch.push_back(m);
    }
    estimator.push_frame(2.8, Eigen::Vector3f::Zero(), Eigen::Matrix3f::Identity(), gap_batch);
    EXPECT_FALSE(estimator.ready());
    EXPECT_EQ(estimator.size(), 1u);
}

TEST(LioRegistration, DynamicGravityEstimatorKeepsMinimumThreeNodesAndSkipsOutOfWindowImuGaps) {
    // window_duration_sec <= dt: pruning must still keep at least 3 nodes so ready() can become true.
    lio::GravityPriorParams params;
    params.enable = true;
    params.window_duration_sec = 0.05f;
    params.max_frame_gap_sec = 0.5f;
    params.max_imu_gap_sec = 0.1f;

    const Eigen::Vector3f gravity_world(0.0f, 0.0f, -9.80665f);
    lio::DynamicGravityEstimator estimator(params, Eigen::Isometry3f::Identity(), gravity_world, 1.0f);

    for (int k = 0; k < 4; ++k) {
        const double t = 0.1 * k;
        std::vector<imu::IMUMeasurement> batch;
        if (k > 0) {
            // Include out-of-window samples with a large gap (> max_imu_gap_sec) before prev.timestamp.
            // They must be skipped without resetting the window as long as [prev.timestamp, t] is continuous.
            imu::IMUMeasurement old0;
            old0.timestamp = 0.1 * (k - 1) - 0.5;
            old0.accel = -gravity_world;
            batch.push_back(old0);

            imu::IMUMeasurement old1;
            old1.timestamp = 0.1 * (k - 1) - 0.1;
            old1.accel = -gravity_world;
            batch.push_back(old1);

            for (int j = 0; j <= 5; ++j) {
                imu::IMUMeasurement m;
                m.timestamp = 0.1 * (k - 1) + 0.02 * j;
                m.accel = -gravity_world;
                batch.push_back(m);
            }
        }
        estimator.push_frame(t, Eigen::Vector3f::Zero(), Eigen::Matrix3f::Identity(), batch);
    }

    EXPECT_EQ(estimator.size(), 3u);
    ASSERT_TRUE(estimator.ready());
    const lio::GravityMeasurement meas = estimator.estimate(Eigen::Vector3f::Zero());
    ASSERT_TRUE(meas.valid);
    EXPECT_LT((meas.gravity_up_imu - (-gravity_world)).norm(), 1e-4f);
}

TEST(LioRegistration, InitialAlignmentAppliesAccelScaleForGUnits) {
    std::deque<imu::IMUMeasurement> buffer;
    for (int i = 0; i <= 20; ++i) {
        imu::IMUMeasurement m;
        m.timestamp = static_cast<double>(i) * 0.05;
        m.gyro = Eigen::Vector3f(0.001f, -0.001f, 0.0f);
        m.accel = Eigen::Vector3f(0.0f, 0.0f, 1.0f);  // 1G
        buffer.push_back(m);
    }

    const Eigen::Vector3f gravity_world(0.0f, 0.0f, -9.80665f);
    imu::InitialAlignmentParams params;
    params.required_duration_sec = 0.5f;
    params.max_accel_norm_error = 0.5f;

    const auto fail_unscaled =
        imu::estimate_initial_alignment(buffer, gravity_world, params, imu::IMUBias{}, false, 1.0f);
    EXPECT_FALSE(fail_unscaled.success);

    const auto ok_scaled =
        imu::estimate_initial_alignment(buffer, gravity_world, params, imu::IMUBias{}, false, 9.80665f);
    EXPECT_TRUE(ok_scaled.success);
    EXPECT_NEAR(ok_scaled.accel_norm, 9.80665f, 1e-3f);
    EXPECT_TRUE(ok_scaled.R_world_imu.isApprox(Eigen::Matrix3f::Identity(), 1e-4f));
}

TEST(LioRegistration, InitialAlignmentRejectsInvalidAccelScaleAndNonFiniteSamples) {
    std::deque<imu::IMUMeasurement> buffer;
    for (int i = 0; i <= 20; ++i) {
        imu::IMUMeasurement m;
        m.timestamp = static_cast<double>(i) * 0.05;
        m.gyro = Eigen::Vector3f::Zero();
        m.accel = Eigen::Vector3f(0.0f, 0.0f, 9.80665f);
        buffer.push_back(m);
    }

    const Eigen::Vector3f gravity_world(0.0f, 0.0f, -9.80665f);
    imu::InitialAlignmentParams params;
    params.required_duration_sec = 0.5f;

    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    for (const float bad_scale : {0.0f, -1.0f, qnan, inf}) {
        const auto res =
            imu::estimate_initial_alignment(buffer, gravity_world, params, imu::IMUBias{}, false, bad_scale);
        EXPECT_FALSE(res.success);
        EXPECT_FALSE(res.error_message.empty());
    }

    buffer.back().accel.x() = qnan;
    const auto nan_sample_res =
        imu::estimate_initial_alignment(buffer, gravity_world, params, imu::IMUBias{}, false, 1.0f);
    EXPECT_FALSE(nan_sample_res.success);
    EXPECT_FALSE(nan_sample_res.error_message.empty());
}

TEST(LioRegistration, DynamicGravityEstimatorRejectsInvalidConfigWithoutUnboundedGrowth) {
    const Eigen::Vector3f gravity_world(0.0f, 0.0f, -9.80665f);
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    const auto push_several = [&](const lio::GravityPriorParams& params, float accel_scale) {
        lio::DynamicGravityEstimator estimator(params, Eigen::Isometry3f::Identity(), gravity_world, accel_scale);
        for (int k = 0; k < 6; ++k) {
            const double t = 0.1 * k;
            std::vector<imu::IMUMeasurement> batch;
            if (k > 0) {
                for (int j = 0; j <= 5; ++j) {
                    imu::IMUMeasurement m;
                    m.timestamp = 0.1 * (k - 1) + 0.02 * j;
                    m.accel = -gravity_world;
                    batch.push_back(m);
                }
            }
            estimator.push_frame(t, Eigen::Vector3f::Zero(), Eigen::Matrix3f::Identity(), batch);
        }
        EXPECT_FALSE(estimator.ready());
        EXPECT_EQ(estimator.size(), 0u);
        EXPECT_FALSE(estimator.estimate(Eigen::Vector3f::Zero()).valid);
    };

    for (const float bad_scale : {0.0f, -1.0f, qnan, inf}) {
        lio::GravityPriorParams params;
        params.enable = true;
        params.window_duration_sec = 0.3f;
        push_several(params, bad_scale);
    }

    for (const float bad_window : {0.0f, -0.5f, qnan, inf}) {
        lio::GravityPriorParams params;
        params.enable = true;
        params.window_duration_sec = bad_window;
        push_several(params, 1.0f);
    }
}

TEST(LioRegistration, DynamicGravityEstimatorResetsOnInWindowImuGapAndUncoveredInterval) {
    lio::GravityPriorParams params;
    params.enable = true;
    params.window_duration_sec = 1.0f;
    params.max_frame_gap_sec = 0.5f;
    params.max_imu_gap_sec = 0.1f;

    const Eigen::Vector3f gravity_world(0.0f, 0.0f, -9.80665f);
    const auto build_ready_estimator = [&]() {
        lio::DynamicGravityEstimator estimator(params, Eigen::Isometry3f::Identity(), gravity_world, 1.0f);
        for (int k = 0; k <= 10; ++k) {
            const double t = 0.1 * k;
            std::vector<imu::IMUMeasurement> batch;
            if (k > 0) {
                for (int j = 0; j <= 5; ++j) {
                    imu::IMUMeasurement m;
                    m.timestamp = 0.1 * (k - 1) + 0.02 * j;
                    m.accel = -gravity_world;
                    batch.push_back(m);
                }
            }
            estimator.push_frame(t, Eigen::Vector3f::Zero(), Eigen::Matrix3f::Identity(), batch);
        }
        return estimator;
    };

    // In-window IMU gap (> max_imu_gap_sec = 0.1s) resets window to 1 anchor node.
    {
        auto estimator = build_ready_estimator();
        ASSERT_TRUE(estimator.ready());

        std::vector<imu::IMUMeasurement> gapped_batch;
        for (const double ts : {1.0, 1.02, 1.18, 1.20}) {
            imu::IMUMeasurement m;
            m.timestamp = ts;
            m.accel = -gravity_world;
            gapped_batch.push_back(m);
        }
        estimator.push_frame(1.2, Eigen::Vector3f::Zero(), Eigen::Matrix3f::Identity(), gapped_batch);
        EXPECT_FALSE(estimator.ready());
        EXPECT_EQ(estimator.size(), 1u);
    }

    // Uncovered tail interval (batch ends before frame timestamp) resets window to 1 anchor node.
    {
        auto estimator = build_ready_estimator();
        ASSERT_TRUE(estimator.ready());

        std::vector<imu::IMUMeasurement> short_batch;
        for (int j = 0; j <= 4; ++j) {
            imu::IMUMeasurement m;
            m.timestamp = 1.0 + 0.02 * j;  // ends at 1.08 < 1.10
            m.accel = -gravity_world;
            short_batch.push_back(m);
        }
        estimator.push_frame(1.1, Eigen::Vector3f::Zero(), Eigen::Matrix3f::Identity(), short_batch);
        EXPECT_FALSE(estimator.ready());
        EXPECT_EQ(estimator.size(), 1u);
    }
}

TEST(LioRegistration, DynamicGravityEstimatorAppliesAccelScaleForGUnits) {
    lio::GravityPriorParams params;
    params.enable = true;
    params.window_duration_sec = 2.0f;
    params.max_frame_gap_sec = 0.5f;
    params.max_imu_gap_sec = 0.1f;

    const float accel_scale = 9.80665f;
    const Eigen::Vector3f gravity_world(0.0f, 0.0f, -9.80665f);
    lio::DynamicGravityEstimator estimator(params, Eigen::Isometry3f::Identity(), gravity_world, accel_scale);

    const Eigen::Matrix3f R_world_lidar = Eigen::AngleAxisf(0.12f, Eigen::Vector3f::UnitX()).toRotationMatrix();
    const Eigen::Vector3f accel_lin(0.6f, -0.3f, 0.2f);
    const Eigen::Vector3f accel_bias(0.1f, -0.05f, 0.04f);
    const Eigen::Vector3f specific_force_mps2 = R_world_lidar.transpose() * (accel_lin - gravity_world) + accel_bias;
    const Eigen::Vector3f measured_accel_g = specific_force_mps2 / accel_scale;

    for (int k = 0; k <= 20; ++k) {
        const double t = 0.1 * k;
        const Eigen::Vector3f p_lidar = 0.5f * static_cast<float>(t * t) * accel_lin;
        std::vector<imu::IMUMeasurement> batch;
        if (k > 0) {
            for (int j = 0; j <= 5; ++j) {
                imu::IMUMeasurement m;
                m.timestamp = 0.1 * (k - 1) + 0.02 * j;
                m.accel = measured_accel_g;
                batch.push_back(m);
            }
        }
        estimator.push_frame(t, p_lidar, R_world_lidar, batch);
    }

    ASSERT_TRUE(estimator.ready());
    const lio::GravityMeasurement meas = estimator.estimate(accel_bias);
    ASSERT_TRUE(meas.valid);

    const Eigen::Vector3f expected_up_imu = R_world_lidar.transpose() * (-gravity_world);
    EXPECT_LT((meas.gravity_up_imu - expected_up_imu).norm(), 1e-3f);
}
