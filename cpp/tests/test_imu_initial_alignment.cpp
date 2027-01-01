#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cmath>
#include <deque>
#include <numbers>
#include <random>

#include "sycl_points/algorithms/imu/imu_accel_unit.hpp"
#include "sycl_points/algorithms/imu/imu_initial_alignment.hpp"
#include "sycl_points/pipeline/detail/initial_alignment_motion_checker.hpp"
#include "sycl_points/pipeline/graph_odometry.hpp"
#include "sycl_points/pipeline/lidar_inertial_odometry.hpp"
#include "sycl_points/pipeline/lidar_odometry.hpp"
#include "sycl_points/points/point_cloud.hpp"
#include "sycl_points/utils/sycl_utils.hpp"

namespace {

using sycl_points::PointCloudShared;
using sycl_points::PointType;
namespace imu = sycl_points::imu;

std::deque<imu::IMUMeasurement> make_imu_buffer(double t_start, double duration, double hz,
                                                const Eigen::Vector3f& gyro_bias, const Eigen::Vector3f& accel_bias,
                                                const Eigen::Matrix3f& R_world_imu,
                                                const Eigen::Vector3f& gravity_world, float gyro_noise_std,
                                                float accel_noise_std, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> n_gyro(0.0f, gyro_noise_std);
    std::normal_distribution<float> n_accel(0.0f, accel_noise_std);

    const Eigen::Vector3f specific_force_body = R_world_imu.transpose() * (-gravity_world);
    const double dt = 1.0 / hz;
    const int count = static_cast<int>(std::round(duration * hz)) + 1;

    std::deque<imu::IMUMeasurement> buf;
    for (int i = 0; i < count; ++i) {
        imu::IMUMeasurement m;
        m.timestamp = t_start + i * dt;
        m.gyro = gyro_bias + Eigen::Vector3f(n_gyro(rng), n_gyro(rng), n_gyro(rng));
        m.accel = specific_force_body + accel_bias + Eigen::Vector3f(n_accel(rng), n_accel(rng), n_accel(rng));
        buf.push_back(m);
    }
    return buf;
}

PointCloudShared::Ptr make_structured_room_cloud(const sycl_points::sycl_utils::DeviceQueue& queue,
                                                 const Eigen::Vector3f& offset = Eigen::Vector3f::Zero()) {
    auto cloud = std::make_shared<PointCloudShared>(queue);
    // Floor, ceiling, and four walls within [2, 10] m so box filter keeps the points
    // and the translation Hessian is full-rank in all 3 axes.
    auto add_plane = [&](const Eigen::Vector3f& origin, const Eigen::Vector3f& u, const Eigen::Vector3f& v,
                         int nu, int nv) {
        for (int i = 0; i <= nu; ++i) {
            const float fu = static_cast<float>(i) / static_cast<float>(nu);
            for (int j = 0; j <= nv; ++j) {
                const float fv = static_cast<float>(j) / static_cast<float>(nv);
                const Eigen::Vector3f p = origin + fu * u + fv * v + offset;
                cloud->points->push_back(PointType(p.x(), p.y(), p.z(), 1.0f));
            }
        }
    };
    const float L = 8.0f;
    const float H = 4.0f;
    add_plane({-4.0f, -4.0f, -2.0f}, {L, 0.0f, 0.0f}, {0.0f, L, 0.0f}, 10, 10);  // floor
    add_plane({-4.0f, -4.0f, 2.0f}, {L, 0.0f, 0.0f}, {0.0f, L, 0.0f}, 10, 10);   // ceiling
    add_plane({4.0f, -4.0f, -2.0f}, {0.0f, L, 0.0f}, {0.0f, 0.0f, H}, 10, 6);    // +x wall
    add_plane({-4.0f, -4.0f, -2.0f}, {0.0f, L, 0.0f}, {0.0f, 0.0f, H}, 10, 6);   // -x wall
    add_plane({-4.0f, 4.0f, -2.0f}, {L, 0.0f, 0.0f}, {0.0f, 0.0f, H}, 10, 6);    // +y wall
    add_plane({-4.0f, -4.0f, -2.0f}, {L, 0.0f, 0.0f}, {0.0f, 0.0f, H}, 10, 6);   // -y wall
    return cloud;
}

PointCloudShared::Ptr make_single_plane_cloud(const sycl_points::sycl_utils::DeviceQueue& queue) {
    auto cloud = std::make_shared<PointCloudShared>(queue);
    for (int i = -10; i <= 10; ++i) {
        for (int j = -10; j <= 10; ++j) {
            cloud->points->push_back(PointType(4.0f, static_cast<float>(i) * 0.3f, static_cast<float>(j) * 0.3f, 1.0f));
        }
    }
    return cloud;
}

sycl_points::pipeline::pointcloud_processing::PCProcessor::Ptr make_test_pc_processor(
    const sycl_points::sycl_utils::DeviceQueue& queue) {
    sycl_points::pipeline::odometry::CommonParameters common;
    common.scan.preprocess.box_filter.enable = true;
    common.scan.preprocess.box_filter.min = 0.5f;
    common.scan.preprocess.box_filter.max = 50.0f;
    common.scan.preprocess.angle_incidence_filter.enable = false;
    common.scan.downsampling.voxel.enable = false;
    common.scan.downsampling.polar.enable = false;
    common.scan.downsampling.random.enable = false;
    common.covariance_estimation.neighbor_num = 10;
    return std::make_shared<sycl_points::pipeline::pointcloud_processing::PCProcessor>(
        queue, common.scan, common.covariance_estimation, common.imu);
}

sycl_points::sycl_utils::DeviceQueue make_test_queue() {
    sycl::device device(sycl_points::sycl_utils::device_selector::default_selector_v);
    return sycl_points::sycl_utils::DeviceQueue(device);
}

TEST(ImuInitialAlignment, ScaleInvariantAnovaAcceptsLowAndHighNoiseStationary) {
    const Eigen::Vector3f g(0.0f, 0.0f, -9.80665f);
    const Eigen::Matrix3f R_true =
        (Eigen::AngleAxisf(0.15f, Eigen::Vector3f::UnitY()) * Eigen::AngleAxisf(-0.10f, Eigen::Vector3f::UnitX()))
            .toRotationMatrix();
    const Eigen::Vector3f gyro_bias(0.01f, -0.02f, 0.005f);

    imu::InitialAlignmentParams params;
    params.required_duration_sec = 1.0f;

    const auto low_noise = make_imu_buffer(0.0, 1.2, 100.0, gyro_bias, Eigen::Vector3f::Zero(), R_true, g,
                                           0.001f, 0.01f, 1u);
    const auto high_noise = make_imu_buffer(0.0, 1.2, 100.0, gyro_bias, Eigen::Vector3f::Zero(), R_true, g,
                                            0.08f, 0.6f, 2u);

    const auto res_low = imu::estimate_initial_alignment(low_noise, g, params, imu::IMUBias{});
    const auto res_high = imu::estimate_initial_alignment(high_noise, g, params, imu::IMUBias{});

    ASSERT_TRUE(res_low.success) << res_low.error_message;
    ASSERT_TRUE(res_high.success) << res_high.error_message;
    EXPECT_EQ(res_low.mode, imu::AlignmentMode::stationary_verified);
    EXPECT_EQ(res_high.mode, imu::AlignmentMode::stationary_verified);
    EXPECT_TRUE(res_low.gyro_bias_estimated);
    EXPECT_TRUE(res_high.gyro_bias_estimated);
    EXPECT_LT((res_low.R_world_imu.transpose() * (-g) - R_true.transpose() * (-g)).norm(), 0.2f);
    EXPECT_LT((res_high.R_world_imu.transpose() * (-g) - R_true.transpose() * (-g)).norm(), 0.6f);
}

TEST(ImuInitialAlignment, InsufficientAnovaSamplesAreNotTreatedAsStationary) {
    const Eigen::Vector3f g(0.0f, 0.0f, -9.80665f);
    imu::InitialAlignmentParams params;
    params.required_duration_sec = 0.5f;
    params.imu_stationarity.min_anova_samples = 8;

    // Only 5 samples spanning 0.6 s (< min_anova_samples).
    std::deque<imu::IMUMeasurement> buf;
    for (int i = 0; i < 5; ++i) {
        imu::IMUMeasurement m;
        m.timestamp = i * 0.15;
        m.gyro.setZero();
        m.accel = -g;
        buf.push_back(m);
    }

    const auto res = imu::estimate_initial_alignment(buf, g, params, imu::IMUBias{});
    EXPECT_FALSE(res.success);
    EXPECT_NE(res.error_message.find("anova_valid=false"), std::string::npos);
}

TEST(ImuInitialAlignment, RejectsAcceleratingAndTurningImuThenSoftStartsPreservingGyroBias) {
    const Eigen::Vector3f g(0.0f, 0.0f, -9.80665f);
    imu::InitialAlignmentParams params;
    params.required_duration_sec = 1.0f;
    params.max_wait_sec = 1.0f;

    std::deque<imu::IMUMeasurement> buf;
    for (int i = 0; i <= 120; ++i) {
        const double t = i * 0.01;
        imu::IMUMeasurement m;
        m.timestamp = t;
        m.gyro = Eigen::Vector3f(0.0f, 0.0f, static_cast<float>(0.3 * std::sin(t * 2.0)));
        m.accel = Eigen::Vector3f(static_cast<float>(1.5 * std::sin(t * 2.0)), 0.0f, 9.80665f);
        buf.push_back(m);
    }

    imu::IMUBias init_bias;
    init_bias.gyro_bias = Eigen::Vector3f(0.01f, 0.02f, 0.03f);

    imu::InitialAlignmentEstimator est(params, g, Eigen::Isometry3f::Identity());
    const auto waiting = est.try_align(1.0, buf, init_bias);
    EXPECT_EQ(waiting.status, imu::InitialAlignmentEstimator::Status::waiting);

    const auto soft = est.try_align(2.1, buf, init_bias);
    ASSERT_EQ(soft.status, imu::InitialAlignmentEstimator::Status::success);
    EXPECT_EQ(soft.mode, imu::AlignmentMode::soft_moving);
    EXPECT_FALSE(soft.gyro_bias_estimated);
    EXPECT_TRUE(soft.gyro_bias.isApprox(init_bias.gyro_bias, 1e-6f));
    EXPECT_GE(soft.gyro_bias_sigma, params.uncertainty.soft_gyro_bias_sigma_rad_s);
    EXPECT_GE(soft.velocity_sigma, params.uncertainty.soft_velocity_sigma_without_lidar_mps);
}

TEST(ImuInitialAlignment, NoiseFreeConstantSamplesSucceedWithoutNaN) {
    const Eigen::Vector3f g(0.0f, 0.0f, -9.80665f);
    const auto buf = make_imu_buffer(0.0, 1.2, 100.0, Eigen::Vector3f::Zero(), Eigen::Vector3f::Zero(),
                                     Eigen::Matrix3f::Identity(), g, 0.0f, 0.0f, 3u);
    imu::InitialAlignmentParams params;
    params.required_duration_sec = 1.0f;

    const auto res = imu::estimate_initial_alignment(buf, g, params, imu::IMUBias{});
    ASSERT_TRUE(res.success) << res.error_message;
    EXPECT_TRUE(res.gyro_f_ratio.allFinite());
    EXPECT_TRUE(res.accel_f_ratio.allFinite());
    EXPECT_TRUE(res.R_world_imu.allFinite());
    EXPECT_EQ(res.mode, imu::AlignmentMode::stationary_verified);
}

TEST(ImuInitialAlignment, SubtractsAccelBiasAndEnforcesUnitSanityEvenDuringSoftStart) {
    const Eigen::Vector3f g(0.0f, 0.0f, -9.80665f);
    const Eigen::Vector3f accel_bias(0.0f, 0.0f, 3.0f);
    const auto buf = make_imu_buffer(0.0, 1.2, 100.0, Eigen::Vector3f::Zero(), accel_bias,
                                     Eigen::Matrix3f::Identity(), g, 0.002f, 0.02f, 4u);

    imu::InitialAlignmentParams params;
    params.required_duration_sec = 1.0f;

    imu::IMUBias bias;
    bias.accel_bias = accel_bias;
    const auto ok = imu::estimate_initial_alignment(buf, g, params, bias);
    ASSERT_TRUE(ok.success) << ok.error_message;
    EXPECT_NEAR(ok.accel_norm, g.norm(), 0.2f);

    // G-unit mismatch (~1.0 vs 9.81) must fail even with allow_soft_start = true.
    const auto g_unit_buf = make_imu_buffer(0.0, 1.2, 100.0, Eigen::Vector3f::Zero(), Eigen::Vector3f::Zero(),
                                            Eigen::Matrix3f::Identity(), g / 9.80665f, 0.001f, 0.001f, 5u);
    const auto bad = imu::estimate_initial_alignment(g_unit_buf, g, params, imu::IMUBias{}, /*allow_soft_start=*/true);
    EXPECT_FALSE(bad.success);
}

TEST(ImuInitialAlignment, RejectsConstantHighSpinRateWithoutLidarHint) {
    const Eigen::Vector3f g(0.0f, 0.0f, -9.80665f);
    const auto buf = make_imu_buffer(0.0, 1.2, 100.0, Eigen::Vector3f(0.0f, 0.0f, 0.6f), Eigen::Vector3f::Zero(),
                                     Eigen::Matrix3f::Identity(), g, 0.002f, 0.02f, 6u);
    imu::InitialAlignmentParams params;
    params.required_duration_sec = 1.0f;

    const auto res = imu::estimate_initial_alignment(buf, g, params, imu::IMUBias{});
    EXPECT_FALSE(res.success);
}

TEST(ImuInitialAlignment, CrossModalFusionRespectsLidarStatusAndCustomParameters) {
    const Eigen::Vector3f g(0.0f, 0.0f, -9.80665f);
    std::deque<imu::IMUMeasurement> vibrating;
    for (int i = 0; i <= 120; ++i) {
        const double t = i * 0.01;
        imu::IMUMeasurement m;
        m.timestamp = t;
        m.gyro = Eigen::Vector3f(0.0f, 0.0f, static_cast<float>(0.05 * std::sin(t * 6.0)));
        m.accel = Eigen::Vector3f(static_cast<float>(1.0 * std::sin(t * 6.0)), 0.0f, 9.80665f);
        vibrating.push_back(m);
    }

    imu::InitialAlignmentParams params;
    params.required_duration_sec = 1.0f;
    params.uncertainty.noisy_attitude_sigma_floor_rad = 0.09f;
    params.uncertainty.soft_velocity_sigma_with_lidar_mps = 1.25f;

    imu::LiDARMotionHint stationary_hint;
    stationary_hint.status = imu::LiDARMotionStatus::stationary;
    const auto res_noisy = imu::estimate_initial_alignment(vibrating, g, params, imu::IMUBias{}, false, 1.0f,
                                                           stationary_hint);
    ASSERT_TRUE(res_noisy.success) << res_noisy.error_message;
    EXPECT_EQ(res_noisy.mode, imu::AlignmentMode::stationary_noisy);
    EXPECT_GE(res_noisy.attitude_sigma_rad, 0.09f);

    imu::LiDARMotionHint moving_hint;
    moving_hint.status = imu::LiDARMotionStatus::moving;
    moving_hint.delta_translation_m = 0.6f;
    moving_hint.has_velocity = true;
    moving_hint.velocity_lidar = Eigen::Vector3f(1.5f, 0.0f, 0.0f);

    const auto res_wait = imu::estimate_initial_alignment(vibrating, g, params, imu::IMUBias{}, false, 1.0f,
                                                          moving_hint);
    EXPECT_FALSE(res_wait.success);

    const auto res_soft = imu::estimate_initial_alignment(vibrating, g, params, imu::IMUBias{}, true, 1.0f,
                                                          moving_hint);
    ASSERT_TRUE(res_soft.success) << res_soft.error_message;
    EXPECT_EQ(res_soft.mode, imu::AlignmentMode::soft_moving);
    EXPECT_TRUE(res_soft.has_initial_velocity);
    EXPECT_FLOAT_EQ(res_soft.velocity_sigma, 1.25f);
    EXPECT_TRUE(res_soft.initial_velocity_lidar.isApprox(moving_hint.velocity_lidar, 1e-5f));
}

TEST(ImuInitialAlignment, MotionCheckerClassifiesStationaryMovingAndDegenerateClouds) {
    auto queue = make_test_queue();
    auto processor = make_test_pc_processor(queue);
    imu::InitialAlignmentParams::LiDARMotionCheck cfg;
    cfg.min_window_dt_sec = 0.10;

    // Stationary room clouds.
    {
        sycl_points::pipeline::detail::InitialAlignmentMotionChecker checker(queue, processor, cfg, 0.5f);
        auto cloud = make_structured_room_cloud(queue);
        const auto h0 = checker.update(*cloud, 0.0, /*evaluate_motion=*/false, /*estimate_velocity=*/false);
        EXPECT_EQ(h0.status, imu::LiDARMotionStatus::unavailable);

        const auto h1 = checker.update(*cloud, 0.2, /*evaluate_motion=*/true, /*estimate_velocity=*/false);
        EXPECT_EQ(h1.status, imu::LiDARMotionStatus::stationary);
        EXPECT_FALSE(h1.has_velocity);
    }

    // Translating room clouds.
    {
        sycl_points::pipeline::detail::InitialAlignmentMotionChecker checker(queue, processor, cfg, 0.5f);
        auto c0 = make_structured_room_cloud(queue, Eigen::Vector3f::Zero());
        auto c1 = make_structured_room_cloud(queue, Eigen::Vector3f(-0.4f, 0.0f, 0.0f));
        checker.update(*c0, 0.0, /*evaluate_motion=*/false, /*estimate_velocity=*/false);
        const auto h1 = checker.update(*c1, 0.2, /*evaluate_motion=*/true, /*estimate_velocity=*/false);
        EXPECT_EQ(h1.status, imu::LiDARMotionStatus::moving);
        EXPECT_TRUE(h1.has_velocity);
        EXPECT_GT(h1.delta_translation_m, cfg.moving_max_translation_m);
        EXPECT_NEAR(h1.velocity_lidar.x(), 2.0f, 0.3f);
        EXPECT_NEAR(h1.velocity_lidar.y(), 0.0f, 0.3f);
        EXPECT_NEAR(h1.velocity_lidar.z(), 0.0f, 0.3f);
    }

    // Stationary room clouds routed through random_sampling (cloud size > max_sample_points).
    {
        auto sampled_cfg = cfg;
        sampled_cfg.max_sample_points = 128;
        sycl_points::pipeline::detail::InitialAlignmentMotionChecker checker(queue, processor, sampled_cfg, 0.5f);
        auto cloud = make_structured_room_cloud(queue);
        ASSERT_GT(cloud->size(), sampled_cfg.max_sample_points);
        checker.update(*cloud, 0.0, /*evaluate_motion=*/false, /*estimate_velocity=*/false);
        const auto h1 = checker.update(*cloud, 0.2, /*evaluate_motion=*/true, /*estimate_velocity=*/false);
        EXPECT_EQ(h1.status, imu::LiDARMotionStatus::stationary);
    }

    // Degenerate single-plane cloud should be inconclusive (not stationary).
    {
        sycl_points::pipeline::detail::InitialAlignmentMotionChecker checker(queue, processor, cfg, 0.5f);
        auto plane = make_single_plane_cloud(queue);
        checker.update(*plane, 0.0, /*evaluate_motion=*/false, /*estimate_velocity=*/false);
        const auto h1 = checker.update(*plane, 0.2, /*evaluate_motion=*/true, /*estimate_velocity=*/false);
        EXPECT_NE(h1.status, imu::LiDARMotionStatus::stationary);
    }
}

TEST(ImuInitialAlignment, LioLoAndGraphPipelinesCompleteAdaptiveAlignment) {
    auto queue = make_test_queue();
    auto cloud = make_structured_room_cloud(queue);
    const Eigen::Vector3f g(0.0f, 0.0f, -9.80665f);
    const auto imu_buf = make_imu_buffer(0.0, 0.8, 100.0, Eigen::Vector3f(0.01f, 0.0f, 0.0f),
                                         Eigen::Vector3f::Zero(), Eigen::Matrix3f::Identity(), g, 0.05f, 0.4f, 7u);

    // LIO
    {
        sycl_points::pipeline::lidar_inertial_odometry::Parameters p;
        p.device.vendor = "default";
        p.device.type = "";
        p.imu.initial_alignment.enable = true;
        p.imu.initial_alignment.required_duration_sec = 0.5f;
        p.imu.initial_alignment.lidar_motion_check.enable = true;
        p.imu.deskew.enable = false;
        p.scan.downsampling.voxel.enable = false;
        p.scan.downsampling.polar.enable = false;
        p.scan.downsampling.random.enable = false;
        p.scan.preprocess.box_filter.min = 0.5f;
        p.scan.preprocess.angle_incidence_filter.enable = false;
        p.registration.min_num_points = 10;
        p.covariance_estimation.neighbor_num = 10;

        sycl_points::pipeline::lidar_inertial_odometry::LidarInertialOdometryPipeline lio(p);
        for (const auto& m : imu_buf) {
            lio.add_imu_measurement(m);
        }
        const auto res = lio.process(cloud, imu_buf.back().timestamp);
        EXPECT_EQ(res,
                  sycl_points::pipeline::lidar_inertial_odometry::LidarInertialOdometryPipeline::ResultType::first_frame)
            << lio.get_error_message();
    }

    // LO
    {
        sycl_points::pipeline::lidar_odometry::Parameters p;
        p.device.vendor = "default";
        p.device.type = "";
        p.imu.enable = true;
        p.imu.initial_alignment.enable = true;
        p.imu.initial_alignment.required_duration_sec = 0.5f;
        p.imu.initial_alignment.lidar_motion_check.enable = true;
        p.imu.deskew.enable = false;
        p.scan.downsampling.voxel.enable = false;
        p.scan.downsampling.polar.enable = false;
        p.scan.downsampling.random.enable = false;
        p.scan.preprocess.box_filter.min = 0.5f;
        p.scan.preprocess.angle_incidence_filter.enable = false;
        p.registration.min_num_points = 10;
        p.covariance_estimation.neighbor_num = 10;

        sycl_points::pipeline::lidar_odometry::LiDAROdometryPipeline lo(p);
        for (const auto& m : imu_buf) {
            lo.add_imu_measurement(m);
        }
        const auto res = lo.process(cloud, imu_buf.back().timestamp);
        EXPECT_EQ(res, sycl_points::pipeline::lidar_odometry::LiDAROdometryPipeline::ResultType::first_frame)
            << lo.get_error_message();
    }

    // Graph Odometry (requires deskew=true and IMU_SE3)
    {
        sycl_points::pipeline::graph_odometry::GraphOdometryParams p;
        p.device.vendor = "default";
        p.device.type = "";
        p.imu.enable = true;
        p.imu.preintegration.gyro_noise_density = 1e-2f;
        p.imu.preintegration.accel_noise_density = 1e-1f;
        p.imu.preintegration.gyro_bias_rw_density = 1e-4f;
        p.imu.preintegration.accel_bias_rw_density = 1e-3f;
        p.imu.initial_alignment.enable = true;
        p.imu.initial_alignment.required_duration_sec = 0.5f;
        p.imu.initial_alignment.lidar_motion_check.enable = true;
        p.imu.deskew.enable = true;
        p.motion_prediction.mode = sycl_points::pipeline::lidar_odometry::MotionPredictionMode::IMU_SE3;
        p.scan.downsampling.voxel.enable = false;
        p.scan.downsampling.polar.enable = false;
        p.scan.downsampling.random.enable = false;
        p.scan.preprocess.box_filter.min = 0.5f;
        p.scan.preprocess.angle_incidence_filter.enable = false;
        p.graph.registration.min_num_points = 10;
        p.covariance_estimation.neighbor_num = 10;

        auto graph_cloud = make_structured_room_cloud(queue);
        graph_cloud->start_time_ms = 500.0;
        graph_cloud->end_time_ms = 600.0;
        graph_cloud->timestamp_offsets->resize(graph_cloud->size(), 0.0f);

        sycl_points::pipeline::graph_odometry::GraphOdometryPipeline graph(p);
        for (const auto& m : imu_buf) {
            graph.add_imu_measurement(m);
        }
        const auto res = graph.process(graph_cloud, 0.6);
        EXPECT_EQ(res, sycl_points::pipeline::graph_odometry::GraphOdometryPipeline::ResultType::first_frame)
            << graph.get_error_message();
    }
}

TEST(ImuInitialAlignment, AccelUnitDetectorDetectsGAndMps2WithMedianRobustness) {
    EXPECT_EQ(imu::accel_unit_mode_from_string("auto"), imu::AccelUnitMode::AUTO);
    EXPECT_EQ(imu::accel_unit_mode_from_string(" AUTO "), imu::AccelUnitMode::AUTO);
    EXPECT_EQ(imu::accel_unit_mode_from_string("G"), imu::AccelUnitMode::G);
    EXPECT_EQ(imu::accel_unit_mode_from_string("g"), imu::AccelUnitMode::G);
    EXPECT_EQ(imu::accel_unit_mode_from_string("m_s2"), imu::AccelUnitMode::M_S2);
    EXPECT_EQ(imu::accel_unit_mode_from_string("m/s2"), imu::AccelUnitMode::M_S2);
    EXPECT_EQ(imu::accel_unit_mode_from_string("mps2"), imu::AccelUnitMode::M_S2);
    EXPECT_THROW(imu::accel_unit_mode_from_string("unknown_unit"), std::invalid_argument);

    // Explicit modes resolve immediately.
    {
        imu::AccelUnitDetector det_m_s2(imu::AccelUnitMode::M_S2, 1.0f);
        EXPECT_TRUE(det_m_s2.is_resolved());
        EXPECT_FLOAT_EQ(det_m_s2.scale(), 1.0f);

        imu::AccelUnitDetector det_g(imu::AccelUnitMode::G, 1.0f);
        EXPECT_TRUE(det_g.is_resolved());
        EXPECT_FLOAT_EQ(det_g.scale(), imu::kStandardGravityMps2);

        // Backward compatibility: direct accel_scale override with default M_S2 mode.
        imu::AccelUnitDetector det_legacy(imu::AccelUnitMode::M_S2, 9.80665f);
        EXPECT_TRUE(det_legacy.is_resolved());
        EXPECT_FLOAT_EQ(det_legacy.scale(), 9.80665f);
    }

    // Auto-detect G unit despite isolated spike outliers.
    {
        imu::AccelUnitAutoDetectParams cfg;
        cfg.min_samples = 9;
        imu::AccelUnitDetector det(imu::AccelUnitMode::AUTO, 1.0f, cfg);
        EXPECT_FALSE(det.is_resolved());

        for (int i = 0; i < 8; ++i) {
            const float z = (i == 2 || i == 5) ? 12.0f : 1.0f;
            EXPECT_FALSE(det.observe(Eigen::Vector3f(0.0f, 0.0f, z)));
        }
        EXPECT_TRUE(det.observe(Eigen::Vector3f(0.0f, 0.0f, 1.0f)));
        EXPECT_TRUE(det.is_resolved());
        EXPECT_EQ(det.resolved_mode(), imu::AccelUnitMode::G);
        EXPECT_FLOAT_EQ(det.scale(), imu::kStandardGravityMps2);
    }

    // Auto-detect m/s^2 unit.
    {
        imu::AccelUnitAutoDetectParams cfg;
        cfg.min_samples = 5;
        imu::AccelUnitDetector det(imu::AccelUnitMode::AUTO, 1.0f, cfg);
        for (int i = 0; i < 4; ++i) {
            EXPECT_FALSE(det.observe(Eigen::Vector3f(0.0f, 0.0f, 9.81f)));
        }
        EXPECT_TRUE(det.observe(Eigen::Vector3f(0.0f, 0.0f, 9.80f)));
        EXPECT_TRUE(det.is_resolved());
        EXPECT_EQ(det.resolved_mode(), imu::AccelUnitMode::M_S2);
        EXPECT_FLOAT_EQ(det.scale(), 1.0f);
    }

    // Ambiguous mid-band norms keep detector undecided and expose diagnostics.
    {
        imu::AccelUnitAutoDetectParams cfg;
        cfg.min_samples = 5;
        imu::AccelUnitDetector det(imu::AccelUnitMode::AUTO, 1.0f, cfg);
        for (int i = 0; i < 10; ++i) {
            EXPECT_FALSE(det.observe(Eigen::Vector3f(0.0f, 0.0f, 4.0f)));
        }
        EXPECT_FALSE(det.is_resolved());
        EXPECT_TRUE(det.has_median_norm());
        EXPECT_NEAR(det.last_median_norm(), 4.0f, 1e-3f);
        EXPECT_NE(det.diagnostic_summary().find("median_|a|="), std::string::npos);
    }

    // min_samples > max_window_samples is clamped so detection can still resolve.
    {
        imu::AccelUnitAutoDetectParams cfg;
        cfg.min_samples = 16;
        cfg.max_window_samples = 5;
        imu::AccelUnitDetector det(imu::AccelUnitMode::AUTO, 1.0f, cfg);
        EXPECT_EQ(det.min_samples(), 5u);
        for (int i = 0; i < 4; ++i) {
            EXPECT_FALSE(det.observe(Eigen::Vector3f(0.0f, 0.0f, 9.81f)));
        }
        EXPECT_TRUE(det.observe(Eigen::Vector3f(0.0f, 0.0f, 9.81f)));
        EXPECT_TRUE(det.is_resolved());
        EXPECT_EQ(det.resolved_mode(), imu::AccelUnitMode::M_S2);
    }
}

TEST(ImuInitialAlignment, PipelinesAutoDetectGUnitImuBeforeInitialAlignment) {
    auto queue = make_test_queue();
    auto cloud = make_structured_room_cloud(queue);
    const Eigen::Vector3f g(0.0f, 0.0f, -9.80665f);
    const auto imu_buf_g = make_imu_buffer(0.0, 0.8, 100.0, Eigen::Vector3f(0.005f, 0.0f, 0.0f),
                                           Eigen::Vector3f::Zero(), Eigen::Matrix3f::Identity(),
                                           g / imu::kStandardGravityMps2, 0.02f, 0.01f, 9u);

    // LIO
    {
        sycl_points::pipeline::lidar_inertial_odometry::Parameters p;
        p.device.vendor = "default";
        p.device.type = "";
        p.imu.accel_unit_mode = imu::AccelUnitMode::AUTO;
        p.imu.preintegration.accel_scale = 1.0f;
        p.imu.initial_alignment.enable = true;
        p.imu.initial_alignment.required_duration_sec = 0.5f;
        p.imu.initial_alignment.lidar_motion_check.enable = true;
        p.imu.deskew.enable = false;
        p.scan.downsampling.voxel.enable = false;
        p.scan.downsampling.polar.enable = false;
        p.scan.downsampling.random.enable = false;
        p.scan.preprocess.box_filter.min = 0.5f;
        p.scan.preprocess.angle_incidence_filter.enable = false;
        p.registration.min_num_points = 10;
        p.covariance_estimation.neighbor_num = 10;

        sycl_points::pipeline::lidar_inertial_odometry::LidarInertialOdometryPipeline lio(p);
        // Before enough IMU samples arrive, AUTO mode waits cleanly.
        EXPECT_EQ(lio.process(cloud, 0.0),
                  sycl_points::pipeline::lidar_inertial_odometry::LidarInertialOdometryPipeline::ResultType::
                      waiting_initial_alignment);

        for (const auto& m : imu_buf_g) {
            lio.add_imu_measurement(m);
        }
        const auto res = lio.process(cloud, imu_buf_g.back().timestamp);
        EXPECT_EQ(res,
                  sycl_points::pipeline::lidar_inertial_odometry::LidarInertialOdometryPipeline::ResultType::first_frame)
            << lio.get_error_message();
    }

    // LO
    {
        sycl_points::pipeline::lidar_odometry::Parameters p;
        p.device.vendor = "default";
        p.device.type = "";
        p.imu.enable = true;
        p.imu.accel_unit_mode = imu::AccelUnitMode::AUTO;
        p.imu.preintegration.accel_scale = 1.0f;
        p.imu.initial_alignment.enable = true;
        p.imu.initial_alignment.required_duration_sec = 0.5f;
        p.imu.initial_alignment.lidar_motion_check.enable = true;
        p.imu.deskew.enable = false;
        p.scan.downsampling.voxel.enable = false;
        p.scan.downsampling.polar.enable = false;
        p.scan.downsampling.random.enable = false;
        p.scan.preprocess.box_filter.min = 0.5f;
        p.scan.preprocess.angle_incidence_filter.enable = false;
        p.registration.min_num_points = 10;
        p.covariance_estimation.neighbor_num = 10;

        sycl_points::pipeline::lidar_odometry::LiDAROdometryPipeline lo(p);
        for (const auto& m : imu_buf_g) {
            lo.add_imu_measurement(m);
        }
        const auto res = lo.process(cloud, imu_buf_g.back().timestamp);
        EXPECT_EQ(res, sycl_points::pipeline::lidar_odometry::LiDAROdometryPipeline::ResultType::first_frame)
            << lo.get_error_message();
    }

    // Graph Odometry
    {
        sycl_points::pipeline::graph_odometry::GraphOdometryParams p;
        p.device.vendor = "default";
        p.device.type = "";
        p.imu.enable = true;
        p.imu.preintegration.gyro_noise_density = 1e-2f;
        p.imu.preintegration.accel_noise_density = 1e-1f;
        p.imu.preintegration.gyro_bias_rw_density = 1e-4f;
        p.imu.preintegration.accel_bias_rw_density = 1e-3f;
        p.imu.accel_unit_mode = imu::AccelUnitMode::AUTO;
        p.imu.preintegration.accel_scale = 1.0f;
        p.imu.initial_alignment.enable = true;
        p.imu.initial_alignment.required_duration_sec = 0.5f;
        p.imu.initial_alignment.lidar_motion_check.enable = true;
        p.imu.deskew.enable = true;
        p.motion_prediction.mode = sycl_points::pipeline::lidar_odometry::MotionPredictionMode::IMU_SE3;
        p.scan.downsampling.voxel.enable = false;
        p.scan.downsampling.polar.enable = false;
        p.scan.downsampling.random.enable = false;
        p.scan.preprocess.box_filter.min = 0.5f;
        p.scan.preprocess.angle_incidence_filter.enable = false;
        p.graph.registration.min_num_points = 10;
        p.covariance_estimation.neighbor_num = 10;

        auto graph_cloud = make_structured_room_cloud(queue);
        graph_cloud->start_time_ms = 500.0;
        graph_cloud->end_time_ms = 600.0;
        graph_cloud->timestamp_offsets->resize(graph_cloud->size(), 0.0f);

        sycl_points::pipeline::graph_odometry::GraphOdometryPipeline graph(p);
        for (const auto& m : imu_buf_g) {
            graph.add_imu_measurement(m);
        }
        const auto res = graph.process(graph_cloud, 0.6);
        EXPECT_EQ(res, sycl_points::pipeline::graph_odometry::GraphOdometryPipeline::ResultType::first_frame)
            << graph.get_error_message();
    }
}

}  // namespace
