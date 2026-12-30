#include <gtest/gtest.h>

#include <Eigen/Geometry>
#include <algorithm>
#include <numbers>
#include <sycl_points/algorithms/common/transform.hpp>
#include <sycl_points/utils/eigen_utils.hpp>
#include <vector>

#include "sycl_points/algorithms/mapping/occupancy_grid_map.hpp"
#include "sycl_points/points/point_cloud.hpp"
#include "sycl_points/points/types.hpp"
#include "sycl_points/utils/sycl_utils.hpp"

namespace {

sycl_points::PointCloudShared MakePointCloud(const sycl_points::sycl_utils::DeviceQueue& queue,
                                             const std::vector<Eigen::Vector3f>& positions,
                                             const std::vector<sycl_points::Covariance>* covariances = nullptr,
                                             const std::vector<sycl_points::RGBType>* colors = nullptr,
                                             const std::vector<float>* intensities = nullptr) {
    // Populate a CPU point cloud to create deterministic test data.
    sycl_points::PointCloudCPU cpu_cloud;
    cpu_cloud.points->resize(positions.size());
    for (size_t i = 0; i < positions.size(); ++i) {
        const Eigen::Vector3f& pos = positions[i];
        (*cpu_cloud.points)[i] = sycl_points::PointType(pos.x(), pos.y(), pos.z(), 1.0f);
    }

    if (covariances) {
        EXPECT_EQ(covariances->size(), positions.size());
        cpu_cloud.covs->resize(positions.size());
        std::copy(covariances->begin(), covariances->end(), cpu_cloud.covs->begin());
    }

    if (colors) {
        EXPECT_EQ(colors->size(), positions.size());
        cpu_cloud.rgb->resize(positions.size());
        std::copy(colors->begin(), colors->end(), cpu_cloud.rgb->begin());
    }

    if (intensities) {
        EXPECT_EQ(intensities->size(), positions.size());
        cpu_cloud.intensities->resize(positions.size());
        std::copy(intensities->begin(), intensities->end(), cpu_cloud.intensities->begin());
    }

    return sycl_points::PointCloudShared(queue, cpu_cloud);
}

std::vector<Eigen::Vector3f> ExtractPositions(const sycl_points::PointContainerShared& points) {
    // Convert shared memory container into an STL vector for assertions.
    std::vector<Eigen::Vector3f> positions;
    positions.reserve(points.size());
    for (const auto& point : points) {
        positions.emplace_back(point.x(), point.y(), point.z());
    }
    return positions;
}

sycl_points::Covariance MakeCovariance(float xx, float xy, float xz, float yy, float yz, float zz) {
    sycl_points::Covariance cov = sycl_points::Covariance::Zero();
    cov(0, 0) = xx;
    cov(0, 1) = xy;
    cov(1, 0) = xy;
    cov(0, 2) = xz;
    cov(2, 0) = xz;
    cov(1, 1) = yy;
    cov(1, 2) = yz;
    cov(2, 1) = yz;
    cov(2, 2) = zz;
    return cov;
}

sycl_points::Covariance ComputeExpectCovariance(const std::vector<sycl_points::Covariance>& covariances,
                                                Eigen::Isometry3f pose = Eigen::Isometry3f::Identity()) {
    sycl_points::Covariance expect_cov = sycl_points::Covariance::Zero();
    for (const auto& c : covariances) {
        expect_cov.block<3, 3>(0, 0) += sycl_points::eigen_utils::log_spd_3x3(c.block<3, 3>(0, 0));
    }
    expect_cov /= covariances.size();
    expect_cov.block<3, 3>(0, 0) = sycl_points::eigen_utils::exp_spd_3x3(expect_cov.block<3, 3>(0, 0));
    // rotate
    const auto T = sycl_points::eigen_utils::to_sycl_vec(pose.matrix());
    sycl_points::algorithms::transform::kernel::transform_covs(expect_cov, expect_cov, T);
    return expect_cov;
}
}  // namespace

TEST(OccupancyGridMapTest, ConstructorRejectsNonPositiveVoxelSize) {
    sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
    sycl_points::sycl_utils::DeviceQueue queue(device);
    EXPECT_THROW(sycl_points::algorithms::mapping::OccupancyGridMap(queue, 0.0f), std::invalid_argument);
    EXPECT_THROW(sycl_points::algorithms::mapping::OccupancyGridMap(queue, -0.1f), std::invalid_argument);
}

TEST(OccupancyGridMapTest, IntegratesPointsAndReturnsVisibleVoxels) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        sycl_points::algorithms::mapping::OccupancyGridMap map(queue, 0.2f);

        // Populate multiple voxels to validate aggregation across distinct cells.
        const std::vector<Eigen::Vector3f> input_positions = {
            {0.05f, 0.05f, 0.0f},
            {0.07f, 0.05f, 0.0f},
            {0.35f, 0.05f, 0.0f},
        };

        auto cloud = MakePointCloud(queue, input_positions);
        map.add_point_cloud(cloud, Eigen::Isometry3f::Identity());

        sycl_points::PointCloudShared result(queue);
        map.extract_occupied_points(result, Eigen::Isometry3f::Identity(), 1.0f);

        ASSERT_EQ(result.size(), 2U);
        auto positions = ExtractPositions(*result.points);
        std::sort(positions.begin(), positions.end(), [](const Eigen::Vector3f& lhs, const Eigen::Vector3f& rhs) {
            if (lhs.x() != rhs.x()) {
                return lhs.x() < rhs.x();
            }
            if (lhs.y() != rhs.y()) {
                return lhs.y() < rhs.y();
            }
            return lhs.z() < rhs.z();
        });

        ASSERT_EQ(positions.size(), 2U);
        EXPECT_NEAR(positions[0].x(), 0.06f, 1e-5f);
        EXPECT_NEAR(positions[0].y(), 0.05f, 1e-5f);
        EXPECT_NEAR(positions[0].z(), 0.0f, 1e-5f);
        EXPECT_NEAR(positions[1].x(), 0.35f, 1e-5f);
        EXPECT_NEAR(positions[1].y(), 0.05f, 1e-5f);
        EXPECT_NEAR(positions[1].z(), 0.0f, 1e-5f);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(OccupancyGridMapTest, ExtractOccupiedPointsSkipsFarVoxels) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        sycl_points::algorithms::mapping::OccupancyGridMap map(queue, 0.2f);

        const std::vector<Eigen::Vector3f> input_positions = {
            {0.0f, 0.0f, 0.0f},
            {5.0f, 0.0f, 0.0f},
        };

        auto cloud = MakePointCloud(queue, input_positions);
        map.add_point_cloud(cloud, Eigen::Isometry3f::Identity());

        sycl_points::PointCloudShared result(queue);
        map.extract_occupied_points(result, Eigen::Isometry3f::Identity(), 1.0f);

        ASSERT_EQ(result.size(), 1U);
        const auto point = (*result.points)[0];
        EXPECT_NEAR(point.x(), 0.0f, 1e-5f);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(OccupancyGridMapTest, ComputesOverlapRatioFromPointCloud) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        sycl_points::algorithms::mapping::OccupancyGridMap map(queue, 0.5f);

        const std::vector<Eigen::Vector3f> map_positions = {
            {0.1f, 0.1f, 0.0f},
            {1.1f, 0.0f, 0.0f},
        };

        auto map_cloud = MakePointCloud(queue, map_positions);
        map.add_point_cloud(map_cloud, Eigen::Isometry3f::Identity());

        const std::vector<Eigen::Vector3f> query_positions = {
            {-0.9f, 0.1f, 0.0f},
            {0.1f, 0.0f, 0.0f},
            {1.0f, 0.0f, 0.0f},
        };

        auto query_cloud = MakePointCloud(queue, query_positions);

        Eigen::Isometry3f sensor_pose = Eigen::Isometry3f::Identity();
        sensor_pose.translation() = Eigen::Vector3f(1.0f, 0.0f, 0.0f);

        float overlap_ratio = map.compute_overlap_ratio(query_cloud, sensor_pose);
        EXPECT_NEAR(overlap_ratio, 2.0f / 3.0f, 1e-5f);

        map.set_occupancy_threshold(0.8f);
        overlap_ratio = map.compute_overlap_ratio(query_cloud, sensor_pose);
        EXPECT_NEAR(overlap_ratio, 0.0f, 1e-5f);

        map.add_point_cloud(map_cloud, Eigen::Isometry3f::Identity());
        overlap_ratio = map.compute_overlap_ratio(query_cloud, sensor_pose);
        EXPECT_NEAR(overlap_ratio, 2.0f / 3.0f, 1e-5f);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(OccupancyGridMapTest, AggregatesColorAndIntensity) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        sycl_points::algorithms::mapping::OccupancyGridMap map(queue, 0.1f);

        const std::vector<Eigen::Vector3f> input_positions = {
            {0.0f, 0.0f, 0.0f},
            {0.05f, 0.0f, 0.0f},
        };
        const std::vector<sycl_points::RGBType> colors = {
            sycl_points::RGBType(0.0f, 0.2f, 0.4f, 1.0f),
            sycl_points::RGBType(0.2f, 0.4f, 0.6f, 1.0f),
        };
        const std::vector<float> intensities = {10.0f, 30.0f};

        auto cloud = MakePointCloud(queue, input_positions, nullptr, &colors, &intensities);
        map.add_point_cloud(cloud, Eigen::Isometry3f::Identity());

        sycl_points::PointCloudShared result(queue);
        map.extract_occupied_points(result, Eigen::Isometry3f::Identity(), 1.0f);

        ASSERT_EQ(result.size(), 1U);
        ASSERT_TRUE(result.has_rgb());
        ASSERT_TRUE(result.has_intensity());

        const auto point = (*result.points)[0];
        EXPECT_NEAR(point.x(), 0.025f, 1e-5f);
        EXPECT_NEAR(point.y(), 0.0f, 1e-5f);
        EXPECT_NEAR(point.z(), 0.0f, 1e-5f);

        const auto color = (*result.rgb)[0];
        EXPECT_NEAR(color.x(), 0.1f, 1e-5f);
        EXPECT_NEAR(color.y(), 0.3f, 1e-5f);
        EXPECT_NEAR(color.z(), 0.5f, 1e-5f);
        EXPECT_NEAR(color.w(), 1.0f, 1e-5f);

        const float intensity = (*result.intensities)[0];
        EXPECT_NEAR(intensity, 20.0f, 1e-5f);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(OccupancyGridMapTest, AggregatesCovarianceColorAndIntensity) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        sycl_points::algorithms::mapping::OccupancyGridMap map(queue, 0.1f);

        const std::vector<Eigen::Vector3f> input_positions = {
            {0.0f, 0.0f, 0.0f},
            {0.05f, 0.0f, 0.0f},
        };
        const std::vector<sycl_points::Covariance> covariances = {
            MakeCovariance(1.0f, 0.2f, 0.3f, 2.0f, 0.4f, 3.0f),
            MakeCovariance(3.0f, 0.6f, 0.9f, 4.0f, 0.8f, 5.0f),
        };
        const std::vector<sycl_points::RGBType> colors = {
            sycl_points::RGBType(0.0f, 0.2f, 0.4f, 1.0f),
            sycl_points::RGBType(0.2f, 0.4f, 0.6f, 1.0f),
        };
        const std::vector<float> intensities = {10.0f, 30.0f};

        auto cloud = MakePointCloud(queue, input_positions, &covariances, &colors, &intensities);
        map.add_point_cloud(cloud, Eigen::Isometry3f::Identity());

        sycl_points::PointCloudShared result(queue);
        map.extract_occupied_points(result, Eigen::Isometry3f::Identity(), 1.0f);

        ASSERT_EQ(result.size(), 1U);
        ASSERT_TRUE(result.has_cov());
        ASSERT_TRUE(result.has_rgb());
        ASSERT_TRUE(result.has_intensity());

        const auto& cov = (*result.covs)[0];
        const sycl_points::Covariance expect_cov = ComputeExpectCovariance(covariances);
        EXPECT_NEAR(cov(0, 0), expect_cov(0, 0), 1e-5f);
        EXPECT_NEAR(cov(0, 1), expect_cov(0, 1), 1e-5f);
        EXPECT_NEAR(cov(1, 0), expect_cov(1, 0), 1e-5f);
        EXPECT_NEAR(cov(0, 2), expect_cov(0, 2), 1e-5f);
        EXPECT_NEAR(cov(2, 0), expect_cov(2, 0), 1e-5f);
        EXPECT_NEAR(cov(1, 1), expect_cov(1, 1), 1e-5f);
        EXPECT_NEAR(cov(1, 2), expect_cov(1, 2), 1e-5f);
        EXPECT_NEAR(cov(2, 1), expect_cov(2, 1), 1e-5f);
        EXPECT_NEAR(cov(2, 2), expect_cov(2, 2), 1e-5f);
        EXPECT_NEAR(cov.row(3).norm(), 0.0f, 1e-5f);
        EXPECT_NEAR(cov.col(3).norm(), 0.0f, 1e-5f);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(OccupancyGridMapTest, RotatesCovariancesIntoMapFrame) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        sycl_points::algorithms::mapping::OccupancyGridMap map(queue, 0.5f);

        const std::vector<Eigen::Vector3f> input_positions = {
            {0.0f, 0.0f, 0.0f},
            {0.1f, 0.0f, 0.0f},
        };
        const std::vector<sycl_points::Covariance> covariances = {
            MakeCovariance(1.0f, 0.0f, 0.0f, 4.0f, 0.0f, 9.0f),
            MakeCovariance(9.0f, 0.0f, 0.0f, 16.0f, 0.0f, 25.0f),
        };

        auto cloud = MakePointCloud(queue, input_positions, &covariances);
        Eigen::Isometry3f pose = Eigen::Isometry3f::Identity();
        pose.linear() =
            Eigen::AngleAxisf(std::numbers::pi_v<float> / 2.0f, Eigen::Vector3f::UnitZ()).toRotationMatrix();
        pose.translation() = Eigen::Vector3f(1.0f, 0.0f, 0.0f);

        map.add_point_cloud(cloud, pose);

        sycl_points::PointCloudShared result(queue);
        map.extract_occupied_points(result, pose, 1.0f);

        ASSERT_EQ(result.size(), 1U);
        ASSERT_TRUE(result.has_cov());

        const auto& cov = (*result.covs)[0];
        const sycl_points::Covariance expect_cov = ComputeExpectCovariance(covariances, pose);
        EXPECT_NEAR(cov(0, 0), expect_cov(0, 0), 1e-4f);
        EXPECT_NEAR(cov(0, 1), expect_cov(0, 1), 1e-4f);
        EXPECT_NEAR(cov(1, 0), expect_cov(1, 0), 1e-4f);
        EXPECT_NEAR(cov(0, 2), expect_cov(0, 2), 1e-4f);
        EXPECT_NEAR(cov(2, 0), expect_cov(2, 0), 1e-4f);
        EXPECT_NEAR(cov(1, 1), expect_cov(1, 1), 1e-4f);
        EXPECT_NEAR(cov(1, 2), expect_cov(1, 2), 1e-4f);
        EXPECT_NEAR(cov(2, 1), expect_cov(2, 1), 1e-4f);
        EXPECT_NEAR(cov(2, 2), expect_cov(2, 2), 1e-4f);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(OccupancyGridMapTest, KeepsCovarianceOutputDisabledWithoutInputCovariances) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        sycl_points::algorithms::mapping::OccupancyGridMap map(queue, 0.1f);
        auto cloud = MakePointCloud(queue, {{0.0f, 0.0f, 0.0f}, {0.05f, 0.0f, 0.0f}});
        map.add_point_cloud(cloud, Eigen::Isometry3f::Identity());

        sycl_points::PointCloudShared result(queue);
        map.extract_occupied_points(result, Eigen::Isometry3f::Identity(), 1.0f);

        ASSERT_EQ(result.size(), 1U);
        EXPECT_FALSE(result.has_cov());
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(OccupancyGridMapTest, UpdatesFreeSpaceAlongRay) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        sycl_points::algorithms::mapping::OccupancyGridMap map(queue, 0.1f);
        map.set_log_odds_hit(0.9f);
        map.set_log_odds_miss(-0.6f);

        const std::vector<Eigen::Vector3f> input_positions = {
            {0.45f, 0.0f, 0.0f},
        };

        auto cloud = MakePointCloud(queue, input_positions);
        map.add_point_cloud(cloud, Eigen::Isometry3f::Identity());

        const Eigen::Vector3f free_query(0.05f, 0.0f, 0.0f);
        EXPECT_LT(map.voxel_probability(free_query), 0.5f);

        const Eigen::Vector3f occupied_query(0.45f, 0.0f, 0.0f);
        EXPECT_GT(map.voxel_probability(occupied_query), 0.5f);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(OccupancyGridMapTest, DisablingFreeSpaceSkipsCarving) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        sycl_points::algorithms::mapping::OccupancyGridMap map(queue, 0.1f);
        map.set_log_odds_hit(0.9f);
        map.set_log_odds_miss(-0.6f);
        map.set_free_space_updates_enabled(false);

        const std::vector<Eigen::Vector3f> input_positions = {
            {0.45f, 0.0f, 0.0f},
        };

        auto cloud = MakePointCloud(queue, input_positions);
        map.add_point_cloud(cloud, Eigen::Isometry3f::Identity());

        const Eigen::Vector3f free_query(0.05f, 0.0f, 0.0f);
        EXPECT_NEAR(map.voxel_probability(free_query), 0.5f, 1e-5f);

        const Eigen::Vector3f occupied_query(0.45f, 0.0f, 0.0f);
        EXPECT_GT(map.voxel_probability(occupied_query), 0.5f);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(OccupancyGridMapTest, RepeatedObservationsIncreaseConfidence) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        sycl_points::algorithms::mapping::OccupancyGridMap map(queue, 0.1f);
        map.set_log_odds_hit(1.0f);
        map.set_log_odds_miss(-0.5f);

        const std::vector<Eigen::Vector3f> first_scan = {
            {0.0f, 0.0f, 0.0f},
            {0.2f, 0.0f, 0.0f},
        };
        auto first_cloud = MakePointCloud(queue, first_scan);
        map.add_point_cloud(first_cloud, Eigen::Isometry3f::Identity());

        const std::vector<Eigen::Vector3f> second_scan = {
            {0.0f, 0.0f, 0.0f},
        };
        auto second_cloud = MakePointCloud(queue, second_scan);
        map.add_point_cloud(second_cloud, Eigen::Isometry3f::Identity());

        sycl_points::PointCloudShared result(queue);
        map.extract_occupied_points(result, Eigen::Isometry3f::Identity(), 1.0f);

        ASSERT_EQ(result.size(), 2U);
        auto positions = ExtractPositions(*result.points);
        std::sort(positions.begin(), positions.end(),
                  [](const Eigen::Vector3f& lhs, const Eigen::Vector3f& rhs) { return lhs.x() < rhs.x(); });

        // The voxel that was not observed on the second scan should have lower confidence.
        EXPECT_LT(map.voxel_probability(positions[1]), map.voxel_probability(positions[0]));
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(OccupancyGridMapTest, DisablingVoxelPruningPreservesAllVoxels) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        sycl_points::algorithms::mapping::OccupancyGridMap map(queue, 0.1f);
        map.set_log_odds_hit(1.0f);
        map.set_log_odds_miss(-0.5f);
        const std::vector<Eigen::Vector3f> first_scan = {
            {0.0f, 0.0f, 0.0f},
            {0.2f, 0.0f, 0.0f},
        };
        auto first_cloud = MakePointCloud(queue, first_scan);
        map.add_point_cloud(first_cloud, Eigen::Isometry3f::Identity());

        const Eigen::Vector3f unobserved_query(0.2f, 0.0f, 0.0f);
        const float baseline_probability = map.voxel_probability(unobserved_query);

        map.set_voxel_pruning_enabled(false);

        const std::vector<Eigen::Vector3f> second_scan = {
            {0.0f, 0.0f, 0.0f},
        };
        auto second_cloud = MakePointCloud(queue, second_scan);
        map.add_point_cloud(second_cloud, Eigen::Isometry3f::Identity());

        const float updated_probability = map.voxel_probability(unobserved_query);
        EXPECT_NEAR(updated_probability, baseline_probability, 1e-5f);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(OccupancyGridMapTest, PruneStaleVoxelsByFrameAge) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        sycl_points::algorithms::mapping::OccupancyGridMap map(queue, 0.1f);
        map.set_log_odds_hit(1.0f);
        map.set_log_odds_miss(-0.5f);
        map.set_free_space_updates_enabled(false);
        map.set_voxel_pruning_enabled(true);
        const uint32_t stale_frame_threshold = 100U;
        map.set_stale_frame_threshold(stale_frame_threshold);

        // Insert a single voxel at the origin.
        const std::vector<Eigen::Vector3f> first_scan = {
            {0.0f, 0.0f, 0.0f},
        };
        auto first_cloud = MakePointCloud(queue, first_scan);
        map.add_point_cloud(first_cloud, Eigen::Isometry3f::Identity());

        // Advance frames with observations that do not update the origin voxel.
        const std::vector<Eigen::Vector3f> filler_scan = {
            {1.0f, 0.0f, 0.0f},
        };
        auto filler_cloud = MakePointCloud(queue, filler_scan);
        for (uint32_t i = 0; i <= stale_frame_threshold; ++i) {
            map.add_point_cloud(filler_cloud, Eigen::Isometry3f::Identity());
        }

        // The origin voxel should have been pruned while the filler voxel remains.
        const Eigen::Vector3f stale_query(0.0f, 0.0f, 0.0f);
        const Eigen::Vector3f kept_query(1.0f, 0.0f, 0.0f);
        EXPECT_NEAR(map.voxel_probability(stale_query), 0.5f, 1e-5f);
        EXPECT_GT(map.voxel_probability(kept_query), 0.5f);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(OccupancyGridMapTest, ExtractVisiblePointsFiltersByViewFrustum) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        sycl_points::algorithms::mapping::OccupancyGridMap map(queue, 0.1f);

        // Populate three voxels around the origin to validate frustum culling later on.
        const std::vector<Eigen::Vector3f> input_positions = {
            {1.0f, 0.0f, 0.0f},
            {0.5f, 0.5f, 0.0f},
            {-1.0f, 0.0f, 0.0f},
        };

        auto cloud = MakePointCloud(queue, input_positions);
        map.add_point_cloud(cloud, Eigen::Isometry3f::Identity());

        Eigen::Isometry3f sensor_pose = Eigen::Isometry3f::Identity();
        constexpr float kPi = 3.14159265358979323846f;
        const float fov = kPi / 6.0f;  // 30 degrees field of view.
        sycl_points::PointCloudShared result(queue);
        map.extract_visible_points(result, sensor_pose, 5.0f, fov, fov);

        ASSERT_EQ(result.size(), 1U);
        const auto point = (*result.points)[0];
        EXPECT_NEAR(point.x(), 1.0f, 1e-5f);
        EXPECT_NEAR(point.y(), 0.0f, 1e-5f);
        EXPECT_NEAR(point.z(), 0.0f, 1e-5f);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(OccupancyGridMapTest, ExtractVisiblePointsIncludesBackwardWhenFovIsWide) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        sycl_points::algorithms::mapping::OccupancyGridMap map(queue, 0.1f);

        // Populate front and back voxels to confirm the backward extraction path.
        const std::vector<Eigen::Vector3f> input_positions = {
            {1.0f, 0.0f, 0.0f},
            {-1.0f, 0.0f, 0.0f},
        };

        auto cloud = MakePointCloud(queue, input_positions);
        map.add_point_cloud(cloud, Eigen::Isometry3f::Identity());

        Eigen::Isometry3f sensor_pose = Eigen::Isometry3f::Identity();
        constexpr float kPi = 3.14159265358979323846f;
        const float fov = kPi;
        sycl_points::PointCloudShared result(queue);
        map.extract_visible_points(result, sensor_pose, 5.0f, fov, fov);

        ASSERT_EQ(result.size(), 2U);
        auto positions = ExtractPositions(*result.points);
        std::sort(positions.begin(), positions.end(),
                  [](const Eigen::Vector3f& lhs, const Eigen::Vector3f& rhs) { return lhs.x() < rhs.x(); });

        EXPECT_NEAR(positions[0].x(), -1.0f, 1e-5f);
        EXPECT_NEAR(positions[1].x(), 1.0f, 1e-5f);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(OccupancyGridMapTest, ExtractVisiblePointsRespectsOcclusion) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        sycl_points::algorithms::mapping::OccupancyGridMap map(queue, 0.2f);

        // Insert an occluding voxel and a farther target voxel along the x-axis.
        const std::vector<Eigen::Vector3f> input_positions = {
            {0.8f, 0.0f, 0.0f},
            {1.6f, 0.0f, 0.0f},
        };

        auto cloud = MakePointCloud(queue, input_positions);
        map.add_point_cloud(cloud, Eigen::Isometry3f::Identity());

        Eigen::Isometry3f sensor_pose = Eigen::Isometry3f::Identity();
        constexpr float kPi = 3.14159265358979323846f;
        const float fov = kPi / 2.0f;
        sycl_points::PointCloudShared result(queue);
        map.extract_visible_points(result, sensor_pose, 5.0f, fov, fov);

        ASSERT_EQ(result.size(), 1U);
        const auto point = (*result.points)[0];
        EXPECT_NEAR(point.x(), 0.8f, 1e-5f);
        EXPECT_NEAR(point.y(), 0.0f, 1e-5f);
        EXPECT_NEAR(point.z(), 0.0f, 1e-5f);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(OccupancyGridMapTest, ReportsStorageStatsAndKeepsCapacityOnReset) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        // Request a capacity between two supported candidates; the next larger one is used.
        sycl_points::algorithms::mapping::OccupancyGridMap map(queue, 0.1f, 40000U);
        map.set_free_space_updates_enabled(false);

        auto stats = map.storage_stats();
        EXPECT_EQ(stats.capacity, 60013U);
        EXPECT_EQ(stats.num_voxels, 0U);
        EXPECT_FLOAT_EQ(stats.load_factor, 0.0f);
        EXPECT_EQ(stats.rehash_count, 0U);

        const std::vector<Eigen::Vector3f> positions = {
            {0.0f, 0.0f, 0.0f},
            {0.4f, 0.0f, 0.0f},
        };
        auto cloud = MakePointCloud(queue, positions);
        map.add_point_cloud(cloud, Eigen::Isometry3f::Identity());

        stats = map.storage_stats();
        EXPECT_EQ(stats.num_voxels, 2U);
        EXPECT_GT(stats.load_factor, 0.0f);
        EXPECT_FLOAT_EQ(stats.load_factor, 2.0f / 60013.0f);

        // Resetting for the next segment must keep the enlarged table.
        map.clear_preserving_capacity();
        stats = map.storage_stats();
        EXPECT_EQ(stats.capacity, 60013U);
        EXPECT_EQ(stats.num_voxels, 0U);
        EXPECT_EQ(stats.rehash_count, 0U);
        EXPECT_EQ(stats.insertion_failure_count, 0U);

        map.clear();
        EXPECT_EQ(map.storage_stats().capacity, 30029U);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(OccupancyGridMapTest, RehashMigratesAllVoxelsWithoutLoss) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        sycl_points::algorithms::mapping::OccupancyGridMap map(queue, 0.1f);
        map.set_free_space_updates_enabled(false);

        // Exceed 70% of the smallest capacity so that the next insertion triggers a migration.
        constexpr int kVoxelCount = 21100;
        // 0.5 m spacing is exactly representable and keeps every point in a distinct 0.1 m voxel.
        constexpr float kSpacing = 0.5f;
        std::vector<Eigen::Vector3f> positions;
        positions.reserve(kVoxelCount);
        for (int i = 0; i < kVoxelCount; ++i) {
            positions.emplace_back(kSpacing * static_cast<float>(i), 0.0f, 0.0f);
        }
        auto cloud = MakePointCloud(queue, positions);
        map.add_point_cloud(cloud, Eigen::Isometry3f::Identity());

        auto stats = map.storage_stats();
        ASSERT_GT(stats.load_factor, 0.7f);

        const std::vector<Eigen::Vector3f> extra = {
            {0.1f, 1.0f, 0.0f},
        };
        auto extra_cloud = MakePointCloud(queue, extra);
        map.add_point_cloud(extra_cloud, Eigen::Isometry3f::Identity());

        stats = map.storage_stats();
        EXPECT_EQ(stats.rehash_count, 1U);
        EXPECT_EQ(stats.rehash_failure_count, 0U);
        EXPECT_EQ(stats.capacity, 60013U);
        EXPECT_EQ(stats.last_rehash_voxels, static_cast<uint64_t>(kVoxelCount));
        EXPECT_EQ(stats.num_voxels, static_cast<size_t>(kVoxelCount + 1));
        EXPECT_EQ(stats.insertion_failure_count, 0U);

        // The migrated voxels remain queryable after the table swap.
        EXPECT_GT(map.voxel_probability(Eigen::Vector3f(0.0f, 0.0f, 0.0f)), 0.5f);
        EXPECT_GT(map.voxel_probability(Eigen::Vector3f(0.5f * (kVoxelCount - 1), 0.0f, 0.0f)), 0.5f);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(OccupancyGridMapTest, FreeSpaceTraversalTerminatesOnBoundaryAlignedNegativeRays) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        sycl_points::algorithms::mapping::OccupancyGridMap map(queue, 0.2f);
        map.set_free_space_updates_enabled(true);
        map.set_log_odds_hit(0.9f);
        map.set_log_odds_miss(-0.6f);

        const std::vector<Eigen::Vector3f> input_positions = {
            {4.0f, -1.0f, 0.0f},
            {0.0f, -1.0f, 0.2f},
        };
        auto cloud = MakePointCloud(queue, input_positions);
        map.add_point_cloud(cloud, Eigen::Isometry3f::Identity());

        EXPECT_GT(map.voxel_probability(Eigen::Vector3f(4.0f, -1.0f, 0.0f)), 0.5f);
        EXPECT_GT(map.voxel_probability(Eigen::Vector3f(0.0f, -1.0f, 0.2f)), 0.5f);
        EXPECT_LT(map.voxel_probability(Eigen::Vector3f(2.0f, -0.5f, 0.0f)), 0.5f);
        EXPECT_NEAR(map.voxel_probability(Eigen::Vector3f(4.0f, -1.2f, 0.0f)), 0.5f, 1e-5f);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(OccupancyGridMapTest, FreeSpaceExistingOnlyClearsDynamicWithoutInsertingEmptyVoxels) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        sycl_points::algorithms::mapping::OccupancyGridMap map(queue, 0.2f);
        map.set_free_space_updates_enabled(true);
        map.set_free_space_existing_only(true);
        map.set_log_odds_hit(0.9f);
        map.set_log_odds_miss(-0.6f);

        // Frame 1: a dynamic object at x=1.05 and a static background wall at x=3.05.
        const Eigen::Vector3f dynamic_pos(1.05f, 0.05f, 0.05f);
        const Eigen::Vector3f wall_pos(3.05f, 0.05f, 0.05f);
        auto frame1 = MakePointCloud(queue, {dynamic_pos, wall_pos});
        map.add_point_cloud(frame1, Eigen::Isometry3f::Identity());

        EXPECT_EQ(map.storage_stats().num_voxels, 2U);
        EXPECT_GT(map.voxel_probability(dynamic_pos), 0.5f);
        EXPECT_GT(map.voxel_probability(wall_pos), 0.5f);

        // Frames 2..5: only the background wall is observed; rays pass through dynamic_pos.
        auto background_only = MakePointCloud(queue, {wall_pos});
        for (int i = 0; i < 4; ++i) {
            map.add_point_cloud(background_only, Eigen::Isometry3f::Identity());
        }

        // Empty intermediate cells must never be inserted; only the 2 hit voxels remain stored.
        EXPECT_EQ(map.storage_stats().num_voxels, 2U);
        EXPECT_NEAR(map.voxel_probability(Eigen::Vector3f(0.45f, 0.05f, 0.05f)), 0.5f, 1e-5f);
        EXPECT_NEAR(map.voxel_probability(Eigen::Vector3f(2.05f, 0.05f, 0.05f)), 0.5f, 1e-5f);

        // The dynamic voxel has been carved below occupancy threshold while the wall stays occupied.
        EXPECT_LT(map.voxel_probability(dynamic_pos), 0.5f);
        EXPECT_GT(map.voxel_probability(wall_pos), 0.5f);

        sycl_points::PointCloudShared extracted(queue);
        map.extract_all_points(extracted);
        ASSERT_EQ(extracted.size(), 1U);
        EXPECT_NEAR(extracted.points->at(0).x(), wall_pos.x(), 1e-4f);
        EXPECT_NEAR(extracted.points->at(0).y(), wall_pos.y(), 1e-4f);
        EXPECT_NEAR(extracted.points->at(0).z(), wall_pos.z(), 1e-4f);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}
