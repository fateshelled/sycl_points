#include <gtest/gtest.h>

#include <Eigen/Geometry>
#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

#include "sycl_points/pipeline/global_mapping.hpp"
#include "sycl_points/points/point_cloud.hpp"
#include "sycl_points/points/types.hpp"
#include "sycl_points/utils/sycl_utils.hpp"

namespace {

sycl_points::PointCloudShared MakePointCloud(const sycl_points::sycl_utils::DeviceQueue& queue,
                                             const std::vector<Eigen::Vector3f>& positions) {
    sycl_points::PointCloudCPU cpu_cloud;
    cpu_cloud.points->resize(positions.size());
    for (size_t i = 0; i < positions.size(); ++i) {
        const Eigen::Vector3f& position = positions[i];
        (*cpu_cloud.points)[i] = sycl_points::PointType(position.x(), position.y(), position.z(), 1.0f);
    }
    return sycl_points::PointCloudShared(queue, cpu_cloud);
}

std::vector<Eigen::Vector3f> MakeScene(const float sensor_x) {
    // Two static walls at world x = 0 and x = 4 m. Their fixed separation makes the
    // translation along x observable by GICP while the planar normals stay parallel.
    std::vector<Eigen::Vector3f> positions;
    positions.reserve(200);
    for (int wall = 0; wall < 2; ++wall) {
        const float world_x = wall == 0 ? 0.0f : 4.0f;
        for (int i = 0; i < 10; ++i) {
            for (int j = 0; j < 10; ++j) {
                positions.emplace_back(world_x - sensor_x, 0.2f * static_cast<float>(i) - 1.0f,
                                       0.2f * static_cast<float>(j));
            }
        }
    }
    return positions;
}

sycl_points::pipeline::GlobalMappingParams MakeTestParams(const std::string& output_directory = std::string()) {
    sycl_points::pipeline::GlobalMappingParams params;
    params.voxel_size = 0.2f;
    params.initial_capacity = 30029U;
    params.free_space_updates_enabled = false;
    params.submap_restart_load_factor = 0.005f;
    params.overlap_frames = 2U;
    params.registration_voxel_size = 0.4f;
    params.output_directory = output_directory;
    return params;
}

}  // namespace

TEST(GlobalMappingTest, SplitsSubmapsAndConnectsAdjacentEdges) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        sycl_points::pipeline::GlobalMapping mapping(queue, MakeTestParams());
        EXPECT_FALSE(mapping.map_to_odom().has_value());

        Eigen::Isometry3f T_odom_S0 = Eigen::Isometry3f::Identity();
        T_odom_S0.linear() = Eigen::AngleAxisf(0.4f, Eigen::Vector3f::UnitZ()).toRotationMatrix();
        T_odom_S0.translation() = Eigen::Vector3f(10.0f, -2.0f, 3.0f);

        for (int i = 0; i < 6; ++i) {
            auto cloud = MakePointCloud(queue, MakeScene(0.5f * static_cast<float>(i)));
            const Eigen::Isometry3f T_odom_lidar =
                T_odom_S0 * Eigen::Translation3f(0.5f * static_cast<float>(i), 0.0f, 0.0f);
            mapping.add_scan(cloud, T_odom_lidar, static_cast<uint64_t>(i), 1.0 + 0.1 * i);
            const auto correction = mapping.map_to_odom();
            ASSERT_TRUE(correction.has_value());
            if (i == 0) {
                EXPECT_TRUE(correction->matrix().isApprox(Eigen::Matrix4f::Identity(), 1e-5f));
            }
            const auto& active = mapping.submaps().back();
            EXPECT_TRUE((*correction * active.T_odom_S).matrix().isApprox(active.T_map_S.matrix(), 1e-5f));
        }
        mapping.flush();
        EXPECT_FALSE(mapping.map_to_odom().has_value());

        ASSERT_GE(mapping.submaps().size(), 2U);
        EXPECT_TRUE(mapping.submaps()[0].finalized);
        EXPECT_TRUE(mapping.submaps()[0].has_T_map);
        EXPECT_GT(mapping.submaps()[0].num_points, 0U);
        EXPECT_GE(mapping.finalized_submap_count(), 2U);
        EXPECT_TRUE(mapping.submaps()[0].T_map_S.matrix().isApprox(T_odom_S0.matrix(), 1e-5f));

        ASSERT_GE(mapping.edges().size(), 1U);
        const auto& edge = mapping.edges().front();
        EXPECT_EQ(edge.from, 0U);
        EXPECT_EQ(edge.to, 1U);
        // The corrected GICP direction must be accepted, not silently replaced by the odometry fallback.
        EXPECT_EQ(edge.kind, sycl_points::pipeline::MappingEdge::Kind::GICP);
        EXPECT_TRUE(edge.verified);
        EXPECT_TRUE(edge.Z.matrix().allFinite());
        // Submap 1 starts at scan 1 (0.5 m ahead), so the chain must place it at +0.5 m.
        EXPECT_NEAR(edge.Z.translation().x(), 0.5f, 0.1f);
        EXPECT_TRUE(mapping.submaps()[1].T_map_S.matrix().isApprox((T_odom_S0 * edge.Z).matrix(), 1e-5f));

        sycl_points::PointCloudShared map_cloud(queue);
        EXPECT_TRUE(mapping.build_map_cloud(map_cloud, 0.2f));
        EXPECT_GT(map_cloud.size(), 0U);
        EXPECT_TRUE(map_cloud.has_cov());
        for (const auto& point : *map_cloud.points) {
            EXPECT_GT(point.z(), 2.0f);
        }
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(GlobalMappingTest, SavesSubmapPointCloudAndMetadata) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        const auto output_directory = std::filesystem::temp_directory_path() / "sycl_points_global_mapping_test";
        std::error_code ec;
        std::filesystem::remove_all(output_directory, ec);

        sycl_points::pipeline::GlobalMapping mapping(queue, MakeTestParams(output_directory.string()));
        for (int i = 0; i < 6; ++i) {
            auto cloud = MakePointCloud(queue, MakeScene(0.5f * static_cast<float>(i)));
            Eigen::Isometry3f T_odom_lidar = Eigen::Isometry3f::Identity();
            T_odom_lidar.translation() = Eigen::Vector3f(0.5f * static_cast<float>(i), 0.0f, 0.0f);
            mapping.add_scan(cloud, T_odom_lidar, static_cast<uint64_t>(i), 1.0 + 0.1 * i);
        }
        mapping.flush();

        EXPECT_TRUE(std::filesystem::exists(output_directory / "submap_000000.pcd"));
        EXPECT_TRUE(std::filesystem::exists(output_directory / "submap_000000.json"));

        std::filesystem::remove_all(output_directory, ec);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}
