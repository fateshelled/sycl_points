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

std::vector<Eigen::Vector3f> MakeWall() {
    std::vector<Eigen::Vector3f> positions;
    positions.reserve(100);
    for (int i = 0; i < 100; ++i) {
        positions.emplace_back(0.0f, 0.2f * static_cast<float>(i), 0.0f);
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
        const auto wall = MakeWall();

        for (int i = 0; i < 6; ++i) {
            auto cloud = MakePointCloud(queue, wall);
            Eigen::Isometry3f T_odom_lidar = Eigen::Isometry3f::Identity();
            T_odom_lidar.translation() = Eigen::Vector3f(0.5f * static_cast<float>(i), 0.0f, 0.0f);
            mapping.add_scan(cloud, T_odom_lidar, static_cast<uint64_t>(i), 1.0 + 0.1 * i);
        }
        mapping.flush();

        ASSERT_GE(mapping.submaps().size(), 2U);
        EXPECT_TRUE(mapping.submaps()[0].finalized);
        EXPECT_TRUE(mapping.submaps()[0].has_T_map);
        EXPECT_GT(mapping.submaps()[0].num_points, 0U);
        EXPECT_GE(mapping.finalized_submap_count(), 2U);

        ASSERT_GE(mapping.edges().size(), 1U);
        const auto& edge = mapping.edges().front();
        EXPECT_EQ(edge.from, 0U);
        EXPECT_EQ(edge.to, 1U);
        EXPECT_TRUE(edge.verified == (edge.kind == sycl_points::pipeline::MappingEdge::Kind::GICP));
        EXPECT_TRUE(edge.Z.matrix().allFinite());

        sycl_points::PointCloudShared map_cloud(queue);
        EXPECT_TRUE(mapping.build_map_cloud(map_cloud, 0.2f));
        EXPECT_GT(map_cloud.size(), 0U);
        EXPECT_TRUE(map_cloud.has_cov());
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
        const auto wall = MakeWall();
        for (int i = 0; i < 6; ++i) {
            auto cloud = MakePointCloud(queue, wall);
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
