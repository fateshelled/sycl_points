#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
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
    params.submap_restart_load_capacity = 150U;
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
        EXPECT_TRUE(edge.has_gicp_information);
        EXPECT_TRUE(edge.information.allFinite());
        EXPECT_TRUE(edge.information.isApprox(edge.information.transpose(), 1e-9));
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> eig(edge.information);
        EXPECT_GT(eig.eigenvalues().minCoeff(), 0.0);
        EXPECT_GT(eig.eigenvalues().maxCoeff(), 0.0);
        EXPECT_TRUE(edge.Z.matrix().allFinite());
        // Submap 1 starts at scan 1 (0.5 m ahead), so the chain must place it at +0.5 m.
        EXPECT_NEAR(edge.Z.translation().x(), 0.5f, 0.1f);
        EXPECT_TRUE(mapping.submaps()[1].T_map_S.matrix().isApprox((T_odom_S0 * edge.Z).matrix(), 1e-4f));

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

        auto params = MakeTestParams(output_directory.string());
        params.async_submap_pcd = true;
        sycl_points::pipeline::GlobalMapping mapping(queue, params);
        for (int i = 0; i < 6; ++i) {
            auto cloud = MakePointCloud(queue, MakeScene(0.5f * static_cast<float>(i)));
            Eigen::Isometry3f T_odom_lidar = Eigen::Isometry3f::Identity();
            T_odom_lidar.translation() = Eigen::Vector3f(0.5f * static_cast<float>(i), 0.0f, 0.0f);
            mapping.add_scan(cloud, T_odom_lidar, static_cast<uint64_t>(i), 1.0 + 0.1 * i);
        }
        // Drive persistence explicitly before flush().
        while (mapping.process_next_submap_write()) {
        }
        EXPECT_FALSE(mapping.has_pending_submap_writes());
        mapping.flush();

        EXPECT_TRUE(std::filesystem::exists(output_directory / "submap_000000.pcd"));
        EXPECT_TRUE(std::filesystem::exists(output_directory / "submap_000000.json"));

        std::ifstream json_file(output_directory / "submap_000000.json");
        std::stringstream buffer;
        buffer << json_file.rdbuf();
        const std::string json_text = buffer.str();
        EXPECT_NE(json_text.find("\"has_gicp_information\""), std::string::npos);
        EXPECT_NE(json_text.find("\"information\""), std::string::npos);

        std::filesystem::remove_all(output_directory, ec);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(GlobalMappingTest, OptimizesPoseGraphOnLoopEdgeAndUpdatesMapAndMetadata) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        const auto output_directory =
            std::filesystem::temp_directory_path() / "sycl_points_global_mapping_loop_opt_test";
        std::error_code ec;
        std::filesystem::remove_all(output_directory, ec);

        auto params = MakeTestParams(output_directory.string());
        // Keep tight adjacent threshold (0.5 m) and verify loop edges use loop-specific limits.
        params.registration_max_translation_change = 0.5f;
        params.loop_max_translation_change = 5.0f;
        sycl_points::pipeline::GlobalMapping mapping(queue, params);

        for (int i = 0; i < 12 && mapping.finalized_submap_count() < 3U; ++i) {
            auto cloud = MakePointCloud(queue, MakeScene(0.5f * static_cast<float>(i)));
            Eigen::Isometry3f T_odom_lidar = Eigen::Isometry3f::Identity();
            T_odom_lidar.translation() = Eigen::Vector3f(0.5f * static_cast<float>(i), 0.0f, 0.0f);
            mapping.add_scan(cloud, T_odom_lidar, static_cast<uint64_t>(i), 1.0 + 0.1 * i);
        }
        ASSERT_GE(mapping.finalized_submap_count(), 3U);

        // Register a verified GICP loop edge between submap 0 and submap 2 with >0.5 m initial error
        // (would be rejected by adjacent registration_max_translation_change=0.5f, accepted by loop limit).
        const Eigen::Isometry3f T_0_2_true = mapping.submaps()[0].T_map_S.inverse() * mapping.submaps()[2].T_map_S;
        Eigen::Isometry3f T_0_2_guess = T_0_2_true;
        T_0_2_guess.translation().x() += 0.65f;
        const auto reg_loop = mapping.register_and_add_loop_edge(0U, 2U, T_0_2_guess, true);
        ASSERT_TRUE(reg_loop.has_value());
        EXPECT_EQ(reg_loop->kind, sycl_points::pipeline::MappingEdge::Kind::LoopGICP);
        EXPECT_TRUE(reg_loop->verified);
        EXPECT_TRUE(reg_loop->has_gicp_information);
        EXPECT_GT(reg_loop->translation_change, 0.5f);
        EXPECT_NEAR(reg_loop->Z.translation().x(), T_0_2_true.translation().x(), 0.1f);
        EXPECT_TRUE(mapping.last_optimization_result().valid());

        // Re-optimizing without pose changes must not spuriously bump graph_revision().
        const uint64_t rev_stable = mapping.graph_revision();
        const auto noop_res = mapping.optimize_pose_graph();
        EXPECT_TRUE(noop_res.valid());
        EXPECT_EQ(mapping.graph_revision(), rev_stable);

        // Add a strong loop edge pulling submap 2 by +0.20 m along X while an active submap is in
        // its overlap window (not yet connected by any edge), and verify active submap propagation.
        const Eigen::Isometry3f before_s1 = mapping.submaps()[1].T_map_S;
        const Eigen::Isometry3f before_s2 = mapping.submaps()[2].T_map_S;
        const Eigen::Isometry3f before_active = mapping.submaps().back().T_map_S;
        Eigen::Isometry3f Z_pull = before_s2;
        Z_pull.translation().x() += 0.20f;
        const Eigen::Matrix<double, 6, 6> strong_info =
            sycl_points::algorithms::graph::PoseGraphSolver::make_diagonal_information(1e-3, 1e-3);

        const uint64_t rev_before_pull = mapping.graph_revision();
        // Unfinalized active submap or invalid (negative/zero) information matrices must be rejected.
        const size_t active_id = mapping.submaps().size() - 1U;
        ASSERT_FALSE(mapping.submaps()[active_id].finalized);
        EXPECT_FALSE(mapping.add_loop_edge(0U, active_id, Z_pull, strong_info, true));
        EXPECT_FALSE(mapping.register_and_add_loop_edge(0U, active_id, Z_pull, true).has_value());
        EXPECT_FALSE(mapping.add_loop_edge(0U, 2U, Z_pull, -0.5 * Eigen::Matrix<double, 6, 6>::Identity(), true));
        EXPECT_FALSE(mapping.add_loop_edge(0U, 2U, Z_pull, Eigen::Matrix<double, 6, 6>::Zero(), true));
        EXPECT_EQ(mapping.graph_revision(), rev_before_pull);

        EXPECT_TRUE(mapping.add_loop_edge(0U, 2U, Z_pull, strong_info, true));
        EXPECT_EQ(mapping.graph_revision(), rev_before_pull + 1U);
        EXPECT_TRUE(mapping.last_optimization_result().valid());
        EXPECT_TRUE(mapping.last_optimization_result().converged);

        // Anchor submap 0 stays fixed; intermediate and active submaps move smoothly toward the loop constraint.
        EXPECT_TRUE(mapping.submaps()[0].T_map_S.matrix().isApprox(Eigen::Matrix4f::Identity(), 1e-5f));
        EXPECT_GT(mapping.submaps()[1].T_map_S.translation().x(), before_s1.translation().x() + 0.01f);
        EXPECT_GT(mapping.submaps()[2].T_map_S.translation().x(), before_s2.translation().x() + 0.05f);
        EXPECT_GT(mapping.submaps().back().T_map_S.translation().x(), before_active.translation().x() + 0.05f);

        const auto correction = mapping.map_to_odom();
        ASSERT_TRUE(correction.has_value());
        const auto& active = mapping.submaps().back();
        EXPECT_TRUE((*correction * active.T_odom_S).matrix().isApprox(active.T_map_S.matrix(), 1e-4f));

        mapping.flush();
        EXPECT_EQ(mapping.graph_revision(), rev_before_pull + 1U);

        std::ifstream json_s2(output_directory / "submap_000002.json");
        ASSERT_TRUE(json_s2.is_open());
        std::stringstream buffer;
        buffer << json_s2.rdbuf();
        const std::string json_text = buffer.str();
        EXPECT_NE(json_text.find("\"loop_gicp\""), std::string::npos);
        EXPECT_NE(json_text.find("\"information\""), std::string::npos);

        std::filesystem::remove_all(output_directory, ec);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(GlobalMappingTest, RejectsLoopEdgeWithoutValidGicpInformation) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        auto params = MakeTestParams();
        // Permissive thresholds so only the missing GICP Hessian / zero inliers rejects the bad guess.
        params.loop_inlier_ratio_threshold = 0.0f;
        params.loop_max_translation_change = 100.0f;
        params.loop_max_rotation_change_deg = 180.0f;
        sycl_points::pipeline::GlobalMapping mapping(queue, params);

        for (int i = 0; i < 12 && mapping.finalized_submap_count() < 3U; ++i) {
            auto cloud = MakePointCloud(queue, MakeScene(0.5f * static_cast<float>(i)));
            Eigen::Isometry3f T_odom_lidar = Eigen::Isometry3f::Identity();
            T_odom_lidar.translation() = Eigen::Vector3f(0.5f * static_cast<float>(i), 0.0f, 0.0f);
            mapping.add_scan(cloud, T_odom_lidar, static_cast<uint64_t>(i), 1.0 + 0.1 * i);
        }
        ASSERT_GE(mapping.finalized_submap_count(), 3U);

        const size_t edges_before = mapping.edges().size();
        Eigen::Isometry3f far_guess = Eigen::Isometry3f::Identity();
        far_guess.translation() = Eigen::Vector3f(50.0f, 50.0f, 50.0f);
        EXPECT_FALSE(mapping.register_and_add_loop_edge(0U, 2U, far_guess, true).has_value());
        EXPECT_EQ(mapping.edges().size(), edges_before);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(GlobalMappingTest, BoxFilterRemovesOutOfRangeScanPoints) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        auto params = MakeTestParams();
        params.scan_box_filter.enable = true;
        params.scan_box_filter.min = 0.5f;
        params.scan_box_filter.max = 10.0f;
        sycl_points::pipeline::GlobalMapping mapping(queue, params);

        auto positions = MakeScene(-1.0f);  // x in {1.0, 5.0}, y in [-1.0, 0.8], z in [0.0, 1.8]
        positions.emplace_back(0.1f, -0.2f, 0.1f);
        positions.emplace_back(12.0f, 0.0f, 0.0f);
        positions.emplace_back(std::numeric_limits<float>::quiet_NaN(), 1.0f, 1.0f);
        auto cloud = MakePointCloud(queue, positions);

        Eigen::Isometry3f T_odom_lidar = Eigen::Isometry3f::Identity();
        T_odom_lidar.linear() = Eigen::AngleAxisf(0.4f, Eigen::Vector3f::UnitZ()).toRotationMatrix();
        T_odom_lidar.translation() = Eigen::Vector3f(50.0f, -30.0f, 10.0f);

        mapping.add_scan(cloud, T_odom_lidar, 0U, 1.0);
        mapping.flush();

        sycl_points::PointCloudShared map_cloud(queue);
        ASSERT_TRUE(mapping.build_map_cloud(map_cloud, 0.0f));
        ASSERT_GT(map_cloud.size(), 0U);

        const Eigen::Isometry3f T_lidar_map = T_odom_lidar.inverse();
        for (const auto& point : *map_cloud.points) {
            ASSERT_TRUE(point.head<3>().allFinite());
            const Eigen::Vector3f p_lidar = T_lidar_map * point.head<3>();
            const float linf = p_lidar.cwiseAbs().maxCoeff();
            EXPECT_GE(linf, 0.5f - 1e-3f);
            EXPECT_LE(linf, 10.0f + 1e-3f);
        }
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(GlobalMappingTest, BoxFilterDisabledRetainsAllFiniteScanPoints) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        auto params = MakeTestParams();
        params.scan_box_filter.enable = false;
        params.scan_box_filter.min = 0.5f;
        params.scan_box_filter.max = 10.0f;
        sycl_points::pipeline::GlobalMapping mapping(queue, params);

        auto positions = MakeScene(-1.0f);
        const Eigen::Vector3f near_pt(0.1f, 0.0f, 0.0f);
        const Eigen::Vector3f far_pt(12.0f, 0.0f, 0.0f);
        positions.push_back(near_pt);
        positions.push_back(far_pt);
        positions.emplace_back(std::numeric_limits<float>::quiet_NaN(), 1.0f, 1.0f);
        auto cloud = MakePointCloud(queue, positions);

        Eigen::Isometry3f T_odom_lidar = Eigen::Isometry3f::Identity();
        T_odom_lidar.linear() = Eigen::AngleAxisf(0.4f, Eigen::Vector3f::UnitZ()).toRotationMatrix();
        T_odom_lidar.translation() = Eigen::Vector3f(50.0f, -30.0f, 10.0f);

        mapping.add_scan(cloud, T_odom_lidar, 0U, 1.0);
        mapping.flush();

        sycl_points::PointCloudShared map_cloud(queue);
        ASSERT_TRUE(mapping.build_map_cloud(map_cloud, 0.0f));
        ASSERT_GT(map_cloud.size(), 0U);

        const Eigen::Isometry3f T_lidar_map = T_odom_lidar.inverse();
        bool found_near = false;
        bool found_far = false;
        for (const auto& point : *map_cloud.points) {
            ASSERT_TRUE(point.head<3>().allFinite());
            const Eigen::Vector3f p_lidar = T_lidar_map * point.head<3>();
            if ((p_lidar - near_pt).norm() < params.voxel_size) {
                found_near = true;
            }
            if ((p_lidar - far_pt).norm() < params.voxel_size) {
                found_far = true;
            }
        }
        EXPECT_TRUE(found_near);
        EXPECT_TRUE(found_far);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(GlobalMappingTest, BoxFilterAllPointsFilteredSkipsScanSafely) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        auto params = MakeTestParams();
        params.scan_box_filter.enable = true;
        params.scan_box_filter.min = 0.5f;
        params.scan_box_filter.max = 10.0f;
        sycl_points::pipeline::GlobalMapping mapping(queue, params);

        auto out_of_range =
            MakePointCloud(queue, {Eigen::Vector3f(0.1f, 0.0f, 0.0f), Eigen::Vector3f(20.0f, 0.0f, 0.0f),
                                   Eigen::Vector3f(std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f)});
        EXPECT_NO_THROW(mapping.add_scan(out_of_range, Eigen::Isometry3f::Identity(), 0U, 1.0));
        EXPECT_TRUE(mapping.submaps().empty());
        EXPECT_FALSE(mapping.map_to_odom().has_value());

        auto valid_cloud = MakePointCloud(queue, MakeScene(-1.0f));
        mapping.add_scan(valid_cloud, Eigen::Isometry3f::Identity(), 1U, 1.1);
        EXPECT_EQ(mapping.submaps().size(), 1U);
        mapping.flush();
        EXPECT_EQ(mapping.finalized_submap_count(), 1U);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(GlobalMappingTest, RejectsInvalidBoxFilterParams) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        {
            auto params = MakeTestParams();
            params.scan_box_filter = {true, -0.1f, 10.0f};
            EXPECT_THROW(sycl_points::pipeline::GlobalMapping(queue, params), std::invalid_argument);
        }
        {
            auto params = MakeTestParams();
            params.scan_box_filter = {true, 0.0f, 0.0f};
            EXPECT_THROW(sycl_points::pipeline::GlobalMapping(queue, params), std::invalid_argument);
        }
        {
            auto params = MakeTestParams();
            params.scan_box_filter = {true, 5.0f, 5.0f};
            EXPECT_THROW(sycl_points::pipeline::GlobalMapping(queue, params), std::invalid_argument);
        }
        {
            auto params = MakeTestParams();
            params.scan_box_filter = {true, 10.0f, 5.0f};
            EXPECT_THROW(sycl_points::pipeline::GlobalMapping(queue, params), std::invalid_argument);
        }
        {
            auto params = MakeTestParams();
            params.scan_box_filter = {true, std::numeric_limits<float>::quiet_NaN(), 10.0f};
            EXPECT_THROW(sycl_points::pipeline::GlobalMapping(queue, params), std::invalid_argument);
        }
        {
            auto params = MakeTestParams();
            params.scan_box_filter = {true, 0.5f, std::numeric_limits<float>::infinity()};
            EXPECT_THROW(sycl_points::pipeline::GlobalMapping(queue, params), std::invalid_argument);
        }
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(GlobalMappingTest, SkipsRegistrationDownsamplingWhenVoxelSizeMatchesSubmap) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        auto params = MakeTestParams();
        params.registration_voxel_size = params.voxel_size;
        sycl_points::pipeline::GlobalMapping mapping(queue, params);

        for (int i = 0; i < 12 && mapping.finalized_submap_count() < 3U; ++i) {
            auto cloud = MakePointCloud(queue, MakeScene(0.5f * static_cast<float>(i)));
            Eigen::Isometry3f T_odom_lidar = Eigen::Isometry3f::Identity();
            T_odom_lidar.translation() = Eigen::Vector3f(0.5f * static_cast<float>(i), 0.0f, 0.0f);
            mapping.add_scan(cloud, T_odom_lidar, static_cast<uint64_t>(i), 1.0 + 0.1 * i);
        }
        ASSERT_GE(mapping.finalized_submap_count(), 3U);
        ASSERT_GE(mapping.edges().size(), 1U);

        const auto& edge = mapping.edges().front();
        EXPECT_EQ(edge.kind, sycl_points::pipeline::MappingEdge::Kind::GICP);
        EXPECT_TRUE(edge.verified);
        EXPECT_TRUE(edge.has_gicp_information);
        EXPECT_NEAR(edge.Z.translation().x(), 0.5f, 0.1f);
        EXPECT_TRUE(edge.information.allFinite());
        EXPECT_TRUE(edge.information.isApprox(edge.information.transpose(), 1e-9));
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> eig(edge.information);
        EXPECT_GT(eig.eigenvalues().minCoeff(), 0.0);

        const Eigen::Isometry3f T_0_2_true = mapping.submaps()[0].T_map_S.inverse() * mapping.submaps()[2].T_map_S;
        Eigen::Isometry3f T_0_2_guess = T_0_2_true;
        T_0_2_guess.translation().x() += 0.3f;
        const auto loop_edge = mapping.register_and_add_loop_edge(0U, 2U, T_0_2_guess, true);
        ASSERT_TRUE(loop_edge.has_value());
        EXPECT_EQ(loop_edge->kind, sycl_points::pipeline::MappingEdge::Kind::LoopGICP);
        EXPECT_TRUE(loop_edge->verified);
        EXPECT_TRUE(loop_edge->has_gicp_information);
        EXPECT_NEAR(loop_edge->Z.translation().x(), T_0_2_true.translation().x(), 0.1f);
        EXPECT_EQ(mapping.submaps()[2].registration_cloud, mapping.submaps()[2].cloud);
        EXPECT_NE(mapping.submaps()[2].registration_kdtree, nullptr);

        mapping.flush();
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(GlobalMappingTest, ReusesCachedRegistrationCloudAndKDTreeForLoopTargets) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        const auto params = MakeTestParams();  // voxel_size = 0.2f, registration_voxel_size = 0.4f
        sycl_points::pipeline::GlobalMapping mapping(queue, params);

        for (int i = 0; i < 12 && mapping.finalized_submap_count() < 3U; ++i) {
            auto cloud = MakePointCloud(queue, MakeScene(0.5f * static_cast<float>(i)));
            Eigen::Isometry3f T_odom_lidar = Eigen::Isometry3f::Identity();
            T_odom_lidar.translation() = Eigen::Vector3f(0.5f * static_cast<float>(i), 0.0f, 0.0f);
            mapping.add_scan(cloud, T_odom_lidar, static_cast<uint64_t>(i), 1.0 + 0.1 * i);
        }
        ASSERT_GE(mapping.finalized_submap_count(), 3U);
        EXPECT_EQ(mapping.submaps()[2].registration_kdtree, nullptr);

        const Eigen::Isometry3f T_0_2_true = mapping.submaps()[0].T_map_S.inverse() * mapping.submaps()[2].T_map_S;
        Eigen::Isometry3f T_0_2_guess = T_0_2_true;
        T_0_2_guess.translation().x() += 0.3f;
        const auto loop_0_2 = mapping.register_and_add_loop_edge(0U, 2U, T_0_2_guess, false);
        ASSERT_TRUE(loop_0_2.has_value());
        EXPECT_TRUE(loop_0_2->verified);

        const auto cached_cloud = mapping.submaps()[2].registration_cloud;
        const auto cached_tree = mapping.submaps()[2].registration_kdtree;
        ASSERT_NE(cached_cloud, nullptr);
        EXPECT_NE(cached_cloud, mapping.submaps()[2].cloud);
        ASSERT_NE(cached_tree, nullptr);

        const Eigen::Isometry3f T_1_2_true = mapping.submaps()[1].T_map_S.inverse() * mapping.submaps()[2].T_map_S;
        Eigen::Isometry3f T_1_2_guess = T_1_2_true;
        T_1_2_guess.translation().x() += 0.3f;
        const auto loop_1_2 = mapping.register_and_add_loop_edge(1U, 2U, T_1_2_guess, true);
        ASSERT_TRUE(loop_1_2.has_value());
        EXPECT_TRUE(loop_1_2->verified);
        EXPECT_EQ(mapping.submaps()[2].registration_cloud, cached_cloud);
        EXPECT_EQ(mapping.submaps()[2].registration_kdtree, cached_tree);

        mapping.flush();
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(GlobalMappingTest, CompactsFinalizedSubmapCloudCapacity) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        auto params = MakeTestParams();
        params.free_space_updates_enabled = true;
        params.submap_restart_load_capacity = 150U;
        params.overlap_frames = 2U;
        sycl_points::pipeline::GlobalMapping mapping(queue, params);

        for (int i = 0; i < 6; ++i) {
            auto cloud = MakePointCloud(queue, MakeScene(0.5f * static_cast<float>(i)));
            Eigen::Isometry3f T_odom_lidar = Eigen::Isometry3f::Identity();
            T_odom_lidar.translation() = Eigen::Vector3f(0.5f * static_cast<float>(i), 0.0f, 0.0f);
            mapping.add_scan(cloud, T_odom_lidar, static_cast<uint64_t>(i), 1.0 + 0.1 * i);
        }
        mapping.flush();

        ASSERT_GE(mapping.submaps().size(), 2U);
        for (const auto& record : mapping.submaps()) {
            ASSERT_TRUE(record.finalized);
            ASSERT_NE(record.cloud, nullptr);
            ASSERT_GT(record.cloud->size(), 0U);
            EXPECT_EQ(record.cloud->points->capacity(), record.cloud->size());
            EXPECT_EQ(record.cloud->covs->capacity(), record.cloud->size());
            EXPECT_EQ(record.cloud->rgb->capacity(), 0U);
            EXPECT_EQ(record.cloud->intensities->capacity(), 0U);
        }
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(GlobalMappingTest, MultiHopAdjacentEdgesDefaultOneHopOnly) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        auto params = MakeTestParams();
        params.adjacent_max_gap = 1U;
        sycl_points::pipeline::GlobalMapping mapping(queue, params);

        for (int i = 0; i < 12 && mapping.finalized_submap_count() < 3U; ++i) {
            auto cloud = MakePointCloud(queue, MakeScene(0.5f * static_cast<float>(i)));
            Eigen::Isometry3f T_odom_lidar = Eigen::Isometry3f::Identity();
            T_odom_lidar.translation() = Eigen::Vector3f(0.5f * static_cast<float>(i), 0.0f, 0.0f);
            mapping.add_scan(cloud, T_odom_lidar, static_cast<uint64_t>(i), 1.0 + 0.1 * i);
        }
        mapping.flush();

        ASSERT_GE(mapping.finalized_submap_count(), 3U);
        for (const auto& edge : mapping.edges()) {
            const size_t gap = edge.to >= edge.from ? (edge.to - edge.from) : (edge.from - edge.to);
            EXPECT_EQ(gap, 1U);
        }
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(GlobalMappingTest, MultiHopAdjacentEdgesConnectOptimizeAndSkipFallback) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        // Compare 2-hop edge information with and without fallback prior:
        // Use identical scenes so 2-hop pairs pass GICP with valid information.
        auto params = MakeTestParams();
        params.adjacent_max_gap = 2U;
        params.adjacent_max_distance = 10.0f;
        sycl_points::pipeline::GlobalMapping mapping(queue, params);

        for (int i = 0; i < 16 && mapping.finalized_submap_count() < 4U; ++i) {
            auto cloud = MakePointCloud(queue, MakeScene(0.5f * static_cast<float>(i)));
            Eigen::Isometry3f T_odom_lidar = Eigen::Isometry3f::Identity();
            T_odom_lidar.translation() = Eigen::Vector3f(0.5f * static_cast<float>(i), 0.0f, 0.0f);
            mapping.add_scan(cloud, T_odom_lidar, static_cast<uint64_t>(i), 1.0 + 0.1 * i);
        }
        mapping.flush();

        ASSERT_GE(mapping.finalized_submap_count(), 3U);
        size_t multihop_count = 0U;
        const auto fallback_info = sycl_points::algorithms::graph::PoseGraphSolver::make_diagonal_information(
            static_cast<double>(params.odom_fallback_sigma_rotation),
            static_cast<double>(params.odom_fallback_sigma_translation));
        for (const auto& edge : mapping.edges()) {
            const size_t gap = edge.to >= edge.from ? (edge.to - edge.from) : (edge.from - edge.to);
            if (gap >= 2U) {
                ++multihop_count;
                EXPECT_EQ(edge.kind, sycl_points::pipeline::MappingEdge::Kind::GICP);
                EXPECT_TRUE(edge.verified);
                EXPECT_TRUE(edge.has_gicp_information);
                EXPECT_TRUE(edge.information.allFinite());
                EXPECT_TRUE(edge.information.isApprox(edge.information.transpose(), 1e-8));
                // Without fallback prior, degenerate axes of the two-wall scene stay strictly below fallback_info
                // on at least one direction or do not include the added prior.
                const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> eig_diff(
                    edge.information - fallback_info);
                EXPECT_LT(eig_diff.eigenvalues().minCoeff(), 0.0);
            }
        }
        EXPECT_GE(multihop_count, 1U);
        EXPECT_TRUE(mapping.last_optimization_result().valid());

        // Distance filter smaller than 2-hop separation must skip 2-hop edges without adding OdomFallback.
        auto filtered_params = MakeTestParams();
        filtered_params.adjacent_max_gap = 2U;
        filtered_params.adjacent_max_distance = 0.01f;
        sycl_points::pipeline::GlobalMapping filtered(queue, filtered_params);

        for (int i = 0; i < 16 && filtered.finalized_submap_count() < 4U; ++i) {
            auto cloud = MakePointCloud(queue, MakeScene(0.5f * static_cast<float>(i)));
            Eigen::Isometry3f T_odom_lidar = Eigen::Isometry3f::Identity();
            T_odom_lidar.translation() = Eigen::Vector3f(0.5f * static_cast<float>(i), 0.0f, 0.0f);
            filtered.add_scan(cloud, T_odom_lidar, static_cast<uint64_t>(i), 1.0 + 0.1 * i);
        }
        filtered.flush();

        for (const auto& edge : filtered.edges()) {
            const size_t gap = edge.to >= edge.from ? (edge.to - edge.from) : (edge.from - edge.to);
            EXPECT_EQ(gap, 1U);
        }
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(GlobalMappingTest, RejectsInvalidMultiHopAdjacentParams) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        {
            auto params = MakeTestParams();
            params.adjacent_max_gap = 0U;
            EXPECT_THROW(sycl_points::pipeline::GlobalMapping(queue, params), std::invalid_argument);
        }
        {
            auto params = MakeTestParams();
            params.adjacent_max_distance = -1.0f;
            EXPECT_THROW(sycl_points::pipeline::GlobalMapping(queue, params), std::invalid_argument);
        }
        {
            auto params = MakeTestParams();
            params.adjacent_max_distance = std::numeric_limits<float>::quiet_NaN();
            EXPECT_THROW(sycl_points::pipeline::GlobalMapping(queue, params), std::invalid_argument);
        }
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

namespace {

std::vector<Eigen::Vector3f> MakeShellScene(const float radius) {
    // 20 points arranged around the sensor at a fixed range so p75 == radius.
    std::vector<Eigen::Vector3f> positions;
    positions.reserve(20);
    for (int i = 0; i < 20; ++i) {
        const float angle = (2.0f * static_cast<float>(M_PI) * static_cast<float>(i)) / 20.0f;
        positions.emplace_back(radius * std::cos(angle), radius * std::sin(angle), 0.1f * static_cast<float>(i % 4));
    }
    return positions;
}

}  // namespace

TEST(GlobalMappingTest, AdaptiveDistanceRestartScalesWithSceneRange) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        auto make_params = []() {
            auto params = MakeTestParams();
            params.scan_box_filter.enable = false;
            params.submap_restart_load_capacity = 1000000U;
            params.submap_restart_range_ratio = 0.5f;
            params.submap_restart_min_distance = 1.0f;
            params.submap_restart_max_distance = 25.0f;
            params.submap_restart_max_rotation_deg = 0.0f;
            params.overlap_frames = 0U;
            return params;
        };

        // Indoor-like scene: p75 ~= 4 m -> adaptive threshold ~= 2 m.
        sycl_points::pipeline::GlobalMapping indoor(queue, make_params());
        for (int i = 0; i < 10; ++i) {
            auto cloud = MakePointCloud(queue, MakeShellScene(4.0f));
            Eigen::Isometry3f T_odom = Eigen::Isometry3f::Identity();
            T_odom.translation().x() = 1.0f * static_cast<float>(i);
            indoor.add_scan(cloud, T_odom, static_cast<uint64_t>(i), 1.0 + 0.1 * i);
        }
        ASSERT_GE(indoor.submaps().size(), 2U);
        EXPECT_EQ(indoor.submaps()[0].restart_reason, sycl_points::pipeline::SubmapRestartReason::DISTANCE);
        EXPECT_NEAR(indoor.submaps()[0].scene_range, 4.0f, 0.2f);
        EXPECT_NEAR(indoor.submaps()[0].restart_distance_threshold, 2.0f, 0.2f);
        EXPECT_GE(indoor.submaps()[0].travel_distance, indoor.submaps()[0].restart_distance_threshold - 1e-3f);

        // Outdoor-like scene: p75 ~= 24 m -> adaptive threshold ~= 12 m.
        sycl_points::pipeline::GlobalMapping outdoor(queue, make_params());
        for (int i = 0; i < 10; ++i) {
            auto cloud = MakePointCloud(queue, MakeShellScene(24.0f));
            Eigen::Isometry3f T_odom = Eigen::Isometry3f::Identity();
            T_odom.translation().x() = 1.0f * static_cast<float>(i);
            outdoor.add_scan(cloud, T_odom, static_cast<uint64_t>(i), 1.0 + 0.1 * i);
        }
        EXPECT_EQ(outdoor.submaps().size(), 1U);
        EXPECT_NEAR(outdoor.submaps()[0].scene_range, 24.0f, 0.5f);
        EXPECT_NEAR(outdoor.submaps()[0].restart_distance_threshold, 12.0f, 0.3f);

        for (int i = 10; i < 15; ++i) {
            auto cloud = MakePointCloud(queue, MakeShellScene(24.0f));
            Eigen::Isometry3f T_odom = Eigen::Isometry3f::Identity();
            T_odom.translation().x() = 1.0f * static_cast<float>(i);
            outdoor.add_scan(cloud, T_odom, static_cast<uint64_t>(i), 1.0 + 0.1 * i);
        }
        ASSERT_GE(outdoor.submaps().size(), 2U);
        EXPECT_EQ(outdoor.submaps()[0].restart_reason, sycl_points::pipeline::SubmapRestartReason::DISTANCE);
        EXPECT_GT(outdoor.submaps()[0].travel_distance, indoor.submaps()[0].travel_distance);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(GlobalMappingTest, AdaptiveDistanceRestartRespectsMinAndMaxClamps) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        auto params = MakeTestParams();
        params.scan_box_filter.enable = false;
        params.submap_restart_load_capacity = 1000000U;
        params.submap_restart_range_ratio = 0.5f;
        params.submap_restart_min_distance = 3.0f;
        params.submap_restart_max_distance = 6.0f;
        params.submap_restart_max_rotation_deg = 0.0f;
        params.overlap_frames = 0U;

        // Very narrow scene (radius=1 m, ratio*range=0.5 m) clamps to min_distance=3.0 m.
        sycl_points::pipeline::GlobalMapping narrow(queue, params);
        for (int i = 0; i < 6; ++i) {
            auto cloud = MakePointCloud(queue, MakeShellScene(1.0f));
            Eigen::Isometry3f T_odom = Eigen::Isometry3f::Identity();
            T_odom.translation().x() = 1.0f * static_cast<float>(i);
            narrow.add_scan(cloud, T_odom, static_cast<uint64_t>(i), 1.0 + 0.1 * i);
        }
        ASSERT_GE(narrow.submaps().size(), 2U);
        EXPECT_EQ(narrow.submaps()[0].restart_reason, sycl_points::pipeline::SubmapRestartReason::DISTANCE);
        EXPECT_FLOAT_EQ(narrow.submaps()[0].restart_distance_threshold, 3.0f);
        EXPECT_NEAR(narrow.submaps()[0].travel_distance, 3.0f, 1e-3f);

        // Very wide scene (radius=40 m, ratio*range=20 m) clamps to max_distance=6.0 m.
        sycl_points::pipeline::GlobalMapping wide(queue, params);
        for (int i = 0; i < 8; ++i) {
            auto cloud = MakePointCloud(queue, MakeShellScene(40.0f));
            Eigen::Isometry3f T_odom = Eigen::Isometry3f::Identity();
            T_odom.translation().x() = 1.0f * static_cast<float>(i);
            wide.add_scan(cloud, T_odom, static_cast<uint64_t>(i), 1.0 + 0.1 * i);
        }
        ASSERT_GE(wide.submaps().size(), 2U);
        EXPECT_EQ(wide.submaps()[0].restart_reason, sycl_points::pipeline::SubmapRestartReason::DISTANCE);
        EXPECT_FLOAT_EQ(wide.submaps()[0].restart_distance_threshold, 6.0f);
        EXPECT_NEAR(wide.submaps()[0].travel_distance, 6.0f, 1e-3f);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(GlobalMappingTest, RotationRestartSplitsSubmapAndCanBeDisabled) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        auto params = MakeTestParams();
        params.scan_box_filter.enable = false;
        params.submap_restart_load_capacity = 1000000U;
        params.submap_restart_range_ratio = 0.0f;
        params.submap_restart_max_rotation_deg = 60.0f;
        params.overlap_frames = 0U;

        sycl_points::pipeline::GlobalMapping mapping(queue, params);
        constexpr float kDegToRad = static_cast<float>(M_PI) / 180.0f;
        for (int i = 0; i < 5; ++i) {
            auto cloud = MakePointCloud(queue, MakeShellScene(5.0f));
            Eigen::Isometry3f T_odom = Eigen::Isometry3f::Identity();
            T_odom.linear() = Eigen::AngleAxisf(20.0f * static_cast<float>(i) * kDegToRad, Eigen::Vector3f::UnitZ())
                                  .toRotationMatrix();
            mapping.add_scan(cloud, T_odom, static_cast<uint64_t>(i), 1.0 + 0.1 * i);
        }
        ASSERT_GE(mapping.submaps().size(), 2U);
        EXPECT_EQ(mapping.submaps()[0].restart_reason, sycl_points::pipeline::SubmapRestartReason::ROTATION);
        EXPECT_NEAR(mapping.submaps()[0].rotation_deg, 60.0f, 0.5f);

        // With rotation trigger disabled (0.0f), pure rotation must not split the submap.
        params.submap_restart_max_rotation_deg = 0.0f;
        sycl_points::pipeline::GlobalMapping disabled(queue, params);
        for (int i = 0; i < 8; ++i) {
            auto cloud = MakePointCloud(queue, MakeShellScene(5.0f));
            Eigen::Isometry3f T_odom = Eigen::Isometry3f::Identity();
            T_odom.linear() = Eigen::AngleAxisf(20.0f * static_cast<float>(i) * kDegToRad, Eigen::Vector3f::UnitZ())
                                  .toRotationMatrix();
            disabled.add_scan(cloud, T_odom, static_cast<uint64_t>(i), 1.0 + 0.1 * i);
        }
        EXPECT_EQ(disabled.submaps().size(), 1U);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(GlobalMappingTest, CapacityFallbackSplitsSubmapWhenMotionTriggersDisabled) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        auto params = MakeTestParams();
        params.submap_restart_load_capacity = 150U;
        params.submap_restart_range_ratio = 0.0f;
        params.submap_restart_max_rotation_deg = 0.0f;
        params.overlap_frames = 2U;

        sycl_points::pipeline::GlobalMapping mapping(queue, params);
        for (int i = 0; i < 6; ++i) {
            auto cloud = MakePointCloud(queue, MakeScene(0.5f * static_cast<float>(i)));
            Eigen::Isometry3f T_odom = Eigen::Isometry3f::Identity();
            T_odom.translation() = Eigen::Vector3f(0.5f * static_cast<float>(i), 0.0f, 0.0f);
            mapping.add_scan(cloud, T_odom, static_cast<uint64_t>(i), 1.0 + 0.1 * i);
        }
        ASSERT_GE(mapping.submaps().size(), 2U);
        EXPECT_EQ(mapping.submaps()[0].restart_reason, sycl_points::pipeline::SubmapRestartReason::CAPACITY);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(GlobalMappingTest, RejectsInvalidSubmapRestartParams) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        {
            auto params = MakeTestParams();
            params.submap_restart_range_ratio = -0.1f;
            EXPECT_THROW(sycl_points::pipeline::GlobalMapping(queue, params), std::invalid_argument);
        }
        {
            auto params = MakeTestParams();
            params.submap_restart_range_ratio = std::numeric_limits<float>::quiet_NaN();
            EXPECT_THROW(sycl_points::pipeline::GlobalMapping(queue, params), std::invalid_argument);
        }
        {
            auto params = MakeTestParams();
            params.submap_restart_min_distance = -1.0f;
            EXPECT_THROW(sycl_points::pipeline::GlobalMapping(queue, params), std::invalid_argument);
        }
        {
            auto params = MakeTestParams();
            params.submap_restart_max_distance = -1.0f;
            EXPECT_THROW(sycl_points::pipeline::GlobalMapping(queue, params), std::invalid_argument);
        }
        {
            auto params = MakeTestParams();
            params.submap_restart_range_ratio = 0.5f;
            params.submap_restart_min_distance = 0.0f;
            params.submap_restart_max_distance = 0.0f;
            EXPECT_THROW(sycl_points::pipeline::GlobalMapping(queue, params), std::invalid_argument);
        }
        {
            auto params = MakeTestParams();
            params.submap_restart_range_ratio = 0.5f;
            params.submap_restart_min_distance = 10.0f;
            params.submap_restart_max_distance = 5.0f;
            EXPECT_THROW(sycl_points::pipeline::GlobalMapping(queue, params), std::invalid_argument);
        }
        {
            auto params = MakeTestParams();
            params.submap_restart_max_rotation_deg = -10.0f;
            EXPECT_THROW(sycl_points::pipeline::GlobalMapping(queue, params), std::invalid_argument);
        }
        {
            auto params = MakeTestParams();
            params.submap_restart_max_rotation_deg = std::numeric_limits<float>::infinity();
            EXPECT_THROW(sycl_points::pipeline::GlobalMapping(queue, params), std::invalid_argument);
        }
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(GlobalMappingTest, AdaptiveDistanceRestartSmoothsSceneRangeAcrossSubmaps) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        auto params = MakeTestParams();
        params.scan_box_filter.enable = false;
        params.submap_restart_load_capacity = 1000000U;
        params.submap_restart_range_ratio = 0.5f;
        params.submap_restart_min_distance = 1.0f;
        params.submap_restart_max_distance = 25.0f;
        params.submap_restart_max_rotation_deg = 0.0f;
        params.overlap_frames = 0U;

        sycl_points::pipeline::GlobalMapping mapping(queue, params);

        // Start in a narrow scene (4 m) so submap 0 splits at ~2 m.
        for (int i = 0; i < 3; ++i) {
            auto cloud = MakePointCloud(queue, MakeShellScene(4.0f));
            Eigen::Isometry3f T_odom = Eigen::Isometry3f::Identity();
            T_odom.translation().x() = 1.0f * static_cast<float>(i);
            mapping.add_scan(cloud, T_odom, static_cast<uint64_t>(i), 1.0 + 0.2 * i);
        }
        ASSERT_EQ(mapping.submaps().size(), 2U);
        EXPECT_EQ(mapping.submaps()[0].restart_reason, sycl_points::pipeline::SubmapRestartReason::DISTANCE);
        EXPECT_NEAR(mapping.submaps()[0].scene_range, 4.0f, 0.2f);
        EXPECT_NEAR(mapping.submaps()[1].scene_range, 4.0f, 0.2f);

        // Switch immediately to a wide scene (24 m) at dt = 0.2 s.
        // The first scan must not jump straight to 24 m because the EMA persists across submaps.
        auto first_wide = MakePointCloud(queue, MakeShellScene(24.0f));
        Eigen::Isometry3f T_odom = Eigen::Isometry3f::Identity();
        T_odom.translation().x() = 3.0f;
        mapping.add_scan(first_wide, T_odom, 3U, 1.6);
        EXPECT_GT(mapping.submaps()[1].scene_range, 4.5f);
        EXPECT_LT(mapping.submaps()[1].scene_range, 10.0f);

        // Feed several seconds of wide scans (dt = 0.2 s -> 25 scans = 5 s, ~2.5 time constants).
        // The EMA should move close to 24 m and raise the adaptive restart distance threshold accordingly.
        for (int i = 4; i < 29; ++i) {
            auto cloud = MakePointCloud(queue, MakeShellScene(24.0f));
            Eigen::Isometry3f pose = Eigen::Isometry3f::Identity();
            pose.translation().x() = 3.0f + 0.1f * static_cast<float>(i - 3);
            mapping.add_scan(cloud, pose, static_cast<uint64_t>(i), 1.0 + 0.2 * i);
        }
        const auto& latest = mapping.submaps().back();
        EXPECT_GT(latest.scene_range, 20.0f);
        EXPECT_LE(latest.scene_range, 24.5f);
        EXPECT_GT(latest.restart_distance_threshold, 10.0f);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(GlobalMappingTest, GravityPriorAccumulatesPerSubmapAndSuppressesTiltDrift) {
    try {
        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        auto params_with_grav = MakeTestParams();
        params_with_grav.gravity_prior.enable = true;
        params_with_grav.gravity_prior.sigma_rad = 0.01f;
        params_with_grav.gravity_prior.huber_delta_rad = 0.05f;
        params_with_grav.gravity_prior.min_observations = 1U;
        // Disable GICP matching so adjacent edges are pure odometry with injected tilt drift.
        params_with_grav.registration_inlier_ratio_threshold = 1.1f;

        auto params_no_grav = params_with_grav;
        params_no_grav.gravity_prior.enable = false;

        sycl_points::pipeline::GlobalMapping mapping_with_grav(queue, params_with_grav);
        sycl_points::pipeline::GlobalMapping mapping_no_grav(queue, params_no_grav);
        sycl_points::pipeline::GlobalMapping mapping_no_obs(queue, params_with_grav);

        for (int i = 0; i < 12; ++i) {
            auto cloud = MakePointCloud(queue, MakeScene(0.5f * static_cast<float>(i)));
            Eigen::Isometry3f T_odom_lidar = Eigen::Isometry3f::Identity();
            // Inject cumulative pitch drift into frontend odometry poses.
            const float pitch_drift = 0.03f * static_cast<float>(i);
            T_odom_lidar.linear() = Eigen::AngleAxisf(pitch_drift, Eigen::Vector3f::UnitY()).toRotationMatrix();
            T_odom_lidar.translation() = Eigen::Vector3f(0.5f * static_cast<float>(i), 0.0f, 0.0f);

            // True world-up observed in the LiDAR frame is +Z (no true tilt).
            sycl_points::pipeline::GravityObservation obs;
            obs.gravity_up_lidar = Eigen::Vector3f::UnitZ();
            obs.sigma_rad = 0.01f;

            mapping_with_grav.add_scan(cloud, T_odom_lidar, static_cast<uint64_t>(i), 1.0 + 0.1 * i, obs);
            mapping_no_grav.add_scan(cloud, T_odom_lidar, static_cast<uint64_t>(i), 1.0 + 0.1 * i, obs);
            mapping_no_obs.add_scan(cloud, T_odom_lidar, static_cast<uint64_t>(i), 1.0 + 0.1 * i);
        }

        mapping_with_grav.flush();
        mapping_no_grav.flush();
        mapping_no_obs.flush();

        ASSERT_GE(mapping_with_grav.submaps().size(), 2U);
        ASSERT_EQ(mapping_with_grav.submaps().size(), mapping_no_grav.submaps().size());
        ASSERT_EQ(mapping_with_grav.submaps().size(), mapping_no_obs.submaps().size());

        for (const auto& s : mapping_with_grav.submaps()) {
            EXPECT_GT(s.gravity_observation_count, 0U);
            EXPECT_TRUE(s.has_gravity_prior(1U));
        }
        for (const auto& s : mapping_no_obs.submaps()) {
            EXPECT_EQ(s.gravity_observation_count, 0U);
            EXPECT_FALSE(s.has_gravity_prior(1U));
        }

        auto tilt_error_rad = [](const Eigen::Isometry3f& T) {
            const Eigen::Vector3f z = T.linear() * Eigen::Vector3f::UnitZ();
            return std::acos(std::clamp(z.dot(Eigen::Vector3f::UnitZ()), -1.0f, 1.0f));
        };

        const float last_tilt_with_grav = tilt_error_rad(mapping_with_grav.submaps().back().T_map_S);
        const float last_tilt_no_grav = tilt_error_rad(mapping_no_grav.submaps().back().T_map_S);
        const float last_tilt_no_obs = tilt_error_rad(mapping_no_obs.submaps().back().T_map_S);
        EXPECT_LT(last_tilt_with_grav, last_tilt_no_grav);
        EXPECT_NEAR(last_tilt_no_obs, last_tilt_no_grav, 1e-4f);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}
