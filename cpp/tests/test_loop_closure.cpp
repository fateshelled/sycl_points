#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <vector>

#include "sycl_points/algorithms/feature/covariance.hpp"
#include "sycl_points/algorithms/knn/kdtree.hpp"
#include "sycl_points/pipeline/global_mapping.hpp"
#include "sycl_points/pipeline/loop_closure.hpp"
#include "sycl_points/points/point_cloud.hpp"
#include "sycl_points/points/types.hpp"
#include "sycl_points/utils/sycl_utils.hpp"

namespace {

std::vector<Eigen::Vector3f> make_6dof_room_points() {
    std::vector<Eigen::Vector3f> pts;
    pts.reserve(1500);
    // Floor at z = 0
    for (int ix = -8; ix <= 8; ++ix) {
        for (int iy = -8; iy <= 8; ++iy) {
            pts.emplace_back(0.5f * static_cast<float>(ix), 0.5f * static_cast<float>(iy), 0.0f);
        }
    }
    // Two orthogonal walls at x = 4.0 and y = 4.0
    for (int i = -8; i <= 8; ++i) {
        for (int iz = 1; iz <= 6; ++iz) {
            pts.emplace_back(4.0f, 0.5f * static_cast<float>(i), 0.4f * static_cast<float>(iz));
            pts.emplace_back(0.5f * static_cast<float>(i), 4.0f, 0.4f * static_cast<float>(iz));
        }
    }
    // Asymmetric pillar near (-2.0, -1.5) to break planar ambiguity
    for (int ix = 0; ix <= 3; ++ix) {
        for (int iy = 0; iy <= 3; ++iy) {
            for (int iz = 1; iz <= 8; ++iz) {
                if (ix == 0 || ix == 3 || iy == 0 || iy == 3) {
                    pts.emplace_back(-2.5f + 0.3f * static_cast<float>(ix), -2.0f + 0.3f * static_cast<float>(iy),
                                     0.3f * static_cast<float>(iz));
                }
            }
        }
    }
    return pts;
}

std::vector<Eigen::Vector3f> make_alt_room_points() {
    std::vector<Eigen::Vector3f> pts;
    pts.reserve(600);
    // Completely different geometry (tilted roof & cylindrical-like ring)
    for (int i = 0; i < 36; ++i) {
        const float angle = 2.0f * std::numbers::pi_v<float> * static_cast<float>(i) / 36.0f;
        for (int iz = 0; iz < 10; ++iz) {
            pts.emplace_back(2.5f * std::cos(angle) + 12.0f, 2.5f * std::sin(angle) + 12.0f,
                             0.4f * static_cast<float>(iz) + 3.0f);
        }
    }
    return pts;
}

sycl_points::PointCloudCPU make_cpu_cloud_with_cov(const sycl_points::sycl_utils::DeviceQueue& queue,
                                                   const std::vector<Eigen::Vector3f>& positions,
                                                   const Eigen::Isometry3f& T_sensor_world = Eigen::Isometry3f::Identity()) {
    sycl_points::PointCloudShared shared(queue);
    shared.points->reserve(positions.size());
    for (const auto& p : positions) {
        const Eigen::Vector3f transformed = T_sensor_world * p;
        shared.points->emplace_back(transformed.x(), transformed.y(), transformed.z(), 1.0f);
    }
    const auto tree = sycl_points::algorithms::knn::KDTree::build(queue, shared);
    sycl_points::algorithms::covariance::estimate_async(*tree, shared, 10U).wait_and_throw();

    sycl_points::PointCloudCPU cpu;
    queue.set_accessed_by_host(shared.points_ptr(), shared.size());
    cpu.points->assign(shared.points->begin(), shared.points->end());
    queue.clear_accessed_by_host(shared.points_ptr(), shared.size());

    queue.set_accessed_by_host(shared.covs_ptr(), shared.size());
    cpu.covs->assign(shared.covs->begin(), shared.covs->end());
    queue.clear_accessed_by_host(shared.covs_ptr(), shared.size());
    return cpu;
}

sycl_points::PointCloudShared make_shared_scan(const sycl_points::sycl_utils::DeviceQueue& queue,
                                               const std::vector<Eigen::Vector3f>& world_points,
                                               const Eigen::Isometry3f& T_world_lidar) {
    const Eigen::Isometry3f T_lidar_world = T_world_lidar.inverse();
    sycl_points::PointCloudCPU cpu;
    cpu.points->resize(world_points.size());
    for (size_t i = 0; i < world_points.size(); ++i) {
        const Eigen::Vector3f p = T_lidar_world * world_points[i];
        (*cpu.points)[i] = sycl_points::PointType(p.x(), p.y(), p.z(), 1.0f);
    }
    return sycl_points::PointCloudShared(queue, cpu);
}

sycl_points::pipeline::LoopClosureParams make_test_loop_params() {
    sycl_points::pipeline::LoopClosureParams params;
    params.enable = true;
    params.min_submap_gap = 4U;
    params.min_travel_distance = 10.0f;
    params.search_radius = 15.0f;
    params.max_candidates_per_submap = 3U;
    params.max_loops_per_submap = 1U;
    params.bnb_voxel_size = 0.4f;
    params.bnb_search_translation = Eigen::Vector3f(5.0f, 5.0f, 2.0f);
    params.bnb_search_rpy = Eigen::Vector3f(0.15f, 0.15f, 0.7f);
    params.bnb.min_resolution = 0.5f;
    params.bnb.max_level = 3;
    params.bnb.branch_factor = 2;
    params.bnb.score_threshold_ratio = 0.35f;
    params.bnb.enable_timeout = true;
    params.bnb.timeout = std::chrono::milliseconds(5000);
    return params;
}

}  // namespace

TEST(LoopClosureTest, DetectsLoopWithLargeDriftUsingBranchAndBoundAndGICP) {
    try {
        sycl::device device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        auto world_pts = make_6dof_room_points();
        // Add tiny deterministic 3D jitter so covariances are non-singular for LogDet rotation constraint.
        for (size_t i = 0; i < world_pts.size(); ++i) {
            const float phase = static_cast<float>(i);
            world_pts[i] += 0.005f * Eigen::Vector3f(std::sin(phase * 1.3f), std::cos(phase * 2.1f),
                                                     std::sin(phase * 3.7f));
        }
        const Eigen::Isometry3f T_true_from_to =
            Eigen::Translation3f(2.4f, -1.7f, 0.35f) *
            Eigen::AngleAxisf(0.45f, Eigen::Vector3f::UnitZ()) *
            Eigen::AngleAxisf(0.04f, Eigen::Vector3f::UnitY()) *
            Eigen::AngleAxisf(-0.03f, Eigen::Vector3f::UnitX());

        // Express the same scene in submap 0 frame and submap 5 frame via T_true_from_to.
        const auto cloud_0 = make_cpu_cloud_with_cov(queue, world_pts, Eigen::Isometry3f::Identity());
        const auto cloud_5 = make_cpu_cloud_with_cov(queue, world_pts, T_true_from_to.inverse());

        const auto params = make_test_loop_params();
        sycl_points::pipeline::LoopVerificationParams verification;
        verification.inlier_ratio_threshold = 0.5f;
        verification.max_translation_change = 2.0f;
        verification.max_rotation_change_deg = 15.0f;

        sycl_points::pipeline::LoopClosureDetector detector(queue, params, verification);

        // Give submaps 0..5 an initial T_map_S that has a 2.4 m / 26 deg drift at submap 5.
        for (size_t id = 0; id <= 5; ++id) {
            sycl_points::pipeline::LoopSubmapSnapshot snap;
            snap.id = id;
            snap.T_odom_S = Eigen::Isometry3f(Eigen::Translation3f(4.0f * static_cast<float>(id), 0.0f, 0.0f));
            snap.T_map_S = Eigen::Isometry3f::Identity();
            snap.registration_cloud = (id == 5U) ? cloud_5 : cloud_0;
            detector.add_submap(std::move(snap));
        }

        const auto detections = detector.detect(5U);
        ASSERT_EQ(detections.size(), 1U);
        const auto& det = detections.front();
        EXPECT_EQ(det.from, 0U);
        EXPECT_EQ(det.to, 5U);
        EXPECT_GE(det.inlier_ratio, verification.inlier_ratio_threshold);
        EXPECT_GE(det.bnb_score_ratio, params.bnb.score_threshold_ratio);

        const Eigen::Isometry3f pose_err = T_true_from_to.inverse() * det.Z;
        EXPECT_LT(pose_err.translation().norm(), 0.15f);
        EXPECT_LT(Eigen::AngleAxisf(pose_err.rotation()).angle(), 0.05f);

        EXPECT_TRUE(det.information.allFinite());
        EXPECT_TRUE(det.information.isApprox(det.information.transpose(), 1e-8));
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> eig(det.information);
        EXPECT_GT(eig.eigenvalues().minCoeff(), 0.0);

        const auto& attempts = detector.last_attempts();
        ASSERT_EQ(attempts.size(), 1U);
        EXPECT_EQ(attempts.front().from, 0U);
        EXPECT_EQ(attempts.front().to, 5U);
        EXPECT_EQ(attempts.front().status, sycl_points::pipeline::LoopClosureAttempt::Status::ACCEPTED);
        EXPECT_TRUE(attempts.front().gicp_ran);
        EXPECT_GT(attempts.front().bnb_score_ratio, 0.0f);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(LoopClosureTest, RespectsSubmapGapTravelDistanceAndSearchRadius) {
    try {
        sycl::device device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        const auto cloud = make_cpu_cloud_with_cov(queue, make_6dof_room_points());
        auto params = make_test_loop_params();
        params.min_submap_gap = 4U;
        params.min_travel_distance = 12.0f;
        params.search_radius = 5.0f;

        auto make_snap = [&](size_t id, float odom_x, float map_x) {
            sycl_points::pipeline::LoopSubmapSnapshot snap;
            snap.id = id;
            snap.T_odom_S = Eigen::Isometry3f(Eigen::Translation3f(odom_x, 0.0f, 0.0f));
            snap.T_map_S = Eigen::Isometry3f(Eigen::Translation3f(map_x, 0.0f, 0.0f));
            snap.registration_cloud = cloud;
            return snap;
        };

        // Case 1: gap too small (3 < 4)
        {
            sycl_points::pipeline::LoopClosureDetector det(queue, params);
            for (size_t i = 0; i <= 3; ++i) {
                det.add_submap(make_snap(i, 6.0f * static_cast<float>(i), 0.0f));
            }
            EXPECT_TRUE(det.detect(3U).empty());
        }
        // Case 2: travel distance too small (8 < 12)
        {
            sycl_points::pipeline::LoopClosureDetector det(queue, params);
            for (size_t i = 0; i <= 4; ++i) {
                det.add_submap(make_snap(i, 2.0f * static_cast<float>(i), 0.0f));
            }
            EXPECT_TRUE(det.detect(4U).empty());
        }
        // Case 3: outside search_radius (8 > 5)
        {
            sycl_points::pipeline::LoopClosureDetector det(queue, params);
            for (size_t i = 0; i <= 4; ++i) {
                det.add_submap(make_snap(i, 4.0f * static_cast<float>(i), i == 4 ? 8.0f : 0.0f));
            }
            EXPECT_TRUE(det.detect(4U).empty());
        }
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(LoopClosureTest, RejectsMismatchedGeometry) {
    try {
        sycl::device device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        const auto cloud_a = make_cpu_cloud_with_cov(queue, make_6dof_room_points());
        const auto cloud_b = make_cpu_cloud_with_cov(queue, make_alt_room_points());

        auto params = make_test_loop_params();
        params.min_submap_gap = 2U;
        params.min_travel_distance = 1.0f;

        sycl_points::pipeline::LoopClosureDetector detector(queue, params);
        for (size_t i = 0; i <= 2; ++i) {
            sycl_points::pipeline::LoopSubmapSnapshot snap;
            snap.id = i;
            snap.T_odom_S = Eigen::Isometry3f(Eigen::Translation3f(3.0f * static_cast<float>(i), 0.0f, 0.0f));
            snap.T_map_S = Eigen::Isometry3f::Identity();
            snap.registration_cloud = (i == 2U) ? cloud_b : cloud_a;
            detector.add_submap(std::move(snap));
        }

        EXPECT_TRUE(detector.detect(2U).empty());
        const auto& attempts = detector.last_attempts();
        ASSERT_GE(attempts.size(), 1U);
        EXPECT_NE(attempts.front().status, sycl_points::pipeline::LoopClosureAttempt::Status::ACCEPTED);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(LoopClosureTest, RecordsMaxObservedBnbScoreOnBnbRejected) {
    try {
        sycl::device device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        const auto cloud_a = make_cpu_cloud_with_cov(queue, make_6dof_room_points());
        const auto cloud_b = make_cpu_cloud_with_cov(queue, make_alt_room_points());

        auto params = make_test_loop_params();
        params.min_submap_gap = 2U;
        params.min_travel_distance = 1.0f;
        params.bnb.score_threshold_ratio = 0.999f;

        sycl_points::pipeline::LoopClosureDetector detector(queue, params);
        for (size_t i = 0; i <= 2; ++i) {
            sycl_points::pipeline::LoopSubmapSnapshot snap;
            snap.id = i;
            snap.T_odom_S = Eigen::Isometry3f(Eigen::Translation3f(3.0f * static_cast<float>(i), 0.0f, 0.0f));
            snap.T_map_S = Eigen::Isometry3f::Identity();
            snap.registration_cloud = (i == 2U) ? cloud_b : cloud_a;
            detector.add_submap(std::move(snap));
        }

        EXPECT_TRUE(detector.detect(2U).empty());
        const auto& attempts = detector.last_attempts();
        ASSERT_GE(attempts.size(), 1U);
        EXPECT_EQ(attempts.front().status, sycl_points::pipeline::LoopClosureAttempt::Status::BNB_REJECTED);
        EXPECT_FLOAT_EQ(attempts.front().bnb_score_ratio, 0.0f);
        EXPECT_GE(attempts.front().bnb_deepest_level, 0);
        EXPECT_GT(attempts.front().bnb_max_observed_inlier, 0U);
        EXPECT_GT(attempts.front().bnb_max_observed_score_ratio, 0.0f);
        EXPECT_FLOAT_EQ(attempts.front().bnb_score_threshold_ratio, params.bnb.score_threshold_ratio);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(LoopClosureTest, AsynchronousGlobalMappingClosesLoopAndOptimizesPoseGraph) {
    try {
        sycl::device device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        const auto world_pts = make_6dof_room_points();

        sycl_points::pipeline::GlobalMappingParams params;
        params.voxel_size = 0.25f;
        params.initial_capacity = 30029U;
        params.free_space_updates_enabled = false;
        params.submap_restart_load_capacity = 180U;
        params.overlap_frames = 2U;
        params.registration_voxel_size = 0.4f;
        params.loop_inlier_ratio_threshold = 0.45f;
        params.loop_max_translation_change = 5.0f;
        params.loop_max_rotation_change_deg = 20.0f;
        params.retain_processing_history = true;

        params.loop_closure = make_test_loop_params();
        params.loop_closure.min_submap_gap = 3U;
        params.loop_closure.min_travel_distance = 3.0f;
        params.loop_closure.search_radius = 12.0f;
        params.loop_closure.bnb_search_translation = Eigen::Vector3f(5.0f, 5.0f, 2.0f);
        params.loop_closure.bnb_search_rpy = Eigen::Vector3f(0.15f, 0.15f, 0.6f);

        sycl_points::pipeline::GlobalMapping mapping(queue, params);

        // Build a closed trajectory along a loop and inject cumulative odom drift of ~1.6 m and ~12 deg.
        const int num_scans = 20;
        std::vector<Eigen::Isometry3f> true_poses;
        std::vector<Eigen::Isometry3f> odom_poses;
        for (int i = 0; i < num_scans; ++i) {
            const float theta = 2.0f * std::numbers::pi_v<float> * static_cast<float>(i) / static_cast<float>(num_scans);
            const float radius = 2.5f;
            Eigen::Isometry3f T_true = Eigen::Isometry3f::Identity();
            T_true.translation() = Eigen::Vector3f(radius * (std::cos(theta) - 1.0f), radius * std::sin(theta), 0.0f);
            T_true.linear() = Eigen::AngleAxisf(theta * 0.25f, Eigen::Vector3f::UnitZ()).toRotationMatrix();

            const float alpha = static_cast<float>(i) / static_cast<float>(num_scans - 1);
            Eigen::Isometry3f drift = Eigen::Isometry3f::Identity();
            drift.translation() = Eigen::Vector3f(1.6f * alpha, -0.9f * alpha, 0.0f);
            drift.linear() = Eigen::AngleAxisf(0.22f * alpha, Eigen::Vector3f::UnitZ()).toRotationMatrix();

            true_poses.push_back(T_true);
            odom_poses.push_back(drift * T_true);
        }

        for (int i = 0; i < num_scans; ++i) {
            auto scan = make_shared_scan(queue, world_pts, true_poses[i]);
            mapping.add_scan(scan, odom_poses[i], static_cast<uint64_t>(i), 1.0 + 0.2 * static_cast<double>(i));
        }

        // Drive loop-closure processing externally before flush().
        while (mapping.process_next_loop_closure()) {
        }
        EXPECT_FALSE(mapping.has_pending_loop_work());
        if (mapping.has_pending_loop_closures()) {
            mapping.apply_pending_loop_closures(true);
        }

        mapping.flush(true);

        ASSERT_GE(mapping.finalized_submap_count(), 4U);
        const auto loop_stats = mapping.loop_closure_stats();
        EXPECT_GE(loop_stats.queries_processed, 1U);
        EXPECT_GE(loop_stats.loops_applied, 1U);
        EXPECT_GE(mapping.graph_revision(), 1U);
        EXPECT_TRUE(mapping.has_pending_loop_attempts());
        const auto attempts = mapping.drain_loop_attempts();
        ASSERT_GE(attempts.size(), 1U);
        EXPECT_FALSE(mapping.has_pending_loop_attempts());

        bool found_loop_edge = false;
        for (const auto& edge : mapping.edges()) {
            if (edge.is_loop()) {
                found_loop_edge = true;
                EXPECT_TRUE(edge.verified);
                EXPECT_TRUE(edge.has_gicp_information);
            }
        }
        EXPECT_TRUE(found_loop_edge);
        EXPECT_TRUE(mapping.last_optimization_result().valid());

        // Submap 0 is anchored at true_poses[0]; the last submap should now closely align with its true pose.
        const auto& last_submap = mapping.submaps().back();
        const Eigen::Isometry3f T_true_last = true_poses[last_submap.first_sequence];
        const float odom_err = (last_submap.T_odom_S.translation() - T_true_last.translation()).norm();
        const float map_err = (last_submap.T_map_S.translation() - T_true_last.translation()).norm();
        EXPECT_GT(odom_err, 0.8f);
        EXPECT_LT(map_err, odom_err * 0.5f);

        const auto& times = mapping.get_total_processing_times();
        ASSERT_NE(times.find("5b. apply loop closure"), times.end());
        EXPECT_GE(times.at("5b. apply loop closure").size(), 1U);
        ASSERT_NE(times.find("6. optimize graph"), times.end());
        EXPECT_GE(times.at("6. optimize graph").size(), 1U);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(LoopClosureTest, CleanDestructionWithoutFlushDoesNotHang) {
    try {
        sycl::device device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        const auto world_pts = make_6dof_room_points();
        sycl_points::pipeline::GlobalMappingParams params;
        params.voxel_size = 0.25f;
        params.initial_capacity = 30029U;
        params.free_space_updates_enabled = false;
        params.submap_restart_load_capacity = 180U;
        params.overlap_frames = 1U;
        params.registration_voxel_size = 0.4f;
        params.loop_closure = make_test_loop_params();
        params.loop_closure.min_submap_gap = 2U;
        params.loop_closure.min_travel_distance = 1.0f;

        {
            sycl_points::pipeline::GlobalMapping mapping(queue, params);
            for (int i = 0; i < 8; ++i) {
                Eigen::Isometry3f T_odom = Eigen::Isometry3f::Identity();
                T_odom.translation().x() = 0.4f * static_cast<float>(i);
                auto scan = make_shared_scan(queue, world_pts, T_odom);
                mapping.add_scan(scan, T_odom, static_cast<uint64_t>(i), 1.0 + 0.1 * i);
            }
            // Destroy without calling flush()
        }
        SUCCEED();
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(LoopClosureTest, RejectsInvalidLoopClosureParams) {
    try {
        sycl::device device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        auto base_params = []() {
            sycl_points::pipeline::GlobalMappingParams p;
            p.loop_closure = make_test_loop_params();
            return p;
        };

        {
            auto p = base_params();
            p.loop_closure.min_submap_gap = 1U;
            EXPECT_THROW(sycl_points::pipeline::GlobalMapping(queue, p), std::invalid_argument);
        }
        {
            auto p = base_params();
            p.loop_closure.search_radius = 0.0f;
            EXPECT_THROW(sycl_points::pipeline::GlobalMapping(queue, p), std::invalid_argument);
        }
        {
            auto p = base_params();
            p.loop_closure.min_travel_distance = -1.0f;
            EXPECT_THROW(sycl_points::pipeline::GlobalMapping(queue, p), std::invalid_argument);
        }
        {
            auto p = base_params();
            p.loop_closure.bnb_search_translation.x() = -0.1f;
            EXPECT_THROW(sycl_points::pipeline::GlobalMapping(queue, p), std::invalid_argument);
        }
        {
            auto p = base_params();
            p.loop_closure.bnb.score_threshold_ratio = 1.5f;
            EXPECT_THROW(sycl_points::pipeline::GlobalMapping(queue, p), std::invalid_argument);
        }
        {
            auto p = base_params();
            p.loop_closure.bnb.optimality_gap_ratio = -0.05f;
            EXPECT_THROW(sycl_points::pipeline::GlobalMapping(queue, p), std::invalid_argument);
        }

        const auto default_bnb = sycl_points::pipeline::make_default_loop_bnb_params();
        EXPECT_TRUE(default_bnb.enable_timeout);
        EXPECT_EQ(default_bnb.timeout, std::chrono::milliseconds(5000));
        EXPECT_FLOAT_EQ(default_bnb.optimality_gap_ratio, 0.05f);
        EXPECT_TRUE(default_bnb.accept_best_on_timeout);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(LoopClosureTest, SharedRegistrationCloudZeroCopyInSameContext) {
    try {
        sycl::device device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);
        sycl_points::sycl_utils::DeviceQueue sibling_queue(queue.get_context(), queue.get_device());
        EXPECT_TRUE(sycl_points::pipeline::LoopClosureDetector::shares_context(queue, sibling_queue));

        auto world_pts = make_6dof_room_points();
        // Add tiny deterministic 3D jitter so covariances are non-singular for LogDet rotation constraint.
        for (size_t i = 0; i < world_pts.size(); ++i) {
            const float phase = static_cast<float>(i);
            world_pts[i] += 0.005f * Eigen::Vector3f(std::sin(phase * 1.3f), std::cos(phase * 2.1f),
                                                     std::sin(phase * 3.7f));
        }
        const Eigen::Isometry3f T_true_from_to =
            Eigen::Translation3f(2.4f, -1.7f, 0.35f) *
            Eigen::AngleAxisf(0.45f, Eigen::Vector3f::UnitZ()) *
            Eigen::AngleAxisf(0.04f, Eigen::Vector3f::UnitY()) *
            Eigen::AngleAxisf(-0.03f, Eigen::Vector3f::UnitX());

        const auto cloud_0 = std::make_shared<sycl_points::PointCloudShared>(
            queue, make_cpu_cloud_with_cov(queue, world_pts, Eigen::Isometry3f::Identity()));
        const auto cloud_5 = std::make_shared<sycl_points::PointCloudShared>(
            queue, make_cpu_cloud_with_cov(queue, world_pts, T_true_from_to.inverse()));

        const auto params = make_test_loop_params();
        sycl_points::pipeline::LoopVerificationParams verification;
        verification.inlier_ratio_threshold = 0.5f;
        verification.max_translation_change = 2.0f;
        verification.max_rotation_change_deg = 15.0f;

        sycl_points::pipeline::LoopClosureDetector detector(sibling_queue, params, verification);
        for (size_t id = 0; id <= 5; ++id) {
            sycl_points::pipeline::LoopSubmapSnapshot snap;
            snap.id = id;
            snap.T_odom_S = Eigen::Isometry3f(Eigen::Translation3f(4.0f * static_cast<float>(id), 0.0f, 0.0f));
            snap.T_map_S = Eigen::Isometry3f::Identity();
            snap.shared_registration_cloud = (id == 5U) ? cloud_5 : cloud_0;
            detector.add_submap(std::move(snap));
        }

        const auto detections = detector.detect(5U);
        ASSERT_EQ(detections.size(), 1U);
        EXPECT_EQ(detections.front().from, 0U);
        EXPECT_EQ(detections.front().to, 5U);
        const Eigen::Isometry3f pose_err = T_true_from_to.inverse() * detections.front().Z;
        EXPECT_LT(pose_err.translation().norm(), 0.15f);
        EXPECT_LT(Eigen::AngleAxisf(pose_err.rotation()).angle(), 0.05f);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(LoopClosureTest, FlushDefaultCancelsPendingQueriesAndFinalizesCleanly) {
    try {
        sycl::device device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        const auto world_pts = make_6dof_room_points();
        sycl_points::pipeline::GlobalMappingParams params;
        params.voxel_size = 0.25f;
        params.initial_capacity = 30029U;
        params.free_space_updates_enabled = false;
        params.submap_restart_load_capacity = 180U;
        params.overlap_frames = 1U;
        params.registration_voxel_size = 0.4f;
        params.loop_closure = make_test_loop_params();
        params.loop_closure.min_submap_gap = 2U;
        params.loop_closure.min_travel_distance = 1.0f;

        sycl_points::pipeline::GlobalMapping mapping(queue, params);
        for (int i = 0; i < 12; ++i) {
            Eigen::Isometry3f T_odom = Eigen::Isometry3f::Identity();
            T_odom.translation().x() = 0.5f * static_cast<float>(i);
            auto scan = make_shared_scan(queue, world_pts, T_odom);
            mapping.add_scan(scan, T_odom, static_cast<uint64_t>(i), 1.0 + 0.1 * i);
        }

        mapping.flush();
        EXPECT_GE(mapping.finalized_submap_count(), 2U);
        EXPECT_TRUE(mapping.last_optimization_result().valid());
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(LoopClosureTest, SuppressionGapZeroOnlySkipsExactVerifiedPair) {
    try {
        sycl::device device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        const auto cloud = make_cpu_cloud_with_cov(queue, make_6dof_room_points());
        auto params = make_test_loop_params();
        params.min_submap_gap = 4U;
        params.min_travel_distance = 1.0f;
        params.search_radius = 15.0f;
        params.suppression_gap = 0U;

        sycl_points::pipeline::LoopClosureDetector detector(queue, params);
        for (size_t i = 0; i <= 7; ++i) {
            sycl_points::pipeline::LoopSubmapSnapshot snap;
            snap.id = i;
            snap.T_odom_S = Eigen::Isometry3f(Eigen::Translation3f(2.0f * static_cast<float>(i), 0.0f, 0.0f));
            snap.T_map_S = Eigen::Isometry3f::Identity();
            snap.registration_cloud = cloud;
            detector.add_submap(std::move(snap));
        }

        // First detection establishes verified pair (0, 5).
        const auto first = detector.detect(5U);
        ASSERT_EQ(first.size(), 1U);
        EXPECT_EQ(first.front().from, 0U);
        EXPECT_EQ(first.front().to, 5U);
        const uint64_t tested_after_first = detector.stats().candidates_tested;

        // Exact pair (0, 5) is excluded; remaining eligible candidate (1, 5) is still evaluated.
        const auto repeat = detector.detect(5U);
        ASSERT_EQ(repeat.size(), 1U);
        EXPECT_EQ(repeat.front().from, 1U);
        EXPECT_EQ(repeat.front().to, 5U);
        EXPECT_GT(detector.stats().candidates_tested, tested_after_first);

        // Neighboring query 6 is also evaluated because suppression_gap == 0.
        const auto next_query = detector.detect(6U);
        ASSERT_EQ(next_query.size(), 1U);
        EXPECT_EQ(next_query.front().to, 6U);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(LoopClosureTest, SuppressionGapSkipsNearbyPairsAndKeepsDistantPairs) {
    try {
        sycl::device device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        const auto cloud = make_cpu_cloud_with_cov(queue, make_6dof_room_points());
        auto params = make_test_loop_params();
        params.min_submap_gap = 4U;
        params.min_travel_distance = 1.0f;
        params.search_radius = 15.0f;
        params.suppression_gap = 2U;

        sycl_points::pipeline::LoopClosureDetector detector(queue, params);
        // Only submaps 0, 1, 5, 6, 9, 10 are near the origin; submaps 2, 3, 4, 7, 8 are far away.
        for (size_t i = 0; i <= 10; ++i) {
            sycl_points::pipeline::LoopSubmapSnapshot snap;
            snap.id = i;
            snap.T_odom_S = Eigen::Isometry3f(Eigen::Translation3f(2.0f * static_cast<float>(i), 0.0f, 0.0f));
            const bool near_origin = (i <= 1U || i == 5U || i == 6U || i == 9U || i == 10U);
            snap.T_map_S = near_origin ? Eigen::Isometry3f::Identity()
                                       : Eigen::Isometry3f(Eigen::Translation3f(100.0f, 100.0f, 0.0f));
            snap.registration_cloud = cloud;
            detector.add_submap(std::move(snap));
        }

        // First loop establishes (0, 5).
        const auto first = detector.detect(5U);
        ASSERT_EQ(first.size(), 1U);
        EXPECT_EQ(first.front().from, 0U);
        EXPECT_EQ(first.front().to, 5U);
        const uint64_t tested_after_first = detector.stats().candidates_tested;

        // Query 6 only has candidates 0 and 1 within search radius; both have |from-0|<=2 && |6-5|<=2.
        const auto suppressed = detector.detect(6U);
        EXPECT_TRUE(suppressed.empty());
        EXPECT_TRUE(detector.last_attempts().empty());
        EXPECT_EQ(detector.stats().candidates_tested, tested_after_first);

        // Query 9 is |9-5| = 4 > suppression_gap(2) away from (0, 5), so it must still be detected.
        const auto distant = detector.detect(9U);
        ASSERT_EQ(distant.size(), 1U);
        EXPECT_EQ(distant.front().to, 9U);
        EXPECT_GT(detector.stats().candidates_tested, tested_after_first);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(LoopClosureTest, WorkerTimeSlicedStateMachineCompletesAndDrains) {
    try {
        sycl::device device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        auto world_pts = make_6dof_room_points();
        // Add tiny deterministic 3D jitter so covariances are non-singular for LogDet rotation constraint.
        for (size_t i = 0; i < world_pts.size(); ++i) {
            const float phase = static_cast<float>(i);
            world_pts[i] += 0.005f * Eigen::Vector3f(std::sin(phase * 1.3f), std::cos(phase * 2.1f),
                                                     std::sin(phase * 3.7f));
        }
        const Eigen::Isometry3f T_true_from_to =
            Eigen::Translation3f(1.5f, -1.0f, 0.2f) *
            Eigen::AngleAxisf(0.35f, Eigen::Vector3f::UnitZ());
        const auto cloud_0 = make_cpu_cloud_with_cov(queue, world_pts, Eigen::Isometry3f::Identity());
        const auto cloud_5 = make_cpu_cloud_with_cov(queue, world_pts, T_true_from_to.inverse());

        auto params = make_test_loop_params();
        params.min_submap_gap = 5U;
        params.bnb.time_slice = std::chrono::milliseconds(1);
        params.bnb.score_batch_size = 16U;

        sycl_points::pipeline::LoopVerificationParams verification;
        verification.inlier_ratio_threshold = 0.5f;
        verification.max_translation_change = 2.0f;
        verification.max_rotation_change_deg = 15.0f;

        sycl_points::pipeline::LoopClosureWorker worker(queue, params, verification);
        for (size_t id = 0; id <= 5; ++id) {
            sycl_points::pipeline::LoopSubmapSnapshot snap;
            snap.id = id;
            snap.T_odom_S = Eigen::Isometry3f(Eigen::Translation3f(4.0f * static_cast<float>(id), 0.0f, 0.0f));
            snap.T_map_S = Eigen::Isometry3f::Identity();
            snap.registration_cloud = (id == 5U) ? cloud_5 : cloud_0;
            worker.enqueue_submap(std::move(snap));
        }

        // First call should start and leave the query active across multiple ticks.
        ASSERT_TRUE(worker.process_next());
        size_t ticks = 1U;
        while (worker.has_pending_work() && ticks < 2000U) {
            ASSERT_TRUE(worker.process_next());
            ++ticks;
        }
        EXPECT_GT(ticks, 1U);
        EXPECT_FALSE(worker.has_pending_work());

        const auto detections = worker.drain_results();
        ASSERT_EQ(detections.size(), 1U);
        EXPECT_EQ(detections.front().from, 0U);
        EXPECT_EQ(detections.front().to, 5U);
        const Eigen::Isometry3f pose_err = T_true_from_to.inverse() * detections.front().Z;
        EXPECT_LT(pose_err.translation().norm(), 0.15f);
        EXPECT_LT(Eigen::AngleAxisf(pose_err.rotation()).angle(), 0.05f);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(LoopClosureTest, WorkerFinishCancelClearsActiveQuerySafely) {
    try {
        sycl::device device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        const auto cloud = make_cpu_cloud_with_cov(queue, make_6dof_room_points());
        auto params = make_test_loop_params();
        params.min_submap_gap = 5U;
        params.bnb.time_slice = std::chrono::milliseconds(1);
        params.bnb.score_batch_size = 16U;

        sycl_points::pipeline::LoopClosureWorker worker(queue, params);
        for (size_t id = 0; id <= 5; ++id) {
            sycl_points::pipeline::LoopSubmapSnapshot snap;
            snap.id = id;
            snap.T_odom_S = Eigen::Isometry3f(Eigen::Translation3f(4.0f * static_cast<float>(id), 0.0f, 0.0f));
            snap.T_map_S = Eigen::Isometry3f::Identity();
            snap.registration_cloud = cloud;
            worker.enqueue_submap(std::move(snap));
        }

        // Advance into the active query state, then cancel immediately.
        EXPECT_TRUE(worker.process_next());
        EXPECT_TRUE(worker.has_pending_work());
        worker.finish(true);
        EXPECT_FALSE(worker.has_pending_work());
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(LoopClosureTest, DetectorUpdatePosesSyncsActiveQueryPose) {
    try {
        sycl::device device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        auto world_pts = make_6dof_room_points();
        // Add tiny deterministic 3D jitter so covariances are non-singular for LogDet rotation constraint.
        for (size_t i = 0; i < world_pts.size(); ++i) {
            const float phase = static_cast<float>(i);
            world_pts[i] += 0.005f * Eigen::Vector3f(std::sin(phase * 1.3f), std::cos(phase * 2.1f),
                                                     std::sin(phase * 3.7f));
        }
        const Eigen::Isometry3f T_true_from_to =
            Eigen::Translation3f(1.5f, -1.0f, 0.2f) *
            Eigen::AngleAxisf(0.35f, Eigen::Vector3f::UnitZ());
        const auto cloud_0 = make_cpu_cloud_with_cov(queue, world_pts, Eigen::Isometry3f::Identity());
        const auto cloud_5 = make_cpu_cloud_with_cov(queue, world_pts, T_true_from_to.inverse());

        auto params = make_test_loop_params();
        params.min_submap_gap = 5U;

        sycl_points::pipeline::LoopVerificationParams verification;
        verification.inlier_ratio_threshold = 0.5f;
        verification.max_translation_change = 2.0f;
        verification.max_rotation_change_deg = 15.0f;

        sycl_points::pipeline::LoopClosureDetector detector(queue, params, verification);
        for (size_t id = 0; id <= 5; ++id) {
            sycl_points::pipeline::LoopSubmapSnapshot snap;
            snap.id = id;
            snap.T_odom_S = Eigen::Isometry3f(Eigen::Translation3f(4.0f * static_cast<float>(id), 0.0f, 0.0f));
            snap.T_map_S = Eigen::Isometry3f::Identity();
            snap.registration_cloud = (id == 5U) ? cloud_5 : cloud_0;
            detector.add_submap(std::move(snap));
        }

        ASSERT_TRUE(detector.start_query(5U));
        ASSERT_TRUE(detector.has_active_query());

        // Apply a large common translation shift to both the active query and candidate.
        // Without syncing active_query_.query.T_map_S, the relative initial pose is off by ~112 m.
        const Eigen::Isometry3f shifted_pose(Eigen::Translation3f(100.0f, -50.0f, 0.0f));
        detector.update_poses({{0U, shifted_pose}, {5U, shifted_pose}});

        std::vector<sycl_points::pipeline::LoopClosureDetection> detections;
        std::vector<sycl_points::pipeline::LoopClosureAttempt> attempts;
        detector.step_query(std::chrono::milliseconds(0), nullptr, detections, attempts);
        EXPECT_FALSE(detector.has_active_query());

        ASSERT_EQ(detections.size(), 1U);
        EXPECT_EQ(detections.front().from, 0U);
        EXPECT_EQ(detections.front().to, 5U);
        const Eigen::Isometry3f pose_err = T_true_from_to.inverse() * detections.front().Z;
        EXPECT_LT(pose_err.translation().norm(), 0.15f);
        EXPECT_LT(Eigen::AngleAxisf(pose_err.rotation()).angle(), 0.05f);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(LoopClosureTest, ValidatesVerificationRegistrationParams) {
    const auto params = make_test_loop_params();

    {
        sycl_points::pipeline::LoopVerificationParams v;
        v.registration.reg_type = sycl_points::algorithms::registration::RegType::POINT_TO_POINT;
        EXPECT_THROW(sycl_points::pipeline::validate_loop_closure_params(params, v), std::invalid_argument);
    }
    {
        sycl_points::pipeline::LoopVerificationParams v;
        v.registration.max_correspondence_distance = 0.0f;
        EXPECT_THROW(sycl_points::pipeline::validate_loop_closure_params(params, v), std::invalid_argument);
    }
    {
        sycl_points::pipeline::LoopVerificationParams v;
        v.registration.max_iterations = 0U;
        EXPECT_THROW(sycl_points::pipeline::validate_loop_closure_params(params, v), std::invalid_argument);
    }
    {
        sycl_points::pipeline::LoopVerificationParams v;
        v.registration.robust.default_scale = 0.0f;
        EXPECT_THROW(sycl_points::pipeline::validate_loop_closure_params(params, v), std::invalid_argument);
    }
    {
        sycl_points::pipeline::LoopVerificationParams v;
        v.registration.rotation_constraint.weight = -0.1f;
        EXPECT_THROW(sycl_points::pipeline::validate_loop_closure_params(params, v), std::invalid_argument);
    }
    {
        sycl_points::pipeline::LoopVerificationParams v;
        v.registration.rotation_constraint.robust.default_scale = 0.0f;
        EXPECT_THROW(sycl_points::pipeline::validate_loop_closure_params(params, v), std::invalid_argument);
    }
    {
        sycl_points::pipeline::LoopVerificationParams v;
        v.registration.lm.lambda_factor = 1.0f;
        EXPECT_THROW(sycl_points::pipeline::validate_loop_closure_params(params, v), std::invalid_argument);
    }
    {
        sycl_points::pipeline::LoopVerificationParams v;
        v.registration.dogleg.eta1 = 0.8f;
        v.registration.dogleg.eta2 = 0.7f;
        EXPECT_THROW(sycl_points::pipeline::validate_loop_closure_params(params, v), std::invalid_argument);
    }
    {
        sycl_points::pipeline::LoopVerificationParams v;
        v.registration_robust_schedule.auto_scaling_iter = 0U;
        EXPECT_THROW(sycl_points::pipeline::validate_loop_closure_params(params, v), std::invalid_argument);
    }
    {
        sycl_points::pipeline::LoopVerificationParams v;
        v.registration_robust_schedule.auto_scale = true;
        v.registration_robust_schedule.init_scale = 2.0f;
        v.registration_robust_schedule.min_scale = 2.0f;
        EXPECT_THROW(sycl_points::pipeline::validate_loop_closure_params(params, v), std::invalid_argument);
    }
    {
        sycl_points::pipeline::LoopVerificationParams v;
        v.registration_robust_schedule.auto_scale = true;
        v.registration_robust_schedule.rotation_init_scale = 2.0f;
        v.registration_robust_schedule.rotation_min_scale = 3.0f;
        EXPECT_THROW(sycl_points::pipeline::validate_loop_closure_params(params, v), std::invalid_argument);
    }
}

TEST(LoopClosureTest, CustomVerificationRegistrationParams) {
    try {
        sycl::device device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        auto world_pts = make_6dof_room_points();
        // Add tiny deterministic 3D jitter so covariances are non-singular for LogDet rotation constraint.
        for (size_t i = 0; i < world_pts.size(); ++i) {
            const float phase = static_cast<float>(i);
            world_pts[i] += 0.005f * Eigen::Vector3f(std::sin(phase * 1.3f), std::cos(phase * 2.1f),
                                                     std::sin(phase * 3.7f));
        }
        const Eigen::Isometry3f T_true_from_to =
            Eigen::Translation3f(1.0f, -0.5f, 0.1f) * Eigen::AngleAxisf(0.25f, Eigen::Vector3f::UnitZ());
        const auto cloud_0 = make_cpu_cloud_with_cov(queue, world_pts, Eigen::Isometry3f::Identity());
        const auto cloud_5 = make_cpu_cloud_with_cov(queue, world_pts, T_true_from_to.inverse());

        auto params = make_test_loop_params();
        params.min_submap_gap = 5U;

        sycl_points::pipeline::LoopVerificationParams verification;
        verification.inlier_ratio_threshold = 0.5f;
        verification.max_translation_change = 2.0f;
        verification.max_rotation_change_deg = 15.0f;
        verification.registration.max_correspondence_distance = 1.5f;
        verification.registration.optimization_method =
            sycl_points::algorithms::registration::OptimizationMethod::LEVENBERG_MARQUARDT;
        verification.registration.robust.type = sycl_points::algorithms::robust::RobustLossType::HUBER;
        verification.registration.robust.default_scale = 2.0f;
        verification.registration.rotation_constraint.enable = true;
        verification.registration.rotation_constraint.weight = 1.0f;
        verification.registration.rotation_constraint.robust.default_scale = 5.0f;
        verification.registration_robust_schedule.auto_scale = true;
        verification.registration_robust_schedule.init_scale = 10.0f;
        verification.registration_robust_schedule.min_scale = 1.25f;
        verification.registration_robust_schedule.rotation_init_scale = 5.0f;
        verification.registration_robust_schedule.rotation_min_scale = 2.5f;
        verification.registration_robust_schedule.auto_scaling_iter = 3U;

        sycl_points::pipeline::LoopClosureDetector detector(queue, params, verification);
        for (size_t id = 0; id <= 5; ++id) {
            sycl_points::pipeline::LoopSubmapSnapshot snap;
            snap.id = id;
            snap.T_odom_S = Eigen::Isometry3f(Eigen::Translation3f(4.0f * static_cast<float>(id), 0.0f, 0.0f));
            snap.T_map_S = Eigen::Isometry3f::Identity();
            snap.registration_cloud = (id == 5U) ? cloud_5 : cloud_0;
            detector.add_submap(std::move(snap));
        }

        const auto detections = detector.detect(5U);
        ASSERT_EQ(detections.size(), 1U);
        EXPECT_EQ(detections.front().from, 0U);
        EXPECT_EQ(detections.front().to, 5U);
        ASSERT_FALSE(detector.last_attempts().empty());
        EXPECT_TRUE(detector.last_attempts().back().gicp_ran);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}
