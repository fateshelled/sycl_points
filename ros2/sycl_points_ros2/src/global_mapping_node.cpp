#include <tf2_ros/transform_broadcaster.h>

#include <Eigen/Geometry>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <iomanip>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sstream>
#include <std_msgs/msg/header.hpp>
#include <stdexcept>
#include <string>
#include <sycl_points_msgs/msg/mapping_scan.hpp>
#include <vector>

#include "sycl_points/io/point_cloud_writer.hpp"
#include "sycl_points/pipeline/global_mapping.hpp"
#include "sycl_points/ros2/convert.hpp"
#include "sycl_points/ros2/pose_graph_marker_publisher.hpp"
#include "sycl_points/utils/sycl_utils.hpp"
#include "sycl_points/utils/time_utils.hpp"

namespace sycl_points::ros2 {
namespace {

using MappingScanMsg = sycl_points_msgs::msg::MappingScan;
using CloudMsg = sensor_msgs::msg::PointCloud2;

struct Parameters {
    std::string frontend = "lo";
    std::string topic;
    std::string lidar_frame_id = "lidar";
    std::string odom_frame_id = "odom";
    std::string map_frame_id = "map";
    std::string device_vendor = "intel";
    std::string device_type = "gpu";
    std::string loop_device_vendor;
    std::string loop_device_type;

    bool publish_map = true;
    bool publish_pose_graph = true;
    bool save_global_map = true;
    /// @brief Wait for queued loop-closure queries to finish when the node shuts down.
    bool loop_wait_on_shutdown = true;
    double output_voxel_size = 0.1;
    int publish_period_ms = 1000;
    int tf_publish_period_ms = 100;
    int processing_period_ms = 10;
    int loop_processing_period_ms = 50;
    int submap_write_period_ms = 1000;
    int queue_capacity = 50;
    int max_scans_per_cycle = 10;
    bool require_deskewed = false;
    bool log_each_scan = false;

    pipeline::GlobalMappingParams mapping;
};

Parameters declare_backend_parameters(rclcpp::Node* node) {
    Parameters params;
    params.frontend = node->declare_parameter<std::string>("backend/frontend", params.frontend);
    params.topic = node->declare_parameter<std::string>("backend/topic", params.topic);
    params.lidar_frame_id = node->declare_parameter<std::string>("lidar_frame_id", params.lidar_frame_id);
    params.odom_frame_id = node->declare_parameter<std::string>("odom_frame_id", params.odom_frame_id);
    params.map_frame_id = node->declare_parameter<std::string>("backend/map_frame_id", params.map_frame_id);
    const std::string fallback_device_vendor =
        node->declare_parameter<std::string>("sycl/device_vendor", params.device_vendor);
    const std::string fallback_device_type =
        node->declare_parameter<std::string>("sycl/device_type", params.device_type);
    const std::string backend_device_vendor = node->declare_parameter<std::string>("backend/sycl/device_vendor", "");
    const std::string backend_device_type = node->declare_parameter<std::string>("backend/sycl/device_type", "");
    params.device_vendor = backend_device_vendor.empty() ? fallback_device_vendor : backend_device_vendor;
    params.device_type = backend_device_type.empty() ? fallback_device_type : backend_device_type;
    const std::string loop_device_vendor = node->declare_parameter<std::string>("backend/loop/sycl/device_vendor", "");
    const std::string loop_device_type = node->declare_parameter<std::string>("backend/loop/sycl/device_type", "");
    params.loop_device_vendor = loop_device_vendor.empty() ? params.device_vendor : loop_device_vendor;
    params.loop_device_type = loop_device_type.empty() ? params.device_type : loop_device_type;

    params.publish_map = node->declare_parameter<bool>("backend/publish_map", params.publish_map);
    params.publish_pose_graph =
        node->declare_parameter<bool>("backend/publish_pose_graph", params.publish_pose_graph);
    params.save_global_map = node->declare_parameter<bool>("backend/save_global_map", params.save_global_map);
    params.loop_wait_on_shutdown =
        node->declare_parameter<bool>("backend/loop/wait_on_shutdown", params.loop_wait_on_shutdown);
    params.output_voxel_size = node->declare_parameter<double>("backend/output_voxel_size", params.output_voxel_size);
    params.publish_period_ms = node->declare_parameter<int>("backend/publish_period_ms", params.publish_period_ms);
    params.tf_publish_period_ms =
        node->declare_parameter<int>("backend/tf_publish_period_ms", params.tf_publish_period_ms);
    params.processing_period_ms =
        node->declare_parameter<int>("backend/processing_period_ms", params.processing_period_ms);
    params.loop_processing_period_ms =
        node->declare_parameter<int>("backend/loop/processing_period_ms", params.loop_processing_period_ms);
    params.submap_write_period_ms =
        node->declare_parameter<int>("backend/submap/write_period_ms", params.submap_write_period_ms);
    params.queue_capacity = node->declare_parameter<int>("backend/queue_capacity", params.queue_capacity);
    params.max_scans_per_cycle =
        node->declare_parameter<int>("backend/max_scans_per_cycle", params.max_scans_per_cycle);
    params.require_deskewed = node->declare_parameter<bool>("backend/require_deskewed", params.require_deskewed);
    params.log_each_scan = node->declare_parameter<bool>("backend/log_each_scan", false);
    params.mapping.retain_processing_history = false;

    params.mapping.scan_box_filter.enable = node->declare_parameter<bool>("backend/scan/preprocess/box_filter/enable",
                                                                          params.mapping.scan_box_filter.enable);
    params.mapping.scan_box_filter.min = static_cast<float>(
        node->declare_parameter<double>("backend/scan/preprocess/box_filter/min", params.mapping.scan_box_filter.min));
    params.mapping.scan_box_filter.max = static_cast<float>(
        node->declare_parameter<double>("backend/scan/preprocess/box_filter/max", params.mapping.scan_box_filter.max));

    params.mapping.voxel_size =
        static_cast<float>(node->declare_parameter<double>("backend/submap/voxel_size", params.mapping.voxel_size));
    params.mapping.free_space_updates_enabled =
        node->declare_parameter<bool>("backend/submap/free_space_updates", params.mapping.free_space_updates_enabled);
    params.mapping.free_space_existing_only = node->declare_parameter<bool>(
        "backend/submap/free_space_existing_only", params.mapping.free_space_existing_only);
    params.mapping.registration_voxel_size = static_cast<float>(
        node->declare_parameter<double>("backend/registration/voxel_size", params.mapping.registration_voxel_size));
    params.mapping.registration_inlier_ratio_threshold = static_cast<float>(node->declare_parameter<double>(
        "backend/registration/inlier_ratio_threshold", params.mapping.registration_inlier_ratio_threshold));
    params.mapping.registration_max_translation_change = static_cast<float>(node->declare_parameter<double>(
        "backend/registration/max_translation_change", params.mapping.registration_max_translation_change));
    params.mapping.registration_max_rotation_change_deg = static_cast<float>(node->declare_parameter<double>(
        "backend/registration/max_rotation_change_deg", params.mapping.registration_max_rotation_change_deg));
    const int64_t adjacent_max_gap = node->declare_parameter<int64_t>(
        "backend/registration/adjacent_max_gap", static_cast<int64_t>(params.mapping.adjacent_max_gap));
    params.mapping.adjacent_max_distance = static_cast<float>(node->declare_parameter<double>(
        "backend/registration/adjacent_max_distance", params.mapping.adjacent_max_distance));
    if (adjacent_max_gap < 1) {
        throw std::invalid_argument("backend/registration/adjacent_max_gap must be at least 1");
    }
    params.mapping.adjacent_max_gap = static_cast<size_t>(adjacent_max_gap);

    auto& reg = params.mapping.registration;
    reg.max_correspondence_distance = static_cast<float>(node->declare_parameter<double>(
        "backend/registration/max_correspondence_distance", reg.max_correspondence_distance));
    const int64_t reg_total_iterations = node->declare_parameter<int64_t>(
        "backend/registration/total_iterations", static_cast<int64_t>(reg.max_iterations));
    if (reg_total_iterations <= 0) {
        throw std::invalid_argument("backend/registration/total_iterations must be positive");
    }
    reg.max_iterations = static_cast<size_t>(reg_total_iterations);
    reg.criteria.translation = static_cast<float>(node->declare_parameter<double>(
        "backend/registration/criteria/translation", reg.criteria.translation));
    reg.criteria.rotation = static_cast<float>(node->declare_parameter<double>(
        "backend/registration/criteria/rotation", reg.criteria.rotation));
    const std::string reg_robust_type =
        node->declare_parameter<std::string>("backend/registration/robust/type", "NONE");
    reg.robust.type = algorithms::robust::RobustLossType_from_string(reg_robust_type);
    reg.robust.default_scale = static_cast<float>(node->declare_parameter<double>(
        "backend/registration/robust/default_scale", reg.robust.default_scale));
    auto& reg_robust = params.mapping.registration_robust_schedule;
    reg_robust.auto_scale =
        node->declare_parameter<bool>("backend/registration/robust/auto_scale", reg_robust.auto_scale);
    const int64_t reg_robust_iter = node->declare_parameter<int64_t>(
        "backend/registration/robust/auto_scaling_iter", static_cast<int64_t>(reg_robust.auto_scaling_iter));
    if (reg_robust_iter <= 0) {
        throw std::invalid_argument("backend/registration/robust/auto_scaling_iter must be positive");
    }
    reg_robust.auto_scaling_iter = static_cast<size_t>(reg_robust_iter);
    reg_robust.init_scale = static_cast<float>(
        node->declare_parameter<double>("backend/registration/robust/init_scale", reg_robust.init_scale));
    reg_robust.min_scale = static_cast<float>(
        node->declare_parameter<double>("backend/registration/robust/min_scale", reg_robust.min_scale));
    reg.rotation_constraint.enable = node->declare_parameter<bool>(
        "backend/registration/rotation_constraint/enable", reg.rotation_constraint.enable);
    reg.rotation_constraint.weight = static_cast<float>(node->declare_parameter<double>(
        "backend/registration/rotation_constraint/weight", reg.rotation_constraint.weight));
    reg.rotation_constraint.robust.default_scale = static_cast<float>(node->declare_parameter<double>(
        "backend/registration/rotation_constraint/robust/default_scale",
        reg.rotation_constraint.robust.default_scale));
    reg_robust.rotation_init_scale = static_cast<float>(node->declare_parameter<double>(
        "backend/registration/rotation_constraint/robust/init_scale", reg_robust.rotation_init_scale));
    reg_robust.rotation_min_scale = static_cast<float>(node->declare_parameter<double>(
        "backend/registration/rotation_constraint/robust/min_scale", reg_robust.rotation_min_scale));
    const std::string reg_opt_method =
        node->declare_parameter<std::string>("backend/registration/optimization_method", "GN");
    reg.optimization_method = algorithms::registration::OptimizationMethod_from_string(reg_opt_method);
    reg.gn.lambda = static_cast<float>(
        node->declare_parameter<double>("backend/registration/gn/lambda", reg.gn.lambda));
    const int64_t reg_lm_max_inner = node->declare_parameter<int64_t>(
        "backend/registration/lm/max_inner_iterations",
        static_cast<int64_t>(reg.lm.max_inner_iterations));
    if (reg_lm_max_inner <= 0) {
        throw std::invalid_argument("backend/registration/lm/max_inner_iterations must be positive");
    }
    reg.lm.max_inner_iterations = static_cast<size_t>(reg_lm_max_inner);
    reg.lm.lambda_factor = static_cast<float>(
        node->declare_parameter<double>("backend/registration/lm/lambda_factor", reg.lm.lambda_factor));
    reg.lm.init_lambda = static_cast<float>(
        node->declare_parameter<double>("backend/registration/lm/init_lambda", reg.lm.init_lambda));
    reg.lm.max_lambda = static_cast<float>(
        node->declare_parameter<double>("backend/registration/lm/max_lambda", reg.lm.max_lambda));
    reg.lm.min_lambda = static_cast<float>(
        node->declare_parameter<double>("backend/registration/lm/min_lambda", reg.lm.min_lambda));
    reg.dogleg.initial_trust_region_radius = static_cast<float>(node->declare_parameter<double>(
        "backend/registration/dogleg/initial_trust_region_radius", reg.dogleg.initial_trust_region_radius));
    reg.dogleg.min_trust_region_radius = static_cast<float>(node->declare_parameter<double>(
        "backend/registration/dogleg/min_trust_region_radius", reg.dogleg.min_trust_region_radius));
    reg.dogleg.max_trust_region_radius = static_cast<float>(node->declare_parameter<double>(
        "backend/registration/dogleg/max_trust_region_radius", reg.dogleg.max_trust_region_radius));
    reg.dogleg.eta1 = static_cast<float>(
        node->declare_parameter<double>("backend/registration/dogleg/eta1", reg.dogleg.eta1));
    reg.dogleg.eta2 = static_cast<float>(
        node->declare_parameter<double>("backend/registration/dogleg/eta2", reg.dogleg.eta2));
    reg.dogleg.gamma_decrease = static_cast<float>(node->declare_parameter<double>(
        "backend/registration/dogleg/gamma_decrease", reg.dogleg.gamma_decrease));
    reg.dogleg.gamma_increase = static_cast<float>(node->declare_parameter<double>(
        "backend/registration/dogleg/gamma_increase", reg.dogleg.gamma_increase));
    reg.verbose = node->declare_parameter<bool>("backend/registration/verbose", reg.verbose);
    params.mapping.loop_closure.enable =
        node->declare_parameter<bool>("backend/loop/enable", params.mapping.loop_closure.enable);
    const int64_t loop_min_submap_gap = node->declare_parameter<int64_t>(
        "backend/loop/min_submap_gap", static_cast<int64_t>(params.mapping.loop_closure.min_submap_gap));
    const int64_t loop_suppression_gap = node->declare_parameter<int64_t>(
        "backend/loop/suppression_gap", static_cast<int64_t>(params.mapping.loop_closure.suppression_gap));
    params.mapping.loop_closure.min_travel_distance = static_cast<float>(node->declare_parameter<double>(
        "backend/loop/min_travel_distance", params.mapping.loop_closure.min_travel_distance));
    params.mapping.loop_closure.search_radius = static_cast<float>(
        node->declare_parameter<double>("backend/loop/search_radius", params.mapping.loop_closure.search_radius));
    const int64_t loop_max_candidates = node->declare_parameter<int64_t>(
        "backend/loop/max_candidates_per_submap",
        static_cast<int64_t>(params.mapping.loop_closure.max_candidates_per_submap));
    const int64_t loop_max_loops = node->declare_parameter<int64_t>(
        "backend/loop/max_loops_per_submap", static_cast<int64_t>(params.mapping.loop_closure.max_loops_per_submap));
    const int64_t loop_max_pending_queries = node->declare_parameter<int64_t>(
        "backend/loop/max_pending_queries", static_cast<int64_t>(params.mapping.loop_closure.max_pending_queries));
    params.mapping.loop_closure.bnb_voxel_size = static_cast<float>(node->declare_parameter<double>(
        "backend/loop/branch_and_bound/voxel_size", params.mapping.loop_closure.bnb_voxel_size));
    params.mapping.loop_closure.bnb.min_resolution = static_cast<float>(node->declare_parameter<double>(
        "backend/loop/branch_and_bound/min_resolution", params.mapping.loop_closure.bnb.min_resolution));
    const int64_t bnb_max_level = node->declare_parameter<int64_t>(
        "backend/loop/branch_and_bound/max_level", static_cast<int64_t>(params.mapping.loop_closure.bnb.max_level));
    const int64_t bnb_branch_factor = node->declare_parameter<int64_t>(
        "backend/loop/branch_and_bound/branch_factor",
        static_cast<int64_t>(params.mapping.loop_closure.bnb.branch_factor));
    params.mapping.loop_closure.bnb.score_threshold_ratio = static_cast<float>(node->declare_parameter<double>(
        "backend/loop/branch_and_bound/score_threshold_ratio",
        params.mapping.loop_closure.bnb.score_threshold_ratio));
    const int64_t bnb_score_batch_size = node->declare_parameter<int64_t>(
        "backend/loop/branch_and_bound/score_batch_size",
        static_cast<int64_t>(params.mapping.loop_closure.bnb.score_batch_size));
    params.mapping.loop_closure.bnb_search_translation.x() = static_cast<float>(node->declare_parameter<double>(
        "backend/loop/branch_and_bound/search_translation/x",
        params.mapping.loop_closure.bnb_search_translation.x()));
    params.mapping.loop_closure.bnb_search_translation.y() = static_cast<float>(node->declare_parameter<double>(
        "backend/loop/branch_and_bound/search_translation/y",
        params.mapping.loop_closure.bnb_search_translation.y()));
    params.mapping.loop_closure.bnb_search_translation.z() = static_cast<float>(node->declare_parameter<double>(
        "backend/loop/branch_and_bound/search_translation/z",
        params.mapping.loop_closure.bnb_search_translation.z()));
    params.mapping.loop_closure.bnb_search_rpy.x() = static_cast<float>(node->declare_parameter<double>(
        "backend/loop/branch_and_bound/search_rpy/roll", params.mapping.loop_closure.bnb_search_rpy.x()));
    params.mapping.loop_closure.bnb_search_rpy.y() = static_cast<float>(node->declare_parameter<double>(
        "backend/loop/branch_and_bound/search_rpy/pitch", params.mapping.loop_closure.bnb_search_rpy.y()));
    params.mapping.loop_closure.bnb_search_rpy.z() = static_cast<float>(node->declare_parameter<double>(
        "backend/loop/branch_and_bound/search_rpy/yaw", params.mapping.loop_closure.bnb_search_rpy.z()));
    params.mapping.loop_closure.bnb.enable_timeout = node->declare_parameter<bool>(
        "backend/loop/branch_and_bound/enable_timeout", params.mapping.loop_closure.bnb.enable_timeout);
    const int64_t bnb_timeout_ms = node->declare_parameter<int64_t>(
        "backend/loop/branch_and_bound/timeout_ms",
        static_cast<int64_t>(params.mapping.loop_closure.bnb.timeout.count()));
    const int64_t bnb_time_slice_ms = node->declare_parameter<int64_t>(
        "backend/loop/branch_and_bound/time_slice_ms",
        static_cast<int64_t>(params.mapping.loop_closure.bnb.time_slice.count()));
    params.mapping.loop_closure.bnb.optimality_gap_ratio = static_cast<float>(node->declare_parameter<double>(
        "backend/loop/branch_and_bound/optimality_gap_ratio", params.mapping.loop_closure.bnb.optimality_gap_ratio));
    params.mapping.loop_closure.bnb.accept_best_on_timeout = node->declare_parameter<bool>(
        "backend/loop/branch_and_bound/accept_best_on_timeout",
        params.mapping.loop_closure.bnb.accept_best_on_timeout);

    if (loop_min_submap_gap < 2) {
        throw std::invalid_argument("backend/loop/min_submap_gap must be at least 2");
    }
    if (loop_suppression_gap < 0) {
        throw std::invalid_argument("backend/loop/suppression_gap must not be negative");
    }
    if (loop_max_candidates <= 0) {
        throw std::invalid_argument("backend/loop/max_candidates_per_submap must be positive");
    }
    if (loop_max_loops <= 0) {
        throw std::invalid_argument("backend/loop/max_loops_per_submap must be positive");
    }
    if (loop_max_pending_queries < 0) {
        throw std::invalid_argument("backend/loop/max_pending_queries must not be negative");
    }
    if (bnb_max_level < 0) {
        throw std::invalid_argument("backend/loop/branch_and_bound/max_level must not be negative");
    }
    if (bnb_branch_factor < 2) {
        throw std::invalid_argument("backend/loop/branch_and_bound/branch_factor must be at least 2");
    }
    if (bnb_score_batch_size <= 0) {
        throw std::invalid_argument("backend/loop/branch_and_bound/score_batch_size must be positive");
    }
    if (bnb_timeout_ms < 0) {
        throw std::invalid_argument("backend/loop/branch_and_bound/timeout_ms must not be negative");
    }
    if (bnb_time_slice_ms < 0) {
        throw std::invalid_argument("backend/loop/branch_and_bound/time_slice_ms must not be negative");
    }
    if (!std::isfinite(params.mapping.loop_closure.bnb.optimality_gap_ratio) ||
        params.mapping.loop_closure.bnb.optimality_gap_ratio < 0.0f) {
        throw std::invalid_argument("backend/loop/branch_and_bound/optimality_gap_ratio must be finite and non-negative");
    }
    params.mapping.loop_closure.min_submap_gap = static_cast<size_t>(loop_min_submap_gap);
    params.mapping.loop_closure.suppression_gap = static_cast<size_t>(loop_suppression_gap);
    params.mapping.loop_closure.max_candidates_per_submap = static_cast<size_t>(loop_max_candidates);
    params.mapping.loop_closure.max_loops_per_submap = static_cast<size_t>(loop_max_loops);
    params.mapping.loop_closure.max_pending_queries = static_cast<size_t>(loop_max_pending_queries);
    params.mapping.loop_closure.bnb.max_level = static_cast<int>(bnb_max_level);
    params.mapping.loop_closure.bnb.branch_factor = static_cast<int>(bnb_branch_factor);
    params.mapping.loop_closure.bnb.score_batch_size = static_cast<size_t>(bnb_score_batch_size);
    params.mapping.loop_closure.bnb.timeout = std::chrono::milliseconds(bnb_timeout_ms);
    params.mapping.loop_closure.bnb.time_slice = std::chrono::milliseconds(bnb_time_slice_ms);

    params.mapping.loop_inlier_ratio_threshold = static_cast<float>(node->declare_parameter<double>(
        "backend/loop/inlier_ratio_threshold", params.mapping.loop_inlier_ratio_threshold));
    params.mapping.loop_max_translation_change = static_cast<float>(node->declare_parameter<double>(
        "backend/loop/max_translation_change", params.mapping.loop_max_translation_change));
    params.mapping.loop_max_rotation_change_deg = static_cast<float>(node->declare_parameter<double>(
        "backend/loop/max_rotation_change_deg", params.mapping.loop_max_rotation_change_deg));
    params.mapping.odom_fallback_sigma_rotation = static_cast<float>(node->declare_parameter<double>(
        "backend/graph/odom_fallback_sigma_rotation", params.mapping.odom_fallback_sigma_rotation));
    params.mapping.odom_fallback_sigma_translation = static_cast<float>(node->declare_parameter<double>(
        "backend/graph/odom_fallback_sigma_translation", params.mapping.odom_fallback_sigma_translation));
    params.mapping.gicp_information_scale = static_cast<float>(
        node->declare_parameter<double>("backend/graph/gicp_information_scale", params.mapping.gicp_information_scale));
    params.mapping.gravity_prior.enable = node->declare_parameter<bool>(
        "backend/graph/gravity_prior/enable", params.mapping.gravity_prior.enable);
    params.mapping.gravity_prior.sigma_rad = static_cast<float>(node->declare_parameter<double>(
        "backend/graph/gravity_prior/sigma_rad", params.mapping.gravity_prior.sigma_rad));
    params.mapping.gravity_prior.huber_delta_rad = static_cast<float>(node->declare_parameter<double>(
        "backend/graph/gravity_prior/huber_delta_rad", params.mapping.gravity_prior.huber_delta_rad));
    const int64_t gravity_min_observations = node->declare_parameter<int64_t>(
        "backend/graph/gravity_prior/min_observations",
        static_cast<int64_t>(params.mapping.gravity_prior.min_observations));
    if (gravity_min_observations < 1) {
        throw std::invalid_argument("backend/graph/gravity_prior/min_observations must be at least 1");
    }
    params.mapping.gravity_prior.min_observations = static_cast<size_t>(gravity_min_observations);
    const int64_t graph_max_iterations = node->declare_parameter<int64_t>(
        "backend/graph/max_iterations", static_cast<int64_t>(params.mapping.graph_solver.max_iterations));
    const int64_t graph_max_inner_iterations = node->declare_parameter<int64_t>(
        "backend/graph/max_inner_iterations", static_cast<int64_t>(params.mapping.graph_solver.max_inner_iterations));
    params.mapping.graph_solver.init_lambda =
        node->declare_parameter<double>("backend/graph/init_lambda", params.mapping.graph_solver.init_lambda);
    params.mapping.graph_solver.min_lambda =
        node->declare_parameter<double>("backend/graph/min_lambda", params.mapping.graph_solver.min_lambda);
    params.mapping.graph_solver.max_lambda =
        node->declare_parameter<double>("backend/graph/max_lambda", params.mapping.graph_solver.max_lambda);
    params.mapping.graph_solver.lambda_factor =
        node->declare_parameter<double>("backend/graph/lambda_factor", params.mapping.graph_solver.lambda_factor);
    params.mapping.graph_solver.convergence_rotation = node->declare_parameter<double>(
        "backend/graph/convergence_rotation", params.mapping.graph_solver.convergence_rotation);
    params.mapping.graph_solver.convergence_translation = node->declare_parameter<double>(
        "backend/graph/convergence_translation", params.mapping.graph_solver.convergence_translation);
    params.mapping.graph_solver.convergence_relative_cost = node->declare_parameter<double>(
        "backend/graph/convergence_relative_cost", params.mapping.graph_solver.convergence_relative_cost);
    const std::string graph_robust_loss = node->declare_parameter<std::string>("backend/graph/robust_loss", "none");
    params.mapping.graph_solver.robust_scale =
        node->declare_parameter<double>("backend/graph/robust_scale", params.mapping.graph_solver.robust_scale);
    params.mapping.output_directory =
        node->declare_parameter<std::string>("backend/output_directory", params.mapping.output_directory);

    if (graph_max_iterations <= 0) {
        throw std::invalid_argument("backend/graph/max_iterations must be positive");
    }
    if (graph_max_inner_iterations <= 0) {
        throw std::invalid_argument("backend/graph/max_inner_iterations must be positive");
    }
    params.mapping.graph_solver.max_iterations = static_cast<size_t>(graph_max_iterations);
    params.mapping.graph_solver.max_inner_iterations = static_cast<size_t>(graph_max_inner_iterations);
    params.mapping.graph_solver.robust_loss = algorithms::graph::pose_graph_robust_loss_from_string(graph_robust_loss);

    const int64_t initial_capacity = node->declare_parameter<int64_t>(
        "backend/submap/initial_capacity", static_cast<int64_t>(params.mapping.initial_capacity));
    const int64_t restart_load_capacity = node->declare_parameter<int64_t>(
        "backend/submap/restart_load_capacity", static_cast<int64_t>(params.mapping.submap_restart_load_capacity));
    params.mapping.submap_restart_range_ratio = static_cast<float>(node->declare_parameter<double>(
        "backend/submap/restart_range_ratio", params.mapping.submap_restart_range_ratio));
    params.mapping.submap_restart_min_distance = static_cast<float>(node->declare_parameter<double>(
        "backend/submap/restart_min_distance", params.mapping.submap_restart_min_distance));
    params.mapping.submap_restart_max_distance = static_cast<float>(node->declare_parameter<double>(
        "backend/submap/restart_max_distance", params.mapping.submap_restart_max_distance));
    params.mapping.submap_restart_max_rotation_deg = static_cast<float>(node->declare_parameter<double>(
        "backend/submap/restart_max_rotation_deg", params.mapping.submap_restart_max_rotation_deg));
    const int64_t overlap_frames = node->declare_parameter<int64_t>(
        "backend/submap/overlap_frames", static_cast<int64_t>(params.mapping.overlap_frames));
    const int64_t covariance_neighbor_num = node->declare_parameter<int64_t>(
        "backend/covariance/neighbor_num", static_cast<int64_t>(params.mapping.covariance_neighbor_num));

    if (initial_capacity <= 0) {
        throw std::invalid_argument("backend/submap/initial_capacity must be positive");
    }
    if (restart_load_capacity <= 0) {
        throw std::invalid_argument("backend/submap/restart_load_capacity must be positive");
    }
    if (overlap_frames < 0) {
        throw std::invalid_argument("backend/submap/overlap_frames must not be negative");
    }
    if (covariance_neighbor_num < 4) {
        throw std::invalid_argument("backend/covariance/neighbor_num must be at least 4");
    }

    // The remaining values are validated by GlobalMapping.
    params.mapping.initial_capacity = static_cast<size_t>(initial_capacity);
    params.mapping.submap_restart_load_capacity = static_cast<size_t>(restart_load_capacity);
    params.mapping.overlap_frames = static_cast<size_t>(overlap_frames);
    params.mapping.covariance_neighbor_num = static_cast<size_t>(covariance_neighbor_num);

    if (params.topic.empty()) {
        params.topic = params.frontend == "lio" ? "sycl_lio/mapping_scan" : "sycl_lo/mapping_scan";
    }
    if (params.frontend != "lo" && params.frontend != "lio") {
        throw std::invalid_argument("backend/frontend must be 'lo' or 'lio'");
    }
    return params;
}

Eigen::Isometry3f pose_from_msg(const geometry_msgs::msg::Pose& pose) {
    Eigen::Quaternionf quaternion(pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z);
    if (!quaternion.coeffs().allFinite() || quaternion.norm() < 1e-6f) {
        throw std::invalid_argument("invalid quaternion in MappingScan.lidar_pose");
    }
    Eigen::Isometry3f transform = Eigen::Isometry3f::Identity();
    transform.linear() = quaternion.normalized().toRotationMatrix();
    transform.translation() = Eigen::Vector3f(pose.position.x, pose.position.y, pose.position.z);
    if (!transform.matrix().allFinite()) {
        throw std::invalid_argument("invalid translation in MappingScan.lidar_pose");
    }
    return transform;
}

double stamp_seconds(const builtin_interfaces::msg::Time& stamp) {
    return static_cast<double>(stamp.sec) + static_cast<double>(stamp.nanosec) * 1e-9;
}

}  // namespace

class GlobalMappingNode : public rclcpp::Node {
public:
    explicit GlobalMappingNode(const rclcpp::NodeOptions& options)
        : Node("global_mapping", options), parameters_(declare_backend_parameters(this)) {
        const auto device =
            sycl_utils::device_selector::select_device(this->parameters_.device_vendor, this->parameters_.device_type);
        this->queue_ = std::make_unique<sycl_utils::DeviceQueue>(device);
        this->queue_->print_device_info();
        if (this->parameters_.mapping.loop_closure.enable) {
            if (this->parameters_.loop_device_vendor == this->parameters_.device_vendor &&
                this->parameters_.loop_device_type == this->parameters_.device_type) {
                this->loop_queue_.emplace(this->queue_->get_context(), device);
            } else {
                const auto loop_device = sycl_utils::device_selector::select_device(
                    this->parameters_.loop_device_vendor, this->parameters_.loop_device_type);
                if (loop_device == device) {
                    this->loop_queue_.emplace(this->queue_->get_context(), loop_device);
                } else {
                    this->loop_queue_.emplace(loop_device);
                }
            }
        }

        this->msg_buffer_ = std::make_shared<shared_vector<uint8_t>>(*this->queue_->ptr);
        this->scan_cloud_ = std::make_shared<PointCloudShared>(*this->queue_);
        this->map_cloud_ = std::make_unique<PointCloudShared>(*this->queue_);

        // Saved submaps are grouped per session so a frontend restart cannot overwrite them.
        this->base_output_directory_ = this->parameters_.mapping.output_directory;
        this->parameters_.mapping.async_submap_pcd = true;
        this->parameters_.mapping.output_directory = this->session_output_directory();
        this->mapping_ =
            std::make_shared<pipeline::GlobalMapping>(*this->queue_, this->parameters_.mapping, this->loop_queue_);

        this->map_pub_ = this->create_publisher<CloudMsg>(
            "sycl_map/global_map", rclcpp::QoS(rclcpp::KeepLast(1)).transient_local().reliable());
        if (this->parameters_.publish_pose_graph) {
            this->graph_marker_publisher_ = std::make_unique<PoseGraphMarkerPublisher>(*this, "sycl_map/pose_graph");
        }
        this->tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);

        this->subscription_group_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        rclcpp::SubscriptionOptions subscription_options;
        subscription_options.callback_group = this->subscription_group_;
        this->subscription_ = this->create_subscription<MappingScanMsg>(
            this->parameters_.topic, rclcpp::QoS(rclcpp::KeepLast(100)).reliable(),
            [this](MappingScanMsg::ConstSharedPtr msg) { this->on_mapping_scan(std::move(msg)); },
            subscription_options);

        this->processing_group_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        const auto period = std::chrono::milliseconds(std::max(1, this->parameters_.processing_period_ms));
        this->processing_timer_ =
            this->create_wall_timer(period, [this] { this->process_queue(); }, this->processing_group_);

        if (this->parameters_.mapping.loop_closure.enable) {
            this->loop_closure_group_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
            const auto loop_period =
                std::chrono::milliseconds(std::max(1, this->parameters_.loop_processing_period_ms));
            this->loop_closure_timer_ =
                this->create_wall_timer(loop_period, [this] { this->process_loop_closure(); },
                                        this->loop_closure_group_);
        }

        if (!this->base_output_directory_.empty()) {
            this->submap_write_group_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
            const auto write_period =
                std::chrono::milliseconds(std::max(1, this->parameters_.submap_write_period_ms));
            this->submap_write_timer_ =
                this->create_wall_timer(write_period, [this] { this->process_submap_write(); },
                                        this->submap_write_group_);
        }

        this->tf_publish_group_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        const auto tf_publish_period = std::chrono::milliseconds(std::max(1, this->parameters_.tf_publish_period_ms));
        this->tf_publish_timer_ = this->create_wall_timer(
            tf_publish_period, [this] { this->publish_map_to_odom(); }, this->tf_publish_group_);

        if (this->parameters_.publish_map) {
            this->map_publish_group_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
            const auto publish_period = std::chrono::milliseconds(std::max(1, this->parameters_.publish_period_ms));
            this->map_publish_timer_ =
                this->create_wall_timer(publish_period, [this] { this->publish_map(); }, this->map_publish_group_);
        }

        RCLCPP_INFO(this->get_logger(),
                    "Global mapping backend: frontend=%s topic=%s lidar_frame=%s voxel=%.3f "
                    "box_filter=%s[%.2f, %.2f] restart[range_ratio=%.2f dist=[%.1f, %.1f]m rot=%.1fdeg cap=%zu] "
                    "device=%s (%s/%s)",
                    this->parameters_.frontend.c_str(), this->parameters_.topic.c_str(),
                    this->parameters_.lidar_frame_id.c_str(), this->parameters_.mapping.voxel_size,
                    this->parameters_.mapping.scan_box_filter.enable ? "on" : "off",
                    this->parameters_.mapping.scan_box_filter.min, this->parameters_.mapping.scan_box_filter.max,
                    this->parameters_.mapping.submap_restart_range_ratio,
                    this->parameters_.mapping.submap_restart_min_distance,
                    this->parameters_.mapping.submap_restart_max_distance,
                    this->parameters_.mapping.submap_restart_max_rotation_deg,
                    this->parameters_.mapping.submap_restart_load_capacity,
                    device.get_info<sycl::info::device::name>().c_str(), this->parameters_.device_vendor.c_str(),
                    this->parameters_.device_type.c_str());
        if (this->parameters_.mapping.loop_closure.enable && this->loop_queue_.has_value()) {
            RCLCPP_INFO(this->get_logger(),
                        "Loop closure timer enabled: period=%dms radius=%.1fm min_gap=%zu min_dist=%.1fm "
                        "bnb_res=%.2fm device=%s (%s/%s)",
                        std::max(1, this->parameters_.loop_processing_period_ms),
                        this->parameters_.mapping.loop_closure.search_radius,
                        this->parameters_.mapping.loop_closure.min_submap_gap,
                        this->parameters_.mapping.loop_closure.min_travel_distance,
                        this->parameters_.mapping.loop_closure.bnb.min_resolution,
                        this->loop_queue_->get_device().get_info<sycl::info::device::name>().c_str(),
                        this->parameters_.loop_device_vendor.c_str(), this->parameters_.loop_device_type.c_str());
        }
        if (!this->parameters_.mapping.output_directory.empty()) {
            RCLCPP_INFO(this->get_logger(), "Saving submaps to %s (timer period=%dms)",
                        this->parameters_.mapping.output_directory.c_str(),
                        std::max(1, this->parameters_.submap_write_period_ms));
            if (this->parameters_.save_global_map) {
                RCLCPP_INFO(this->get_logger(), "Saving the merged global map to %s/global_map.pcd",
                            this->parameters_.mapping.output_directory.c_str());
            }
        }
    }

    ~GlobalMappingNode() override {
        if (this->processing_timer_) {
            this->processing_timer_->cancel();
        }
        if (this->loop_closure_timer_) {
            this->loop_closure_timer_->cancel();
        }
        if (this->submap_write_timer_) {
            this->submap_write_timer_->cancel();
        }
        if (this->tf_publish_timer_) {
            this->tf_publish_timer_->cancel();
        }
        if (this->map_publish_timer_) {
            this->map_publish_timer_->cancel();
        }
        if (!this->parameters_.loop_wait_on_shutdown) {
            if (auto mapping = this->current_mapping()) {
                mapping->request_cancel_loop_closure();
            }
        }
        try {
            // The executor completes in-flight callbacks before destruction; these locks preserve lock order.
            std::lock_guard<std::mutex> mapping_lock(this->mapping_mutex_);
            std::lock_guard<std::mutex> queue_lock(this->scan_queue_mutex_);
            this->flush_mapping(this->parameters_.loop_wait_on_shutdown);
            this->log_optimization_warning();
            this->save_global_map();
            this->log_diagnostics();
            this->log_processing_times();
        } catch (const std::exception& e) {
            RCLCPP_ERROR(this->get_logger(), "Global mapping shutdown failed: %s", e.what());
        }
    }

private:
    void on_mapping_scan(MappingScanMsg::ConstSharedPtr msg) {
        ++this->log_.received;

        const std::string& frame_id = msg->cloud.header.frame_id;
        if (frame_id != this->parameters_.lidar_frame_id) {
            ++this->log_.dropped_frame_mismatch;
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                                 "Dropping MappingScan: cloud frame '%s' does not match lidar_frame_id '%s'",
                                 frame_id.c_str(), this->parameters_.lidar_frame_id.c_str());
            return;
        }

        if (this->parameters_.require_deskewed && !msg->deskewed) {
            ++this->log_.dropped_deskew;
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                                 "Dropping MappingScan: deskewed=false while require_deskewed is set");
            return;
        }

        if (this->has_last_sequence_ && msg->sequence < this->last_sequence_) {
            // The frontend restarted. Extra scans before this point keep the previous epoch.
            RCLCPP_WARN(this->get_logger(), "MappingScan sequence went backwards (%lu -> %lu). Restarting session.",
                        static_cast<unsigned long>(this->last_sequence_), static_cast<unsigned long>(msg->sequence));
            ++this->scan_epoch_;
            // Drop the previous session baselines so the restarted stream is accepted.
            this->has_last_stamp_ = false;
            this->has_last_sequence_ = false;
        }

        const double scan_stamp = stamp_seconds(msg->lidar_pose.header.stamp);
        if (this->has_last_stamp_ && scan_stamp <= this->last_stamp_) {
            ++this->log_.dropped_stamp;
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                                 "Dropping MappingScan: non-monotonic stamp %.9f (last %.9f)", scan_stamp,
                                 this->last_stamp_);
            return;
        }

        if (this->has_last_sequence_ && msg->sequence > this->last_sequence_ + 1U) {
            this->log_.sequence_gaps += msg->sequence - this->last_sequence_ - 1U;
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000, "MappingScan sequence gap: %lu -> %lu",
                                 static_cast<unsigned long>(this->last_sequence_),
                                 static_cast<unsigned long>(msg->sequence));
        }
        this->last_sequence_ = msg->sequence;
        this->has_last_sequence_ = true;
        this->last_stamp_ = scan_stamp;
        this->has_last_stamp_ = true;

        std::lock_guard<std::mutex> lock(this->scan_queue_mutex_);
        if (this->parameters_.queue_capacity > 0 &&
            this->scan_queue_.size() >= static_cast<size_t>(this->parameters_.queue_capacity)) {
            this->scan_queue_.pop_front();
            ++this->log_.dropped_queue;
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                                 "MappingScan queue is full. Dropping the oldest scan (total dropped: %lu)",
                                 static_cast<unsigned long>(this->log_.dropped_queue));
        }
        this->scan_queue_.push_back({std::move(msg), this->scan_epoch_.load()});
    }

    using Clock = std::chrono::steady_clock;
    using Microseconds = std::chrono::duration<double, std::micro>;
    struct QueuedScan {
        MappingScanMsg::ConstSharedPtr msg;
        uint64_t epoch = 0U;
        Clock::time_point received = Clock::now();
    };

    void process_queue() {
        std::vector<QueuedScan> batch;
        {
            std::lock_guard<std::mutex> lock(this->scan_queue_mutex_);
            const size_t batch_size = this->parameters_.max_scans_per_cycle > 0
                                          ? static_cast<size_t>(this->parameters_.max_scans_per_cycle)
                                          : this->scan_queue_.size();
            batch.reserve(std::min(batch_size, this->scan_queue_.size()));
            while (!this->scan_queue_.empty() && batch.size() < batch_size) {
                batch.push_back(std::move(this->scan_queue_.front()));
                this->scan_queue_.pop_front();
            }
        }

        for (const auto& item : batch) {
            ProcessedScan frame;
            const auto requested = Clock::now();
            {
                std::lock_guard<std::mutex> lock(this->mapping_mutex_);
                const auto acquired = Clock::now();
                if (item.epoch != this->mapping_epoch_) {
                    // Scans queued before the frontend restart must not enter the new session.
                    this->mapping_epoch_ = item.epoch;
                    this->start_new_session();
                }
                frame = this->process_scan(*item.msg);
                if (frame.processed) {
                    time_utils::measure_execution([&]() { this->update_map_to_odom_cache(); }, frame.dt_tf_cache);
                    frame.elapsed_us = Microseconds(Clock::now() - acquired).count();
                    frame.queue_us = Microseconds(requested - item.received).count();
                    frame.lock_us = Microseconds(acquired - requested).count();
                }
                if (&item == &batch.back()) {
                    this->log_storage_issues();
                }
            }
            if (frame.processed) {
                this->record_processing_times(frame);
            }
        }

        if (this->mapping_->has_pending_loop_closures()) {
            std::lock_guard<std::mutex> lock(this->mapping_mutex_);
            const auto applied = this->mapping_->apply_pending_loop_closures(true);
            if (!applied.empty()) {
                const auto& current_times = this->mapping_->get_current_processing_time();
                for (const char* label : {"5b. apply loop closure", "6. optimize graph"}) {
                    const auto it = current_times.find(label);
                    if (it != current_times.end()) {
                        this->add_delta_time(it->first, it->second);
                    }
                }
                this->update_map_to_odom_cache();
                this->log_optimization_warning();
                const auto apply_it = current_times.find("5b. apply loop closure");
                const auto opt_it = current_times.find("6. optimize graph");
                const double apply_ms = apply_it != current_times.end() ? apply_it->second * 1e-3 : 0.0;
                const double opt_ms = opt_it != current_times.end() ? opt_it->second * 1e-3 : 0.0;
                for (const auto& det : applied) {
                    RCLCPP_INFO(this->get_logger(),
                                "Applied loop closure %zu -> %zu (bnb_score=%.3f inlier=%.3f dt=%.2fm dr=%.2fdeg "
                                "graph_rev=%lu bnb=%.1fms gicp=%.1fms apply=%.2fms opt=%.2fms)",
                                det.from, det.to, det.bnb_score_ratio, det.inlier_ratio, det.translation_change,
                                det.rotation_change_deg,
                                static_cast<unsigned long>(this->mapping_->graph_revision()),
                                det.bnb_elapsed_ms, det.gicp_elapsed_ms, apply_ms, opt_ms);
                }
                this->log_graph_status("Graph updated");
            }
        }

        this->log_loop_closure_progress();
        this->publish_pose_graph();
    }

    std::shared_ptr<pipeline::GlobalMapping> current_mapping() const {
        std::lock_guard<std::mutex> lock(this->mapping_ptr_mutex_);
        return this->mapping_;
    }

    void process_loop_closure() {
        if (auto mapping = this->current_mapping()) {
            mapping->process_next_loop_closure();
        }
    }

    void process_submap_write() {
        if (auto mapping = this->current_mapping()) {
            mapping->process_next_submap_write();
        }
    }

    void start_new_session() {
        {
            std::lock_guard<std::mutex> lock(this->tf_cache_mutex_);
            this->cached_map_to_odom_.reset();
        }
        try {
            // Do not wait for queued loop-closure queries here: this runs under mapping_mutex_ in the scan
            // processing path, and blocking would stall scan intake for the new session.
            this->flush_mapping(false);
            this->log_optimization_warning();
        } catch (const std::exception& e) {
            RCLCPP_WARN(this->get_logger(), "Failed to finalize the previous mapping session: %s", e.what());
        }
        this->save_global_map();
        ++this->session_index_;
        ++this->log_.session_resets;

        auto params = this->parameters_.mapping;
        params.output_directory = this->session_output_directory();
        this->parameters_.mapping.output_directory = params.output_directory;
        auto next_mapping = std::make_shared<pipeline::GlobalMapping>(*this->queue_, params, this->loop_queue_);
        {
            std::lock_guard<std::mutex> lock(this->mapping_ptr_mutex_);
            this->mapping_ = std::move(next_mapping);
        }
        this->log_.last_logged_loop_queries = 0U;
        this->log_.last_logged_loop_dropped = 0U;
        RCLCPP_INFO(this->get_logger(), "Started mapping session %zu (output: %s)", this->session_index_,
                    params.output_directory.c_str());
    }

    std::string session_output_directory() const {
        if (this->base_output_directory_.empty()) {
            return std::string();
        }
        std::ostringstream path;
        path << this->base_output_directory_ << "/session_" << std::setw(3) << std::setfill('0')
             << this->session_index_;
        return path.str();
    }

    void save_global_map() {
        if (!this->parameters_.save_global_map || this->parameters_.mapping.output_directory.empty()) {
            return;
        }

        // Persistence is best-effort; a shutdown or session switch must continue on a write failure.
        try {
            const auto voxel_size = static_cast<float>(this->parameters_.output_voxel_size);
            if (!this->mapping_->build_map_cloud(*this->map_cloud_, voxel_size)) {
                return;
            }

            std::error_code ec;
            std::filesystem::create_directories(this->parameters_.mapping.output_directory, ec);
            if (ec) {
                RCLCPP_ERROR(this->get_logger(), "Failed to create the global map output directory: %s",
                             this->parameters_.mapping.output_directory.c_str());
                return;
            }

            const std::string path = this->parameters_.mapping.output_directory + "/global_map.pcd";
            PointCloudWriter::writePCD(path, *this->map_cloud_, true);
            RCLCPP_INFO(this->get_logger(), "Saved global map: %s (%zu points)", path.c_str(),
                        this->map_cloud_->size());
        } catch (const std::exception& e) {
            RCLCPP_ERROR(this->get_logger(), "Failed to save the global map: %s", e.what());
        }
    }

    void log_optimization_warning() const {
        const auto& opt = this->mapping_->last_optimization_result();
        if (!opt.valid()) {
            RCLCPP_WARN(this->get_logger(),
                        "Pose graph optimization finished with invalid status=%s (iterations=%zu, initial_cost=%.3f, "
                        "final_cost=%.3f); keeping previous submap poses",
                        algorithms::graph::PoseGraphSolverResult::status_name(opt.status), opt.iterations,
                        opt.initial_cost, opt.final_cost);
        }
    }

    void log_storage_issues() {
        const auto snapshot = this->mapping_->storage_snapshot();
        if (snapshot.insertion_failures > 0U) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 10000,
                                 "Global mapping dropped %lu voxels (insertion failures) in the current session",
                                 static_cast<unsigned long>(snapshot.insertion_failures));
        }
        if (snapshot.rehash_failures > 0U) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 10000,
                                 "Global mapping aborted %lu rehashes in the current session",
                                 static_cast<unsigned long>(snapshot.rehash_failures));
        }
    }

    struct ProcessedScan {
        bool processed = false;
        double dt_from_ros2_msg = 0.0;
        double dt_tf_cache = 0.0;
        double elapsed_us = 0.0;
        double queue_us = 0.0;
        double lock_us = 0.0;
        std::map<std::string, double> pipeline_processing_times;
        double processing_subtotal = 0.0;
    };

    ProcessedScan process_scan(const MappingScanMsg& msg) {
        ProcessedScan frame;
        try {
            const bool converted = time_utils::measure_execution(
                [&]() {
                    return fromROS2msg(*this->queue_, msg.cloud, this->scan_cloud_, this->msg_buffer_, true, true, true,
                                       false);
                },
                frame.dt_from_ros2_msg);
            if (!converted || !this->scan_cloud_ || this->scan_cloud_->size() == 0U) {
                ++this->log_.dropped_empty_cloud;
                RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                                     "Dropping MappingScan: point cloud conversion returned no points");
                return frame;
            }
            const Eigen::Isometry3f T_odom_lidar = pose_from_msg(msg.lidar_pose.pose);
            const double scan_stamp = stamp_seconds(msg.lidar_pose.header.stamp);
            std::optional<pipeline::GravityObservation> gravity_obs;
            if (msg.has_gravity) {
                const Eigen::Vector3f u(static_cast<float>(msg.gravity_up.x), static_cast<float>(msg.gravity_up.y),
                                        static_cast<float>(msg.gravity_up.z));
                const float sigma = msg.gravity_sigma_rad;
                if (u.allFinite() && u.norm() > 1e-6f && std::isfinite(sigma) && sigma > 0.0f) {
                    gravity_obs = pipeline::GravityObservation{u.normalized(), sigma};
                } else {
                    RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                                         "Ignoring invalid gravity observation in MappingScan");
                }
            }
            const size_t finalized_before = this->mapping_->finalized_submap_count();
            const size_t edges_before = this->mapping_->edges().size();
            this->mapping_->add_scan_in_place(*this->scan_cloud_, T_odom_lidar, msg.sequence, scan_stamp, gravity_obs);
            ++this->log_.processed;
            if (this->mapping_->finalized_submap_count() > finalized_before) {
                const auto& submaps = this->mapping_->submaps();
                for (size_t i = finalized_before; i < submaps.size(); ++i) {
                    if (submaps[i].finalized) {
                        const auto& s = submaps[i];
                        RCLCPP_INFO(this->get_logger(),
                                    "Submap %zu finalized: reason=%s dist=%.2fm (thr=%.2fm) rot=%.1fdeg "
                                    "range=%.2fm pts=%zu",
                                    s.id, pipeline::to_string(s.restart_reason), s.travel_distance,
                                    s.restart_distance_threshold, s.rotation_deg, s.scene_range, s.num_points);
                    }
                }
                this->log_graph_status("Submap finalized");
            }
            if (this->mapping_->edges().size() > edges_before) {
                const auto& edges = this->mapping_->edges();
                for (size_t i = edges_before; i < edges.size(); ++i) {
                    if (edges[i].is_loop()) {
                        this->log_optimization_warning();
                        RCLCPP_INFO(this->get_logger(),
                                    "Applied loop closure %zu -> %zu (inlier=%.3f dt=%.2fm dr=%.2fdeg graph_rev=%lu)",
                                    edges[i].from, edges[i].to, edges[i].inlier_ratio, edges[i].translation_change,
                                    edges[i].rotation_change_deg,
                                    static_cast<unsigned long>(this->mapping_->graph_revision()));
                    }
                }
            }

            frame.processed = true;
            frame.pipeline_processing_times = this->mapping_->get_current_processing_time();
            frame.processing_subtotal = frame.dt_from_ros2_msg;
            for (const auto& [process_name, time] : frame.pipeline_processing_times) {
                frame.processing_subtotal += time;
            }
        } catch (const std::exception& e) {
            ++this->log_.dropped_invalid_pose;
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000, "Dropping MappingScan: %s", e.what());
        }
        return frame;
    }

    bool has_map_subscribers() const {
        return this->map_pub_ && (this->map_pub_->get_subscription_count() > 0U ||
                                  this->map_pub_->get_intra_process_subscription_count() > 0U);
    }

    void publish_map() {
        if (!this->parameters_.publish_map || !this->has_map_subscribers()) {
            return;
        }

        size_t session_index = 0U;
        size_t finalized_submaps = 0U;
        uint64_t graph_revision = 0U;
        sensor_msgs::msg::PointCloud2::SharedPtr msg;
        struct SubmapAddition {
            PointContainerCPU points;
            Eigen::Isometry3f pose = Eigen::Isometry3f::Identity();
        };
        std::vector<SubmapAddition> additions;
        {
            std::unique_lock<std::mutex> mapping_lock(this->mapping_mutex_);
            session_index = this->session_index_;
            finalized_submaps = this->mapping_->finalized_submap_count();
            graph_revision = this->mapping_->graph_revision();

            // Rebuild the assembled cloud when a new session/submap is finalized or the pose graph updates.
            const bool up_to_date = this->map_published_ && session_index == this->last_published_session_index_ &&
                                    finalized_submaps == this->last_published_submap_count_ &&
                                    graph_revision == this->last_published_graph_revision_;
            if (up_to_date || finalized_submaps == 0U) {
                return;
            }

            const bool reset = session_index != this->display_session_ || graph_revision != this->display_revision_;
            const size_t first = reset ? 0 : this->display_submaps_;
            const auto& records = this->mapping_->submaps();
            if (finalized_submaps > first) {
                additions.reserve(finalized_submaps - first);
            }
            for (size_t i = first; i < finalized_submaps; ++i) {
                const auto& record = records[i];
                if (record.has_T_map && record.cloud && record.cloud->size() > 0U) {
                    const size_t n = record.cloud->size();
                    SubmapAddition addition;
                    addition.pose = record.T_map_S;
                    this->queue_->set_accessed_by_host(record.cloud->points_ptr(), n);
                    addition.points.assign(record.cloud->points->begin(), record.cloud->points->end());
                    this->queue_->clear_accessed_by_host(record.cloud->points_ptr(), n);
                    additions.push_back(std::move(addition));
                }
            }
            mapping_lock.unlock();
            if (reset) {
                this->display_sums_.clear();
                this->display_cloud_.points->clear();
            }
            const float voxel = this->parameters_.output_voxel_size;
            const float inverse_voxel = voxel > 0 ? 1.0f / voxel : 0.0f;
            for (const auto& addition : additions) {
                for (const auto& point : addition.points) {
                    PointType transformed;
                    transformed.head<3>() = addition.pose * point.head<3>();
                    transformed.w() = point.w();
                    if (voxel <= 0) {
                        this->display_cloud_.points->push_back(transformed);
                        continue;
                    }
                    const auto key = algorithms::filter::kernel::compute_voxel_bit(transformed, inverse_voxel);
                    if (key != algorithms::VoxelConstants::invalid_coord) {
                        this->display_sums_.try_emplace(key, PointType::Zero()).first->second += transformed;
                    }
                }
            }
            if (voxel > 0) {
                this->display_cloud_.points->clear();
                this->display_cloud_.points->reserve(this->display_sums_.size());
                for (const auto& [key, sum] : this->display_sums_) {
                    if (sum.w() >= 1.0f) {
                        this->display_cloud_.points->push_back(sum / sum.w());
                    }
                }
            }
            this->display_session_ = session_index;
            this->display_revision_ = graph_revision;
            this->display_submaps_ = finalized_submaps;
            if (!this->has_map_subscribers()) {
                return;
            }

            std_msgs::msg::Header header;
            header.frame_id = this->parameters_.map_frame_id;
            msg = toROS2msg(this->display_cloud_, header);
        }

        // Keep the session check and publishing atomic with respect to a session change.
        std::lock_guard<std::mutex> lock(this->mapping_mutex_);
        if (session_index != this->session_index_ || !this->has_map_subscribers()) {
            return;
        }
        msg->header.stamp = this->now();
        this->map_pub_->publish(*msg);

        this->map_published_ = true;
        this->last_published_session_index_ = session_index;
        this->last_published_submap_count_ = finalized_submaps;
        this->last_published_graph_revision_ = graph_revision;
    }

    void publish_pose_graph() {
        if (!this->graph_marker_publisher_) {
            return;
        }

        std::vector<PoseGraphNodeSnapshot> nodes;
        std::vector<PoseGraphEdgeSnapshot> edges;
        {
            std::lock_guard<std::mutex> lock(this->mapping_mutex_);
            const size_t session = this->session_index_;
            const auto& submaps = this->mapping_->submaps();
            const size_t finalized = this->mapping_->finalized_submap_count();
            const auto& map_edges = this->mapping_->edges();
            const uint64_t rev = this->mapping_->graph_revision();

            const bool up_to_date = this->graph_published_ && session == this->last_graph_session_index_ &&
                                    submaps.size() == this->last_graph_submap_count_ &&
                                    finalized == this->last_graph_finalized_count_ &&
                                    map_edges.size() == this->last_graph_edge_count_ &&
                                    rev == this->last_graph_revision_;
            if (up_to_date) {
                return;
            }

            nodes.reserve(submaps.size());
            for (const auto& s : submaps) {
                nodes.push_back({s.T_map_S.translation(), s.has_T_map, s.finalized});
            }
            edges.reserve(map_edges.size());
            for (const auto& e : map_edges) {
                edges.push_back({e.from, e.to, e.kind});
            }

            this->graph_published_ = true;
            this->last_graph_session_index_ = session;
            this->last_graph_submap_count_ = submaps.size();
            this->last_graph_finalized_count_ = finalized;
            this->last_graph_edge_count_ = map_edges.size();
            this->last_graph_revision_ = rev;
        }

        std_msgs::msg::Header header;
        header.stamp = this->now();
        header.frame_id = this->parameters_.map_frame_id;
        this->graph_marker_publisher_->publish(header, nodes, edges);
    }

    void update_map_to_odom_cache() {
        const auto T_map_odom = this->mapping_->map_to_odom();
        std::lock_guard<std::mutex> lock(this->tf_cache_mutex_);
        this->cached_map_to_odom_ = T_map_odom;
    }

    void publish_map_to_odom() {
        std::optional<Eigen::Isometry3f> T_map_odom;
        {
            std::lock_guard<std::mutex> lock(this->tf_cache_mutex_);
            T_map_odom = this->cached_map_to_odom_;
        }
        if (!T_map_odom) {
            return;
        }
        const Eigen::Vector3f translation = T_map_odom->translation();
        const Eigen::Quaternionf rotation = Eigen::Quaternionf(T_map_odom->linear()).normalized();
        geometry_msgs::msg::TransformStamped transform;
        transform.header.stamp = this->now();
        transform.header.frame_id = this->parameters_.map_frame_id;
        transform.child_frame_id = this->parameters_.odom_frame_id;
        transform.transform.translation.x = translation.x();
        transform.transform.translation.y = translation.y();
        transform.transform.translation.z = translation.z();
        transform.transform.rotation.x = rotation.x();
        transform.transform.rotation.y = rotation.y();
        transform.transform.rotation.z = rotation.z();
        transform.transform.rotation.w = rotation.w();
        this->tf_broadcaster_->sendTransform(transform);
    }

    void log_loop_closure_progress() {
        if (!this->parameters_.mapping.loop_closure.enable) {
            return;
        }
        if (this->mapping_->has_pending_loop_attempts()) {
            const auto attempts = this->mapping_->drain_loop_attempts();
            for (const auto& attempt : attempts) {
                if (attempt.gicp_ran) {
                    RCLCPP_INFO(this->get_logger(),
                                "Loop candidate %zu -> %zu [%s] dist=%.1fm bnb(score=%.3f inlier=%u timeout=%d %.1fms) "
                                "gicp(conv=%d inlier=%.3f dt=%.2fm dr=%.2fdeg %.1fms)",
                                attempt.from, attempt.to, pipeline::to_string(attempt.status),
                                attempt.candidate_distance, attempt.bnb_score_ratio, attempt.bnb_inlier,
                                static_cast<int>(attempt.bnb_timed_out), attempt.bnb_elapsed_ms,
                                static_cast<int>(attempt.gicp_converged), attempt.gicp_inlier_ratio,
                                attempt.gicp_translation_change, attempt.gicp_rotation_change_deg,
                                attempt.gicp_elapsed_ms);
                } else if (attempt.bnb_deepest_level >= 0) {
                    RCLCPP_INFO(this->get_logger(),
                                "Loop candidate %zu -> %zu [%s] dist=%.1fm bnb(score=%.3f inlier=%u max_l%d=%.3f/%u "
                                "thr=%.3f timeout=%d %.1fms)",
                                attempt.from, attempt.to, pipeline::to_string(attempt.status),
                                attempt.candidate_distance, attempt.bnb_score_ratio, attempt.bnb_inlier,
                                attempt.bnb_deepest_level, attempt.bnb_max_observed_score_ratio,
                                attempt.bnb_max_observed_inlier, attempt.bnb_score_threshold_ratio,
                                static_cast<int>(attempt.bnb_timed_out), attempt.bnb_elapsed_ms);
                } else {
                    RCLCPP_INFO(this->get_logger(),
                                "Loop candidate %zu -> %zu [%s] dist=%.1fm bnb(score=%.3f inlier=%u max=none "
                                "thr=%.3f timeout=%d %.1fms)",
                                attempt.from, attempt.to, pipeline::to_string(attempt.status),
                                attempt.candidate_distance, attempt.bnb_score_ratio, attempt.bnb_inlier,
                                attempt.bnb_score_threshold_ratio, static_cast<int>(attempt.bnb_timed_out),
                                attempt.bnb_elapsed_ms);
                }
            }
        }
        const auto loop_stats = this->mapping_->loop_closure_stats();
        if (loop_stats.queries_processed == this->log_.last_logged_loop_queries &&
            loop_stats.queries_dropped == this->log_.last_logged_loop_dropped) {
            return;
        }
        this->log_.last_logged_loop_queries = loop_stats.queries_processed;
        this->log_.last_logged_loop_dropped = loop_stats.queries_dropped;
        RCLCPP_INFO(
            this->get_logger(),
            "Loop closure progress: enqueued=%lu queries=%lu candidates=%lu bnb=%lu timeout=%lu gicp=%lu "
            "applied=%lu dropped=%lu last=%.1fms max=%.1fms",
            static_cast<unsigned long>(loop_stats.submaps_enqueued),
            static_cast<unsigned long>(loop_stats.queries_processed),
            static_cast<unsigned long>(loop_stats.candidates_tested),
            static_cast<unsigned long>(loop_stats.bnb_accepted),
            static_cast<unsigned long>(loop_stats.bnb_timed_out),
            static_cast<unsigned long>(loop_stats.gicp_verified),
            static_cast<unsigned long>(loop_stats.loops_applied),
            static_cast<unsigned long>(loop_stats.queries_dropped),
            loop_stats.last_query_ms,
            loop_stats.max_query_ms);
    }

    struct EdgeCounts {
        size_t total = 0U;
        size_t gicp_1hop = 0U;
        size_t gicp_khop = 0U;
        size_t fallback = 0U;
        size_t loop = 0U;
    };

    EdgeCounts count_edges() const {
        EdgeCounts counts;
        const auto& edges = this->mapping_->edges();
        counts.total = edges.size();
        for (const auto& edge : edges) {
            switch (edge.kind) {
                case pipeline::MappingEdge::Kind::LoopGICP:
                    ++counts.loop;
                    break;
                case pipeline::MappingEdge::Kind::OdomFallback:
                    ++counts.fallback;
                    break;
                case pipeline::MappingEdge::Kind::GICP: {
                    const size_t gap = edge.to >= edge.from ? (edge.to - edge.from) : (edge.from - edge.to);
                    if (gap <= 1U) {
                        ++counts.gicp_1hop;
                    } else {
                        ++counts.gicp_khop;
                    }
                    break;
                }
            }
        }
        return counts;
    }

    void log_graph_status(const char* event) const {
        const auto counts = this->count_edges();
        RCLCPP_INFO(this->get_logger(),
                    "%s: submaps=%zu (finalized=%zu) edges=%zu (1hop=%zu khop=%zu fallback=%zu loop=%zu) graph_rev=%lu",
                    event, this->mapping_->submaps().size(), this->mapping_->finalized_submap_count(), counts.total,
                    counts.gicp_1hop, counts.gicp_khop, counts.fallback, counts.loop,
                    static_cast<unsigned long>(this->mapping_->graph_revision()));
    }

    void log_diagnostics() const {
        const auto& stats = this->mapping_->submaps();
        const auto edge_counts = this->count_edges();
        const auto storage = this->mapping_->storage_snapshot();
        const auto loop_stats = this->mapping_->loop_closure_stats();
        const double mean_loop_ms =
            loop_stats.queries_processed > 0U
                ? loop_stats.total_query_ms / static_cast<double>(loop_stats.queries_processed)
                : 0.0;
        RCLCPP_INFO(
            this->get_logger(),
            "Global mapping stopped: received=%lu processed=%lu submaps=%zu "
            "edges=%zu[1hop=%zu khop=%zu fallback=%zu loop=%zu] graph_revision=%lu "
            "gaps=%lu dropped[queue=%lu frame=%lu stamp=%lu deskew=%lu pose=%lu empty=%lu] resets=%lu "
            "storage[active=%zu/%zu old=%zu/%zu rehash_failures=%lu insertion_failures=%lu] "
            "loop[applied=%lu queries=%lu candidates=%lu bnb=%lu timeout=%lu gicp=%lu dropped=%lu mean=%.1fms max=%.1fms]",
            static_cast<unsigned long>(this->log_.received), static_cast<unsigned long>(this->log_.processed),
            stats.size(), edge_counts.total, edge_counts.gicp_1hop, edge_counts.gicp_khop, edge_counts.fallback,
            edge_counts.loop, static_cast<unsigned long>(this->mapping_->graph_revision()),
            static_cast<unsigned long>(this->log_.sequence_gaps),
            static_cast<unsigned long>(this->log_.dropped_queue),
            static_cast<unsigned long>(this->log_.dropped_frame_mismatch),
            static_cast<unsigned long>(this->log_.dropped_stamp),
            static_cast<unsigned long>(this->log_.dropped_deskew),
            static_cast<unsigned long>(this->log_.dropped_invalid_pose),
            static_cast<unsigned long>(this->log_.dropped_empty_cloud),
            static_cast<unsigned long>(this->log_.session_resets),
            storage.active_voxels, storage.active_capacity, storage.old_voxels, storage.old_capacity,
            static_cast<unsigned long>(storage.rehash_failures),
            static_cast<unsigned long>(storage.insertion_failures), static_cast<unsigned long>(loop_stats.loops_applied),
            static_cast<unsigned long>(loop_stats.queries_processed),
            static_cast<unsigned long>(loop_stats.candidates_tested),
            static_cast<unsigned long>(loop_stats.bnb_accepted),
            static_cast<unsigned long>(loop_stats.bnb_timed_out),
            static_cast<unsigned long>(loop_stats.gicp_verified),
            static_cast<unsigned long>(loop_stats.queries_dropped),
            mean_loop_ms,
            loop_stats.max_query_ms);
    }

    void record_processing_times(const ProcessedScan& frame) {
        const double total_time = frame.processing_subtotal + frame.dt_tf_cache;

        this->add_delta_time("0. from ROS 2 msg", frame.dt_from_ros2_msg);
        for (const auto& [process_name, time] : frame.pipeline_processing_times) {
            this->add_delta_time(process_name, time);
        }
        this->add_delta_time("7. update TF cache", frame.dt_tf_cache);
        this->add_delta_time("8. total", total_time);

        this->add_delta_time("9. processing elapsed", frame.elapsed_us);
        this->add_delta_time("10. queue wait", frame.queue_us);
        this->add_delta_time("11. mapping lock wait", frame.lock_us);
        this->add_delta_time("12. queue to completion", frame.queue_us + frame.lock_us + frame.elapsed_us);
        if (this->parameters_.log_each_scan) {
            this->print_processing_times("0. from ROS 2 msg", frame.dt_from_ros2_msg);
            for (const auto& [process_name, time] : frame.pipeline_processing_times) {
                this->print_processing_times(process_name, time);
            }
            this->print_processing_times("7. update TF cache", frame.dt_tf_cache);
            this->print_processing_times("8. total", total_time);
            RCLCPP_INFO(this->get_logger(), "");
        }
    }

    void add_delta_time(const std::string& name, const double dt) {
        auto& stat = this->log_.processing_times[name];
        stat.peak = std::max(stat.peak, dt);
        stat.sum += dt;
        ++stat.count;
        if (this->parameters_.log_each_scan || stat.sample.size() < 4096) {
            stat.sample.push_back(dt);
        } else {
            const size_t index = std::uniform_int_distribution<size_t>(0, stat.count - 1)(this->log_.sample_rng);
            if (index < stat.sample.size()) {
                stat.sample[index] = dt;
            }
        }
    }

    void flush_mapping(const bool wait_for_loop_closure) {
        this->mapping_->flush(wait_for_loop_closure);
        for (const auto& [name, dt] : this->mapping_->get_current_processing_time()) {
            this->add_delta_time(name, dt);
        }
    }

    void print_processing_times(const std::string& name, const double dt) {
        RCLCPP_INFO(this->get_logger(), "%s: %9.2f us", name.c_str(), dt);
    }

    void log_processing_times() {
        if (this->log_.processing_times.empty()) {
            return;
        }

        RCLCPP_INFO(this->get_logger(), "");
        RCLCPP_INFO(this->get_logger(), "MAX processing time");
        for (auto& item : this->log_.processing_times) {
            this->print_processing_times(item.first, item.second.peak);
        }

        RCLCPP_INFO(this->get_logger(), "");
        RCLCPP_INFO(this->get_logger(), "MEAN processing time");
        for (auto& item : this->log_.processing_times) {
            this->print_processing_times(item.first, item.second.sum / item.second.count);
        }

        RCLCPP_INFO(this->get_logger(), "");
        RCLCPP_INFO(this->get_logger(), "MEDIAN processing time (%s)",
                    this->parameters_.log_each_scan ? "all scans" : "sample of up to 4096 per stage");
        for (auto& item : this->log_.processing_times) {
            auto& sample = item.second.sample;
            const auto middle = sample.begin() + sample.size() / 2;
            std::nth_element(sample.begin(), middle, sample.end());
            this->print_processing_times(item.first, *middle);
        }
        RCLCPP_INFO(this->get_logger(), "");
    }

    Parameters parameters_;
    std::string base_output_directory_;
    size_t session_index_ = 0U;
    std::unique_ptr<sycl_utils::DeviceQueue> queue_;
    std::optional<sycl_utils::DeviceQueue> loop_queue_;
    std::shared_ptr<shared_vector<uint8_t>> msg_buffer_;
    PointCloudShared::Ptr scan_cloud_;
    std::unique_ptr<PointCloudShared> map_cloud_;
    PointCloudCPU display_cloud_;
    std::map<uint64_t, PointType> display_sums_;
    size_t display_session_ = 0;
    uint64_t display_revision_ = 0;
    size_t display_submaps_ = 0;
    mutable std::mutex mapping_ptr_mutex_;
    std::shared_ptr<pipeline::GlobalMapping> mapping_;

    rclcpp::Subscription<MappingScanMsg>::SharedPtr subscription_;
    rclcpp::Publisher<CloudMsg>::SharedPtr map_pub_;
    std::unique_ptr<PoseGraphMarkerPublisher> graph_marker_publisher_;
    std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
    rclcpp::CallbackGroup::SharedPtr subscription_group_;
    rclcpp::CallbackGroup::SharedPtr processing_group_;
    rclcpp::CallbackGroup::SharedPtr loop_closure_group_;
    rclcpp::CallbackGroup::SharedPtr submap_write_group_;
    rclcpp::CallbackGroup::SharedPtr tf_publish_group_;
    rclcpp::CallbackGroup::SharedPtr map_publish_group_;
    rclcpp::TimerBase::SharedPtr processing_timer_;
    rclcpp::TimerBase::SharedPtr loop_closure_timer_;
    rclcpp::TimerBase::SharedPtr submap_write_timer_;
    rclcpp::TimerBase::SharedPtr tf_publish_timer_;
    rclcpp::TimerBase::SharedPtr map_publish_timer_;

    std::mutex tf_cache_mutex_;
    std::optional<Eigen::Isometry3f> cached_map_to_odom_;
    std::mutex scan_queue_mutex_;
    std::mutex mapping_mutex_;
    std::deque<QueuedScan> scan_queue_;

    struct LogState {
        struct StageStatistics {
            size_t count = 0;
            double peak = 0;
            double sum = 0;
            std::vector<double> sample;
        };

        std::minstd_rand sample_rng{42};
        std::map<std::string, StageStatistics> processing_times;

        uint64_t received = 0U;
        uint64_t processed = 0U;
        uint64_t dropped_queue = 0U;
        uint64_t dropped_frame_mismatch = 0U;
        uint64_t dropped_stamp = 0U;
        uint64_t dropped_deskew = 0U;
        uint64_t dropped_invalid_pose = 0U;
        uint64_t dropped_empty_cloud = 0U;
        uint64_t sequence_gaps = 0U;
        uint64_t session_resets = 0U;
        uint64_t last_logged_loop_queries = 0U;
        uint64_t last_logged_loop_dropped = 0U;
    };
    LogState log_;

    std::atomic<uint64_t> scan_epoch_{0U};
    uint64_t mapping_epoch_ = 0U;

    uint64_t last_sequence_ = 0U;
    bool has_last_sequence_ = false;
    double last_stamp_ = 0.0;
    bool has_last_stamp_ = false;
    bool map_published_ = false;
    size_t last_published_session_index_ = 0U;
    size_t last_published_submap_count_ = 0U;
    uint64_t last_published_graph_revision_ = 0U;
    bool graph_published_ = false;
    size_t last_graph_session_index_ = 0U;
    size_t last_graph_submap_count_ = 0U;
    size_t last_graph_finalized_count_ = 0U;
    size_t last_graph_edge_count_ = 0U;
    uint64_t last_graph_revision_ = 0U;
};

}  // namespace sycl_points::ros2

RCLCPP_COMPONENTS_REGISTER_NODE(sycl_points::ros2::GlobalMappingNode)
