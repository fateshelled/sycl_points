#include "sycl_points_ros2/lidar_inertial_odometry_base_node.hpp"

#include <memory>
#include <sycl_points/ros2/convert.hpp>
#include <sycl_points/utils/time_utils.hpp>

#include "sycl_points_ros2/declare_lidar_inertial_odometry_params.hpp"

namespace sycl_points {
namespace ros2 {

LidarInertialOdometryBaseNode::LidarInertialOdometryBaseNode(const std::string& node_name,
                                                             const rclcpp::NodeOptions& options)
    : rclcpp::Node(node_name, options) {}

LidarInertialOdometryBaseNode::~LidarInertialOdometryBaseNode() {
    if (!this->processing_initialized_) {
        return;
    }
    if (this->pipeline_ != nullptr) {
        this->submap_export_.save(*this, *this->pipeline_, this->odom_frame_id_);
    }
    this->log_processing_times();
}

void LidarInertialOdometryBaseNode::initialize_processing() {
    this->params_ = ros2::declare_lidar_inertial_odometry_parameters(this);
    this->submap_export_.declare_parameters(*this);

    this->points_topic_ = this->declare_parameter<std::string>("points_topic", this->points_topic_);
    this->imu_topic_ = this->declare_parameter<std::string>("imu_topic", this->imu_topic_);
    this->input_convert_rgb_ = this->declare_parameter<bool>("input/convert_rgb", true);
    this->input_convert_intensity_ = this->declare_parameter<bool>("input/convert_intensity", true);
    this->input_use_reflectivity_as_intensity =
        this->declare_parameter<bool>("input/use_reflectivity_as_intensity", true);

    // QoS settings
    this->points_qos_params_.history =
        this->declare_parameter<std::string>("points_qos/history", this->points_qos_params_.history);
    this->points_qos_params_.depth =
        this->declare_parameter<int64_t>("points_qos/depth", this->points_qos_params_.depth);
    this->points_qos_params_.reliability =
        this->declare_parameter<std::string>("points_qos/reliability", this->points_qos_params_.reliability);
    this->imu_qos_params_.history =
        this->declare_parameter<std::string>("imu_qos/history", this->imu_qos_params_.history);
    this->imu_qos_params_.depth = this->declare_parameter<int64_t>("imu_qos/depth", this->imu_qos_params_.depth);
    this->imu_qos_params_.reliability =
        this->declare_parameter<std::string>("imu_qos/reliability", this->imu_qos_params_.reliability);

    this->odom_frame_id_ = this->declare_parameter<std::string>("odom_frame_id", this->odom_frame_id_);
    this->base_link_id_ = this->declare_parameter<std::string>("base_link_id", this->base_link_id_);
    {
        const auto x = this->declare_parameter<double>("T_base_link_to_lidar/x", 0.0);
        const auto y = this->declare_parameter<double>("T_base_link_to_lidar/y", 0.0);
        const auto z = this->declare_parameter<double>("T_base_link_to_lidar/z", 0.0);
        const auto qx = this->declare_parameter<double>("T_base_link_to_lidar/qx", 0.0);
        const auto qy = this->declare_parameter<double>("T_base_link_to_lidar/qy", 0.0);
        const auto qz = this->declare_parameter<double>("T_base_link_to_lidar/qz", 0.0);
        const auto qw = this->declare_parameter<double>("T_base_link_to_lidar/qw", 1.0);
        this->T_base_link_to_lidar_.setIdentity();
        this->T_base_link_to_lidar_.translation() << static_cast<float>(x), static_cast<float>(y),
            static_cast<float>(z);
        const Eigen::Quaternionf q(static_cast<float>(qw), static_cast<float>(qx), static_cast<float>(qy),
                                   static_cast<float>(qz));
        this->T_base_link_to_lidar_.matrix().block<3, 3>(0, 0) = q.normalized().matrix();
        this->T_lidar_to_base_link_ = this->T_base_link_to_lidar_.inverse();
    }
    {
        const auto x = this->declare_parameter<double>("initial_base_link_pose/x", 0.0);
        const auto y = this->declare_parameter<double>("initial_base_link_pose/y", 0.0);
        const auto z = this->declare_parameter<double>("initial_base_link_pose/z", 0.0);
        const auto qx = this->declare_parameter<double>("initial_base_link_pose/qx", 0.0);
        const auto qy = this->declare_parameter<double>("initial_base_link_pose/qy", 0.0);
        const auto qz = this->declare_parameter<double>("initial_base_link_pose/qz", 0.0);
        const auto qw = this->declare_parameter<double>("initial_base_link_pose/qw", 1.0);
        Eigen::Isometry3f init = Eigen::Isometry3f::Identity();
        init.translation() << static_cast<float>(x), static_cast<float>(y), static_cast<float>(z);
        const Eigen::Quaternionf q(static_cast<float>(qw), static_cast<float>(qx), static_cast<float>(qy),
                                   static_cast<float>(qz));
        init.matrix().block<3, 3>(0, 0) = q.normalized().matrix();
        this->params_.pose.initial = init * this->T_base_link_to_lidar_;
    }

    this->pipeline_ = std::make_unique<pipeline::lidar_inertial_odometry::LidarInertialOdometryPipeline>(this->params_);
    this->pipeline_->get_device_queue()->print_device_info();

    this->msg_data_buffer_ = std::make_shared<shared_vector<uint8_t>>(*this->pipeline_->get_device_queue()->ptr);
    this->scan_pc_ = std::make_shared<PointCloudShared>(*this->pipeline_->get_device_queue());
    this->enhanced_reflectivity_corrector_.set_ema_alpha(this->params_.scan.enhanced_reflectivity.ring_mean_ema_alpha);

    if (this->params_.scan.enhanced_reflectivity.enable && this->input_convert_intensity_ &&
        this->input_use_reflectivity_as_intensity) {
        // Reflectivity is already range-compensated by the Ouster driver; multiplying by range^2
        // again in EnhancedReflectivityCorrector yields a double compensation.
        RCLCPP_WARN(this->get_logger(),
                    "scan/enhanced_reflectivity.enable and input/use_reflectivity_as_intensity are both true. "
                    "Enhanced reflectivity expects raw intensity, so this causes double range compensation. "
                    "Set input/use_reflectivity_as_intensity to false when enabling enhanced_reflectivity.");
    }

    this->processing_initialized_ = true;

    RCLCPP_INFO(this->get_logger(), "Input conversion - RGB: %s, intensity: %s",
                this->input_convert_rgb_ ? "enabled" : "disabled",
                this->input_convert_intensity_ ? "enabled" : "disabled");
    if (this->input_convert_intensity_) {
        RCLCPP_INFO(this->get_logger(), "  use reflectivity as intensity: %s",
                    this->input_use_reflectivity_as_intensity ? "enabled" : "disabled");
    }
}

void LidarInertialOdometryBaseNode::initialize_publishers(const PublishOptions& options) {
    this->publish_options_ = options;
    this->mapping_scan_publisher_.initialize(*this, "sycl_lio/mapping_scan");

    if (options.publish_debug_clouds) {
        this->pub_preprocessed_ =
            this->create_publisher<sensor_msgs::msg::PointCloud2>("sycl_lio/preprocessed", rclcpp::QoS(5));
        this->pub_submap_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("sycl_lio/submap", rclcpp::QoS(5));
    }

    if (options.publish_odom) {
        this->pub_odom_ = this->create_publisher<nav_msgs::msg::Odometry>("sycl_lio/odom", rclcpp::QoS(5));
        this->pub_pose_ = this->create_publisher<geometry_msgs::msg::PoseStamped>("sycl_lio/pose", rclcpp::QoS(5));
        this->pub_keyframe_pose_ =
            this->create_publisher<nav_msgs::msg::Odometry>("sycl_lio/keyframe/pose", rclcpp::QoS(5));
    }

    if (options.publish_tf) {
        this->tf_broadcaster_ =
            std::make_unique<tf2_ros::TransformBroadcaster>(*this, tf2_ros::DynamicBroadcasterQoS(1000));
    }

    if (this->pub_preprocessed_ != nullptr) {
        RCLCPP_INFO(this->get_logger(), "Publish Preprocessed PointCloud: %s",
                    this->pub_preprocessed_->get_topic_name());
    }
    if (this->pub_submap_ != nullptr) {
        RCLCPP_INFO(this->get_logger(), "Publish Submap PointCloud: %s", this->pub_submap_->get_topic_name());
    }
    if (this->pub_odom_ != nullptr) {
        RCLCPP_INFO(this->get_logger(), "Publish Odometry: %s", this->pub_odom_->get_topic_name());
    }
    if (this->pub_pose_ != nullptr) {
        RCLCPP_INFO(this->get_logger(), "Publish Pose: %s", this->pub_pose_->get_topic_name());
    }
    if (this->pub_keyframe_pose_ != nullptr) {
        RCLCPP_INFO(this->get_logger(), "Publish Keyframe Pose: %s", this->pub_keyframe_pose_->get_topic_name());
    }
}

bool LidarInertialOdometryBaseNode::prepare_point_cloud_message(const sensor_msgs::msg::PointCloud2& msg,
                                                                ProcessedFrame& frame) {
    bool converted = false;

    double dt_from_ros2_msg = 0.0;
    time_utils::measure_execution(
        [&]() {
            converted = fromROS2msg(*this->pipeline_->get_device_queue(), msg, this->scan_pc_, this->msg_data_buffer_,
                                    this->input_convert_rgb_, this->input_convert_intensity_,
                                    this->input_use_reflectivity_as_intensity);
        },
        dt_from_ros2_msg);

    if (!converted || this->scan_pc_ == nullptr) {
        RCLCPP_WARN(this->get_logger(), "failed to convert input point cloud");
        frame.result = ResultType::error;
        return false;
    }

    if (this->scan_pc_->size() == 0) {
        RCLCPP_WARN(this->get_logger(), "input point cloud is empty");
        frame.result = ResultType::error;
        return false;
    }

    if (this->params_.scan.enhanced_reflectivity.enable && this->scan_pc_->has_intensity()) {
        const bool applied = this->enhanced_reflectivity_corrector_.apply(
            *this->scan_pc_, msg, this->params_.scan.enhanced_reflectivity.clip_max);
        if (!applied) {
            RCLCPP_WARN_ONCE(this->get_logger(),
                             "scan/enhanced_reflectivity is enabled but input message lacks ambient (UINT16) or "
                             "ring (UINT8/UINT16) fields. Skipping enhanced reflectivity. "
                             "Note: pipeline intensity_correction is also auto-skipped — no intensity correction "
                             "will be applied.");
        }
    }

    frame.dt_from_ros2_msg = dt_from_ros2_msg;
    return true;
}

void LidarInertialOdometryBaseNode::process_prepared_point_cloud_message(double timestamp, ProcessedFrame& frame) {
    frame.result = this->pipeline_->process(this->scan_pc_, timestamp);
    if (frame.result >= ResultType::error) {
        RCLCPP_WARN(this->get_logger(), "LIO failed: %s", this->pipeline_->get_error_message().c_str());
        return;
    }
    if (frame.result == ResultType::waiting_initial_alignment) {
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000, "%s",
                             this->pipeline_->get_error_message().c_str());
        return;
    }

    frame.odom = this->pipeline_->get_odom();
    frame.keyframe_pose = this->pipeline_->get_last_keyframe_pose();
    frame.gravity.reset();
    if (frame.result == ResultType::success) {
        const auto& meas = this->pipeline_->get_last_gravity_measurement();
        const auto& gp = this->params_.lio.registration.gravity_prior;
        if (meas.valid && meas.gravity_up_imu.allFinite() && meas.gravity_world.allFinite() &&
            meas.R_lidar_imu.allFinite()) {
            const float gravity_norm = meas.gravity_world.norm();
            const float accel_norm = meas.gravity_up_imu.norm();
            if (gravity_norm > 1e-3f && accel_norm > 1e-3f) {
                const float accel_norm_error = std::abs(accel_norm - gravity_norm);
                const bool within_gate =
                    !(gp.max_accel_norm_error > 0.0f) || accel_norm_error <= gp.max_accel_norm_error;
                if (within_gate) {
                    const float base_sigma =
                        (gp.sigma_rad > 0.0f && std::isfinite(gp.sigma_rad)) ? gp.sigma_rad : 0.02f;
                    const float sigma_norm = accel_norm_error / gravity_norm;
                    const float sigma_eff = std::sqrt(base_sigma * base_sigma + sigma_norm * sigma_norm);
                    const Eigen::Vector3f gravity_up_lidar =
                        (meas.R_lidar_imu * (meas.gravity_up_imu / accel_norm)).normalized();
                    if (gravity_up_lidar.allFinite() && std::isfinite(sigma_eff) && sigma_eff > 0.0f) {
                        frame.gravity = MappingScanGravity{gravity_up_lidar, sigma_eff};
                    }
                }
            }
        }
    }

    frame.pipeline_processing_times = this->pipeline_->get_current_processing_time();
    frame.processing_subtotal = frame.dt_from_ros2_msg;
    for (const auto& item : frame.pipeline_processing_times) {
        frame.processing_subtotal += item.second;
    }
}

LidarInertialOdometryBaseNode::ProcessedFrame LidarInertialOdometryBaseNode::process_point_cloud_message(
    const sensor_msgs::msg::PointCloud2& msg) {
    ProcessedFrame frame;
    if (!this->prepare_point_cloud_message(msg, frame)) {
        return frame;
    }

    this->process_prepared_point_cloud_message(rclcpp::Time(msg.header.stamp).seconds(), frame);
    return frame;
}

void LidarInertialOdometryBaseNode::publish_processed_frame(const std_msgs::msg::Header& header,
                                                            ProcessedFrame& frame) {
    frame.publish_time = 0.0;
    time_utils::measure_execution(
        [&]() {
            if (this->publish_tf_enabled() && this->tf_broadcaster_ != nullptr) {
                // Single dynamic transform odom → base_link (REP-105).  The static
                // base_link → sensor extrinsic is published separately (launch).
                this->tf_broadcaster_->sendTransform(this->make_transform_message(header, frame.odom));
            }

            if (this->publish_odom_enabled()) {
                if (this->pub_odom_ != nullptr) {
                    this->pub_odom_->publish(this->make_odom_message(header, frame.odom));
                }
                if (this->pub_pose_ != nullptr) {
                    this->pub_pose_->publish(this->make_pose_message(header, frame.odom));
                }
                if (this->pub_keyframe_pose_ != nullptr) {
                    this->pub_keyframe_pose_->publish(this->make_keyframe_pose_message(header, frame.keyframe_pose));
                }
            }

            // Mapping scans are sent after the primary outputs so that a synchronous
            // mapper cannot delay odom/TF. The input scan is deskewed in place by LIO
            // before filtering and downsampling. IMU-only frames have no scan to map.
            if ((frame.result == ResultType::success || frame.result == ResultType::first_frame) &&
                this->scan_pc_) {
                try {
                    this->mapping_scan_publisher_.publish(header, this->odom_frame_id_, frame.odom,
                                                          *this->scan_pc_, this->params_.imu.deskew.enable,
                                                          frame.gravity);
                } catch (const std::exception& e) {
                    RCLCPP_WARN(this->get_logger(), "Skipping mapping scan: %s", e.what());
                }
            }

            if (!this->publish_debug_clouds_enabled()) {
                return;
            }

            if (this->pub_preprocessed_ != nullptr && this->pub_preprocessed_->get_subscription_count() > 0) {
                const auto pc_msg = toROS2msg(this->pipeline_->get_preprocessed_point_cloud(), header);
                if (pc_msg != nullptr) {
                    this->pub_preprocessed_->publish(*pc_msg);
                }
            }

            if (this->pub_submap_ != nullptr && this->pub_submap_->get_subscription_count() > 0) {
                auto submap_msg = toROS2msg(this->pipeline_->get_submap_point_cloud(), header);
                if (submap_msg != nullptr) {
                    // The submap point cloud is stored in the odom (world) frame.
                    submap_msg->header.frame_id = this->odom_frame_id_;
                    this->pub_submap_->publish(*submap_msg);
                }
            }
        },
        frame.publish_time);
}

// ---------------------------------------------------------------------------
// Message helpers (same logic as LidarInertialOdometryNode)
// ---------------------------------------------------------------------------

nav_msgs::msg::Odometry LidarInertialOdometryBaseNode::make_odom_message(const std_msgs::msg::Header& header,
                                                                         const Eigen::Isometry3f& odom) const {
    const Eigen::Isometry3f T = odom * this->T_lidar_to_base_link_;
    const Eigen::Quaternionf q(T.rotation());

    nav_msgs::msg::Odometry msg;
    msg.header.stamp = header.stamp;
    msg.header.frame_id = this->odom_frame_id_;
    msg.child_frame_id = this->base_link_id_;
    msg.pose.pose.position.x = T.translation().x();
    msg.pose.pose.position.y = T.translation().y();
    msg.pose.pose.position.z = T.translation().z();
    msg.pose.pose.orientation.x = q.x();
    msg.pose.pose.orientation.y = q.y();
    msg.pose.pose.orientation.z = q.z();
    msg.pose.pose.orientation.w = q.w();
    return msg;
}

geometry_msgs::msg::PoseStamped LidarInertialOdometryBaseNode::make_pose_message(const std_msgs::msg::Header& header,
                                                                                 const Eigen::Isometry3f& odom) const {
    const auto odom_msg = this->make_odom_message(header, odom);
    geometry_msgs::msg::PoseStamped pose;
    pose.header = odom_msg.header;
    pose.pose = odom_msg.pose.pose;
    return pose;
}

nav_msgs::msg::Odometry LidarInertialOdometryBaseNode::make_keyframe_pose_message(const std_msgs::msg::Header& header,
                                                                                  const Eigen::Isometry3f& odom) const {
    return this->make_odom_message(header, odom);
}

geometry_msgs::msg::TransformStamped LidarInertialOdometryBaseNode::make_transform_message(
    const std_msgs::msg::Header& header, const Eigen::Isometry3f& odom) const {
    const Eigen::Isometry3f T = odom * this->T_lidar_to_base_link_;
    const Eigen::Quaternionf q(T.rotation());

    geometry_msgs::msg::TransformStamped tf;
    tf.header.stamp = header.stamp;
    tf.header.frame_id = this->odom_frame_id_;
    tf.child_frame_id = this->base_link_id_;
    tf.transform.translation.x = T.translation().x();
    tf.transform.translation.y = T.translation().y();
    tf.transform.translation.z = T.translation().z();
    tf.transform.rotation.x = q.x();
    tf.transform.rotation.y = q.y();
    tf.transform.rotation.z = q.z();
    tf.transform.rotation.w = q.w();
    return tf;
}

void LidarInertialOdometryBaseNode::record_processing_times(const ProcessedFrame& frame) {
    const double total_time = frame.processing_subtotal + frame.publish_time;

    this->add_delta_time("0. from ROS 2 msg", frame.dt_from_ros2_msg);
    for (const auto& [process_name, time] : frame.pipeline_processing_times) {
        this->add_delta_time(process_name, time);
    }
    this->add_delta_time("5. publish ROS 2 msg", frame.publish_time);
    this->add_delta_time("6. total", total_time);

    this->print_processing_times("0. from ROS 2 msg", frame.dt_from_ros2_msg);
    for (const auto& [process_name, time] : frame.pipeline_processing_times) {
        this->print_processing_times(process_name, time);
    }
    this->print_processing_times("5. publish ROS 2 msg", frame.publish_time);
    this->print_processing_times("6. total", total_time);
    RCLCPP_INFO(this->get_logger(), "");
}

void LidarInertialOdometryBaseNode::add_delta_time(const std::string& name, double dt) {
    if (this->processing_times_.count(name) > 0) {
        this->processing_times_[name].push_back(dt);
    } else {
        this->processing_times_[name] = {dt};
    }
}

void LidarInertialOdometryBaseNode::print_processing_times(const std::string& name, double dt) {
    constexpr size_t LENGTH = 24;
    std::string log = name + ": ";
    if (name.length() < LENGTH) {
        log += std::string(LENGTH - name.length(), ' ');
    }
    log += "%9.2f us";
    RCLCPP_INFO(this->get_logger(), log.c_str(), dt);
}

void LidarInertialOdometryBaseNode::log_processing_times() {
    RCLCPP_INFO(this->get_logger(), "");
    RCLCPP_INFO(this->get_logger(), "MAX processing time");

    const auto total_processing_times = this->pipeline_->get_total_processing_times();
    this->processing_times_.insert(total_processing_times.begin(), total_processing_times.end());

    for (auto& item : this->processing_times_) {
        if (item.second.empty()) continue;
        const double max = *std::max_element(item.second.begin(), item.second.end());
        this->print_processing_times(item.first, max);
    }

    RCLCPP_INFO(this->get_logger(), "");
    RCLCPP_INFO(this->get_logger(), "MEAN processing time");
    for (auto& item : this->processing_times_) {
        if (item.second.empty()) continue;
        const double avg =
            std::accumulate(item.second.begin(), item.second.end(), 0.0) / static_cast<double>(item.second.size());
        this->print_processing_times(item.first, avg);
    }

    RCLCPP_INFO(this->get_logger(), "");
    RCLCPP_INFO(this->get_logger(), "MEDIAN processing time");
    for (auto& item : this->processing_times_) {
        if (item.second.empty()) continue;
        std::sort(item.second.begin(), item.second.end());
        const double median = item.second[item.second.size() / 2];
        this->print_processing_times(item.first, median);
    }
    RCLCPP_INFO(this->get_logger(), "");
}

}  // namespace ros2
}  // namespace sycl_points
