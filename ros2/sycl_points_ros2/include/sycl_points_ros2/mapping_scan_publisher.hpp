#pragma once

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include <Eigen/Geometry>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/header.hpp>
#include <sycl_points/points/point_cloud.hpp>
#include <sycl_points/ros2/convert.hpp>
#include <sycl_points_msgs/msg/mapping_scan.hpp>

namespace sycl_points::ros2 {

/// Optional dynamically-compensated gravity-up observation in the LiDAR frame.
struct MappingScanGravity {
    Eigen::Vector3f gravity_up = Eigen::Vector3f::Zero();  // unit up vector in LiDAR frame
    float sigma_rad = 0.0f;                                // effective angular std-dev [rad]
};

/// Publish scan and LiDAR pose atomically; the mapper never has to synchronize
/// separate odometry and point cloud topics (whose odometry pose is for base_link).
class MappingScanPublisher {
public:
    void initialize(rclcpp::Node& node, const std::string& topic) {
        if (node.declare_parameter<bool>("mapping/output/enable", true)) {
            // Keep only the newest scan by default: an unsampled cloud is several MB, so a deep
            // queue would hoard memory and delay the mapper. Omitted scans appear as sequence gaps.
            // A backend that must not lose scans can raise mapping/output/qos_depth.
            const int64_t requested_depth = node.declare_parameter<int64_t>("mapping/output/qos_depth", 1);
            const size_t depth = requested_depth > 0 ? static_cast<size_t>(requested_depth) : 1U;
            publisher_ = node.create_publisher<sycl_points_msgs::msg::MappingScan>(
                topic, rclcpp::QoS(rclcpp::KeepLast(depth)).reliable());
        }
    }

    bool has_subscribers() const {
        return publisher_ && publisher_->get_subscription_count() > 0;
    }

    /// Record an accepted scan that cannot be exported (e.g. failed IMU deskew).
    void skip() { ++sequence_; }

    void publish(const std_msgs::msg::Header& scan_header, const std::string& odom_frame,
                 const Eigen::Isometry3f& lidar_pose, const PointCloudShared& cloud, bool deskewed,
                 const std::optional<MappingScanGravity>& gravity = std::nullopt) {
        const uint64_t sequence = sequence_++;
        if (!has_subscribers()) return;

        auto converted = toROS2msg(cloud, scan_header);
        if (!converted) return;

        sycl_points_msgs::msg::MappingScan message;
        message.sequence = sequence;
        message.deskewed = deskewed;
        message.cloud = std::move(*converted);
        message.lidar_pose.header.stamp = scan_header.stamp;
        message.lidar_pose.header.frame_id = odom_frame;
        message.lidar_pose.pose.position.x = lidar_pose.translation().x();
        message.lidar_pose.pose.position.y = lidar_pose.translation().y();
        message.lidar_pose.pose.position.z = lidar_pose.translation().z();
        const Eigen::Quaternionf q(lidar_pose.rotation());
        message.lidar_pose.pose.orientation.x = q.x();
        message.lidar_pose.pose.orientation.y = q.y();
        message.lidar_pose.pose.orientation.z = q.z();
        message.lidar_pose.pose.orientation.w = q.w();
        if (gravity.has_value() && gravity->gravity_up.allFinite() && gravity->gravity_up.norm() > 1e-6f &&
            std::isfinite(gravity->sigma_rad) && gravity->sigma_rad > 0.0f) {
            const Eigen::Vector3f u = gravity->gravity_up.normalized();
            message.has_gravity = true;
            message.gravity_up.x = u.x();
            message.gravity_up.y = u.y();
            message.gravity_up.z = u.z();
            message.gravity_sigma_rad = gravity->sigma_rad;
        } else {
            message.has_gravity = false;
            message.gravity_up.x = 0.0;
            message.gravity_up.y = 0.0;
            message.gravity_up.z = 0.0;
            message.gravity_sigma_rad = 0.0f;
        }
        publisher_->publish(std::move(message));
    }

private:
    rclcpp::Publisher<sycl_points_msgs::msg::MappingScan>::SharedPtr publisher_;
    uint64_t sequence_ = 0;
};

}  // namespace sycl_points::ros2
