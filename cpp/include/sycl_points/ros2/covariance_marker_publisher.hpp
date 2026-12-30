#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <geometry_msgs/msg/point.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/color_rgba.hpp>
#include <string>
#include <visualization_msgs/msg/marker_array.hpp>

#include "sycl_points/points/point_cloud.hpp"

namespace sycl_points {
namespace ros2 {

/// @brief Configuration parameters for covariance visualization
struct CovarianceMarkerConfig {
    std::string topic_name = "covariance_markers";
    std::string marker_ns = "covariance_ellipsoids";
    double scale_factor = 1.0;       // Sigma multiplier for ellipsoid size
    double min_scale = 0.001;        // Minimum ellipsoid scale
    double max_scale = 1.0;          // Maximum ellipsoid scale
    float alpha = 0.5f;              // Marker transparency
    bool color_by_planarity = true;  // Color based on planarity indicator
    float default_r = 0.0f;          // Default red color (if not using planarity)
    float default_g = 1.0f;          // Default green color
    float default_b = 0.2f;          // Default blue color
    size_t qos_depth = 10;           // QoS history depth
};

/// @brief Publisher class for visualizing point cloud covariance matrices as ellipsoid markers
class CovarianceMarkerPublisher {
public:
    using Ptr = std::shared_ptr<CovarianceMarkerPublisher>;
    using ConstPtr = std::shared_ptr<const CovarianceMarkerPublisher>;

    /// @brief Constructor
    /// @param node ROS2 node to create publisher on
    /// @param config Configuration parameters
    explicit CovarianceMarkerPublisher(rclcpp::Node& node,
                                       const CovarianceMarkerConfig& config = CovarianceMarkerConfig())
        : config_(config), node_(node) {
        init_publisher();
    }

    /// @brief Constructor with topic name override
    /// @param node ROS2 node to create publisher on
    /// @param topic_name Topic name for the MarkerArray publisher
    CovarianceMarkerPublisher(rclcpp::Node& node, const std::string& topic_name) : node_(node) {
        config_.topic_name = topic_name;
        init_publisher();
    }

    /// @brief Get the topic name
    /// @return Topic name string
    const char* get_topic_name() const { return publisher_->get_topic_name(); }

    /// @brief Get the number of subscribers
    /// @return Number of subscribers to the marker topic
    size_t get_subscription_count() const { return publisher_->get_subscription_count(); }

    /// @brief Check if there are any subscribers
    /// @return True if there are subscribers
    bool has_subscribers() const { return get_subscription_count() > 0; }

    /// @brief Get the configuration
    /// @return Current configuration
    const CovarianceMarkerConfig& get_config() const { return config_; }

    /// @brief Set the configuration
    /// @param config New configuration
    void set_config(const CovarianceMarkerConfig& config) { config_ = config; }

    /// @brief Publish covariance markers for a point cloud
    /// @param header ROS2 message header (timestamp and frame_id)
    /// @param cloud Point cloud with covariance data
    void publish(const std_msgs::msg::Header& header, const PointCloudShared& cloud) {
        if (!cloud.has_cov() || cloud.size() == 0) {
            return;
        }

        auto marker_array = create_marker_array(header, cloud);
        publisher_->publish(std::move(marker_array));
    }

    /// @brief Publish covariance markers only if there are subscribers
    /// @param header ROS2 message header (timestamp and frame_id)
    /// @param cloud Point cloud with covariance data
    /// @return True if markers were published
    bool publish_if_subscribed(const std_msgs::msg::Header& header, const PointCloudShared& cloud) {
        if (!has_subscribers()) {
            return false;
        }
        publish(header, cloud);
        return true;
    }

    /// @brief Create a MarkerArray from point cloud covariances
    /// @param header ROS2 message header
    /// @param cloud Point cloud with covariance data
    /// @return MarkerArray message containing a single TRIANGLE_LIST marker for all ellipsoids
    visualization_msgs::msg::MarkerArray::UniquePtr create_marker_array(const std_msgs::msg::Header& header,
                                                                        const PointCloudShared& cloud) const {
        visualization_msgs::msg::MarkerArray::UniquePtr marker_array =
            std::make_unique<visualization_msgs::msg::MarkerArray>();

        if (!cloud.has_cov() || cloud.size() == 0) {
            return marker_array;
        }

        const size_t num_points = cloud.size();
        const auto* points_ptr = cloud.points_ptr();
        const auto* covs_ptr = cloud.covs_ptr();

        // Unit octahedron vertices (6 vertices, 8 triangles, outward CCW winding).
        static constexpr std::array<std::array<float, 3>, 24> kOctahedronVerts = {{
            // +z hemisphere
            {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
            {0.0f, 1.0f, 0.0f}, {-1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
            {-1.0f, 0.0f, 0.0f}, {0.0f, -1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
            {0.0f, -1.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
            // -z hemisphere
            {0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f},
            {-1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, -1.0f},
            {0.0f, -1.0f, 0.0f}, {-1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f},
            {1.0f, 0.0f, 0.0f}, {0.0f, -1.0f, 0.0f}, {0.0f, 0.0f, -1.0f},
        }};

        visualization_msgs::msg::Marker marker;
        marker.header = header;
        marker.ns = config_.marker_ns;
        marker.id = 0;
        marker.type = visualization_msgs::msg::Marker::TRIANGLE_LIST;
        marker.pose.orientation.w = 1.0;
        marker.scale.x = 1.0;
        marker.scale.y = 1.0;
        marker.scale.z = 1.0;
        marker.color.a = config_.alpha;

        marker.points.reserve(num_points * kOctahedronVerts.size());
        marker.colors.reserve(num_points * kOctahedronVerts.size());

        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> solver;
        constexpr float kMinEigenvalue = 1e-8f;

        for (size_t i = 0; i < num_points; ++i) {
            const Eigen::Matrix3f cov3x3 = covs_ptr[i].block<3, 3>(0, 0);
            solver.computeDirect(cov3x3);
            if (solver.info() != Eigen::Success) {
                continue;
            }

            const Eigen::Vector3f eigenvalues = solver.eigenvalues();
            if (!eigenvalues.allFinite() || eigenvalues.minCoeff() < kMinEigenvalue) {
                continue;
            }

            Eigen::Matrix3f rotation = solver.eigenvectors();
            if (rotation.determinant() < 0.0f) {
                rotation.col(0) *= -1.0f;
            }

            // SPHERE scale is a diameter, so use 0.5 * clamped_scale as the ellipsoid semi-axis radius.
            const float rx = 0.5f * static_cast<float>(std::clamp(
                config_.scale_factor * static_cast<double>(std::sqrt(eigenvalues(0))),
                config_.min_scale, config_.max_scale));
            const float ry = 0.5f * static_cast<float>(std::clamp(
                config_.scale_factor * static_cast<double>(std::sqrt(eigenvalues(1))),
                config_.min_scale, config_.max_scale));
            const float rz = 0.5f * static_cast<float>(std::clamp(
                config_.scale_factor * static_cast<double>(std::sqrt(eigenvalues(2))),
                config_.min_scale, config_.max_scale));

            Eigen::Matrix3f transform;
            transform.col(0) = rotation.col(0) * rx;
            transform.col(1) = rotation.col(1) * ry;
            transform.col(2) = rotation.col(2) * rz;

            std_msgs::msg::ColorRGBA color;
            if (config_.color_by_planarity) {
                const float planarity = std::clamp(1.0f - eigenvalues(0) / (eigenvalues(2) + 1e-6f), 0.0f, 1.0f);
                color.r = 1.0f - planarity;
                color.g = planarity;
                color.b = 0.2f;
            } else {
                color.r = config_.default_r;
                color.g = config_.default_g;
                color.b = config_.default_b;
            }
            color.a = config_.alpha;

            const Eigen::Vector3f center = points_ptr[i].head<3>();
            for (const auto& v : kOctahedronVerts) {
                const Eigen::Vector3f world =
                    center + transform.col(0) * v[0] + transform.col(1) * v[1] + transform.col(2) * v[2];
                geometry_msgs::msg::Point p;
                p.x = static_cast<double>(world.x());
                p.y = static_cast<double>(world.y());
                p.z = static_cast<double>(world.z());
                marker.points.push_back(p);
                marker.colors.push_back(color);
            }
        }

        marker.action = marker.points.empty() ? visualization_msgs::msg::Marker::DELETE
                                              : visualization_msgs::msg::Marker::ADD;
        marker_array->markers.push_back(std::move(marker));
        return marker_array;
    }

private:
    /// @brief Initialize the publisher with current configuration
    void init_publisher() {
        publisher_ = node_.create_publisher<visualization_msgs::msg::MarkerArray>(
            config_.topic_name, rclcpp::QoS(static_cast<size_t>(config_.qos_depth)));
    }

    CovarianceMarkerConfig config_;
    rclcpp::Node& node_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr publisher_;
};

}  // namespace ros2
}  // namespace sycl_points
