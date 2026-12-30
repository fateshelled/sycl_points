#pragma once

#include <Eigen/Core>
#include <geometry_msgs/msg/point.hpp>
#include <memory>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/color_rgba.hpp>
#include <std_msgs/msg/header.hpp>
#include <string>
#include <vector>
#include <visualization_msgs/msg/marker_array.hpp>

#include "sycl_points/pipeline/global_mapping.hpp"

namespace sycl_points {
namespace ros2 {

/// @brief Configuration parameters for pose-graph visualization markers.
struct PoseGraphMarkerConfig {
    std::string topic_name = "sycl_map/pose_graph";
    double node_scale = 0.4;
    double edge_1hop_width = 0.08;
    double edge_khop_width = 0.06;
    double edge_fallback_width = 0.10;
    double edge_loop_width = 0.14;
    size_t qos_depth = 1U;
    bool transient_local = true;
};

/// @brief Lightweight snapshot of one submap node for thread-safe marker construction.
struct PoseGraphNodeSnapshot {
    Eigen::Vector3f position = Eigen::Vector3f::Zero();
    bool has_pose = false;
    bool finalized = false;
};

/// @brief Lightweight snapshot of one pose-graph edge for thread-safe marker construction.
struct PoseGraphEdgeSnapshot {
    size_t from = 0U;
    size_t to = 0U;
    pipeline::MappingEdge::Kind kind = pipeline::MappingEdge::Kind::OdomFallback;
};

/// @brief Publisher class for visualizing submap pose-graph nodes and edges as a compact MarkerArray.
/// @details Marker namespaces and colors:
///          - `submap_nodes` (SPHERE_LIST): blue (0.2, 0.6, 1.0, 0.9) = finalized submap,
///                                          white (1.0, 1.0, 1.0, 0.9) = active (unfinalized) submap
///          - `edges_1hop` (LINE_LIST):     green (0.1, 0.9, 0.2, 0.9) = 1-hop adjacent GICP edge
///          - `edges_khop` (LINE_LIST):     cyan (0.0, 0.85, 0.95, 0.85) = k-hop (k >= 2) adjacent GICP edge
///          - `edges_fallback` (LINE_LIST): orange (1.0, 0.6, 0.0, 0.9) = OdomFallback edge
///          - `edges_loop` (LINE_LIST):     red (1.0, 0.15, 0.35, 1.0) = LoopGICP edge
class PoseGraphMarkerPublisher {
public:
    using Ptr = std::shared_ptr<PoseGraphMarkerPublisher>;
    using ConstPtr = std::shared_ptr<const PoseGraphMarkerPublisher>;

    /// @brief Constructor with configuration.
    explicit PoseGraphMarkerPublisher(rclcpp::Node& node,
                                      const PoseGraphMarkerConfig& config = PoseGraphMarkerConfig())
        : config_(config), node_(node) {
        this->init_publisher();
    }

    /// @brief Constructor with topic name override.
    PoseGraphMarkerPublisher(rclcpp::Node& node, const std::string& topic_name) : node_(node) {
        this->config_.topic_name = topic_name;
        this->init_publisher();
    }

    /// @brief Get the topic name.
    const char* get_topic_name() const { return this->publisher_->get_topic_name(); }

    /// @brief Get the number of subscribers.
    size_t get_subscription_count() const { return this->publisher_->get_subscription_count(); }

    /// @brief Check if there are any subscribers.
    bool has_subscribers() const { return this->get_subscription_count() > 0U; }

    /// @brief Get the configuration.
    const PoseGraphMarkerConfig& get_config() const { return this->config_; }

    /// @brief Set the configuration.
    void set_config(const PoseGraphMarkerConfig& config) { this->config_ = config; }

    /// @brief Publish pose-graph markers from lightweight snapshots.
    void publish(const std_msgs::msg::Header& header, const std::vector<PoseGraphNodeSnapshot>& nodes,
                 const std::vector<PoseGraphEdgeSnapshot>& edges) {
        auto marker_array = this->create_marker_array(header, nodes, edges);
        this->publisher_->publish(std::move(marker_array));
    }

    /// @brief Publish pose-graph markers directly from GlobalMapping records.
    void publish(const std_msgs::msg::Header& header, const std::vector<pipeline::SubmapRecord>& submaps,
                 const std::vector<pipeline::MappingEdge>& edges) {
        std::vector<PoseGraphNodeSnapshot> node_snapshots;
        node_snapshots.reserve(submaps.size());
        for (const auto& s : submaps) {
            node_snapshots.push_back({s.T_map_S.translation(), s.has_T_map, s.finalized});
        }
        std::vector<PoseGraphEdgeSnapshot> edge_snapshots;
        edge_snapshots.reserve(edges.size());
        for (const auto& e : edges) {
            edge_snapshots.push_back({e.from, e.to, e.kind});
        }
        this->publish(header, node_snapshots, edge_snapshots);
    }

    /// @brief Publish pose-graph markers only if there are subscribers.
    bool publish_if_subscribed(const std_msgs::msg::Header& header, const std::vector<PoseGraphNodeSnapshot>& nodes,
                               const std::vector<PoseGraphEdgeSnapshot>& edges) {
        if (!this->has_subscribers()) {
            return false;
        }
        this->publish(header, nodes, edges);
        return true;
    }

    /// @brief Publish pose-graph markers directly from GlobalMapping records only if there are subscribers.
    bool publish_if_subscribed(const std_msgs::msg::Header& header, const std::vector<pipeline::SubmapRecord>& submaps,
                               const std::vector<pipeline::MappingEdge>& edges) {
        if (!this->has_subscribers()) {
            return false;
        }
        this->publish(header, submaps, edges);
        return true;
    }

    /// @brief Create a MarkerArray containing up to 5 compact markers (1 SPHERE_LIST + 4 LINE_LIST).
    visualization_msgs::msg::MarkerArray::UniquePtr create_marker_array(
        const std_msgs::msg::Header& header, const std::vector<PoseGraphNodeSnapshot>& nodes,
        const std::vector<PoseGraphEdgeSnapshot>& edges) const {
        auto marker_array = std::make_unique<visualization_msgs::msg::MarkerArray>();

        auto to_point = [](const Eigen::Vector3f& v) {
            geometry_msgs::msg::Point p;
            p.x = static_cast<double>(v.x());
            p.y = static_cast<double>(v.y());
            p.z = static_cast<double>(v.z());
            return p;
        };
        auto make_color = [](const float r, const float g, const float b, const float a) {
            std_msgs::msg::ColorRGBA c;
            c.r = r;
            c.g = g;
            c.b = b;
            c.a = a;
            return c;
        };
        auto make_line_marker = [&](const char* ns, const double width, const std_msgs::msg::ColorRGBA& color) {
            visualization_msgs::msg::Marker m;
            m.header = header;
            m.ns = ns;
            m.id = 0;
            m.type = visualization_msgs::msg::Marker::LINE_LIST;
            m.pose.orientation.w = 1.0;
            m.scale.x = width;
            m.color = color;
            return m;
        };

        visualization_msgs::msg::Marker nodes_marker;
        nodes_marker.header = header;
        nodes_marker.ns = "submap_nodes";
        nodes_marker.id = 0;
        nodes_marker.type = visualization_msgs::msg::Marker::SPHERE_LIST;
        nodes_marker.pose.orientation.w = 1.0;
        nodes_marker.scale.x = this->config_.node_scale;
        nodes_marker.scale.y = this->config_.node_scale;
        nodes_marker.scale.z = this->config_.node_scale;
        nodes_marker.color.a = 1.0f;
        nodes_marker.points.reserve(nodes.size());
        nodes_marker.colors.reserve(nodes.size());

        const auto color_finalized = make_color(0.2f, 0.6f, 1.0f, 0.9f);
        const auto color_active = make_color(1.0f, 1.0f, 1.0f, 0.9f);
        for (const auto& n : nodes) {
            if (!n.has_pose) {
                continue;
            }
            nodes_marker.points.push_back(to_point(n.position));
            nodes_marker.colors.push_back(n.finalized ? color_finalized : color_active);
        }

        auto edges_1hop =
            make_line_marker("edges_1hop", this->config_.edge_1hop_width, make_color(0.1f, 0.9f, 0.2f, 0.9f));
        auto edges_khop =
            make_line_marker("edges_khop", this->config_.edge_khop_width, make_color(0.0f, 0.85f, 0.95f, 0.85f));
        auto edges_fallback =
            make_line_marker("edges_fallback", this->config_.edge_fallback_width, make_color(1.0f, 0.6f, 0.0f, 0.9f));
        auto edges_loop =
            make_line_marker("edges_loop", this->config_.edge_loop_width, make_color(1.0f, 0.15f, 0.35f, 1.0f));

        for (const auto& e : edges) {
            if (e.from >= nodes.size() || e.to >= nodes.size() || !nodes[e.from].has_pose || !nodes[e.to].has_pose) {
                continue;
            }
            visualization_msgs::msg::Marker* target = nullptr;
            switch (e.kind) {
                case pipeline::MappingEdge::Kind::LoopGICP:
                    target = &edges_loop;
                    break;
                case pipeline::MappingEdge::Kind::OdomFallback:
                    target = &edges_fallback;
                    break;
                case pipeline::MappingEdge::Kind::GICP: {
                    const size_t gap = e.to >= e.from ? (e.to - e.from) : (e.from - e.to);
                    target = (gap <= 1U) ? &edges_1hop : &edges_khop;
                    break;
                }
            }
            target->points.push_back(to_point(nodes[e.from].position));
            target->points.push_back(to_point(nodes[e.to].position));
        }

        marker_array->markers.reserve(5U);
        auto push_marker = [&](visualization_msgs::msg::Marker&& m) {
            m.action = m.points.empty() ? visualization_msgs::msg::Marker::DELETE
                                        : visualization_msgs::msg::Marker::ADD;
            marker_array->markers.push_back(std::move(m));
        };
        push_marker(std::move(nodes_marker));
        push_marker(std::move(edges_1hop));
        push_marker(std::move(edges_khop));
        push_marker(std::move(edges_fallback));
        push_marker(std::move(edges_loop));
        return marker_array;
    }

private:
    void init_publisher() {
        rclcpp::QoS qos = rclcpp::QoS(this->config_.qos_depth).reliable();
        if (this->config_.transient_local) {
            qos.transient_local();
        }
        this->publisher_ = this->node_.create_publisher<visualization_msgs::msg::MarkerArray>(
            this->config_.topic_name, qos);
    }

    PoseGraphMarkerConfig config_;
    rclcpp::Node& node_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr publisher_;
};

}  // namespace ros2
}  // namespace sycl_points
