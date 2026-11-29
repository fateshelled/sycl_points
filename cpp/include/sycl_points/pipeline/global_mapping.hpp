#pragma once

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sycl_points/algorithms/feature/covariance.hpp"
#include "sycl_points/algorithms/filter/voxel_downsampling.hpp"
#include "sycl_points/algorithms/knn/kdtree.hpp"
#include "sycl_points/algorithms/mapping/occupancy_grid_map.hpp"
#include "sycl_points/algorithms/registration/registration.hpp"
#include "sycl_points/io/point_cloud_writer.hpp"
#include "sycl_points/points/point_cloud.hpp"
#include "sycl_points/utils/eigen_utils.hpp"
#include "sycl_points/utils/time_utils.hpp"

namespace sycl_points {
namespace pipeline {

/// @brief Parameters of the global mapping backend.
struct GlobalMappingParams {
    /// @brief Voxel size of the stored submaps in meters.
    float voxel_size = 0.1f;
    /// @brief Initial hash table capacity of each working map.
    size_t initial_capacity = 1920001U;
    /// @brief Enable free-space ray updates in the stored submaps.
    bool free_space_updates_enabled = true;
    /// @brief Enable frame-age based voxel pruning. Disabled for stored submaps.
    bool voxel_pruning_enabled = false;
    /// @brief Load factor of the current submap that starts the next one.
    float submap_restart_load_factor = 0.5f;
    /// @brief Number of scans inserted into both the old and the new submap.
    size_t overlap_frames = 10U;
    /// @brief Voxel size used to build the lightweight clouds for adjacent registration.
    float registration_voxel_size = 0.2f;
    /// @brief Number of neighbors used to estimate per-point covariances.
    size_t covariance_neighbor_num = 10U;
    /// @brief Minimum inlier ratio of an accepted adjacent registration.
    float registration_inlier_ratio_threshold = 0.7f;
    /// @brief Maximum translation change from the frontend relative pose in meters.
    float registration_max_translation_change = 0.5f;
    /// @brief Maximum rotation change from the frontend relative pose in degrees.
    float registration_max_rotation_change_deg = 2.0f;
    /// @brief Directory for saved submaps. Empty disables persistence.
    std::string output_directory;
};

/// @brief Stored information about one segment submap.
struct SubmapRecord {
    size_t id = 0U;
    /// @brief Pose of the submap base frame in the frontend odom frame.
    Eigen::Isometry3f T_odom_S = Eigen::Isometry3f::Identity();
    /// @brief Pose of the submap in the map frame.
    Eigen::Isometry3f T_map_S = Eigen::Isometry3f::Identity();
    bool has_T_map = false;
    bool finalized = false;
    uint64_t first_sequence = 0U;
    uint64_t last_sequence = 0U;
    double first_stamp = 0.0;
    double last_stamp = 0.0;
    size_t num_points = 0U;
};

/// @brief Measurement connecting two adjacent submaps.
struct MappingEdge {
    enum class Kind { GICP, OdomFallback };

    size_t from = 0U;
    size_t to = 0U;
    Kind kind = Kind::OdomFallback;
    bool verified = false;
    Eigen::Isometry3f Z = Eigen::Isometry3f::Identity();
    float inlier_ratio = 0.0f;
    float translation_change = 0.0f;
    float rotation_change_deg = 0.0f;
    float error = 0.0f;
};

/// @brief Builds segment submaps from accepted frontend scans and connects adjacent submaps.
/// @note The class is intended to be driven from a single processing thread.
class GlobalMapping {
public:
    GlobalMapping(const sycl_utils::DeviceQueue& queue, const GlobalMappingParams& params = GlobalMappingParams())
        : queue_(queue), params_(params) {
        this->validate_params();
        this->create_map(this->map_a_);
        this->create_map(this->map_b_);
        this->standby_map_ = this->map_b_.get();
    }

    /// @brief Insert one accepted scan.
    /// @param cloud Point cloud in the LiDAR frame. Covariances are estimated internally.
    /// @param T_odom_lidar LiDAR pose in the frontend odom frame at the scan reference time.
    /// @param sequence Frontend mapping scan sequence number.
    /// @param stamp Scan reference time in seconds.
    void add_scan(const PointCloudShared& cloud, const Eigen::Isometry3f& T_odom_lidar, const uint64_t sequence,
                  const double stamp) {
        this->clear_current_processing_time();

        if (!cloud.points || cloud.points->empty()) {
            return;
        }

        // Covariance is estimated once per scan and reused for every submap it contributes to.
        PointCloudShared scan_cloud(this->queue_, cloud);
        {
            double dt_filter = 0.0;
            time_utils::measure_execution([&]() { this->filter_invalid_points(scan_cloud); }, dt_filter);
            this->add_delta_time(ProcessName::filter_invalid_points, dt_filter);
        }
        if (scan_cloud.size() == 0U) {
            return;
        }
        {
            double dt_covariance = 0.0;
            time_utils::measure_execution([&]() { this->estimate_covariances(scan_cloud); }, dt_covariance);
            this->add_delta_time(ProcessName::compute_covariances, dt_covariance);
        }

        if (this->active_map_ == nullptr) {
            double dt_start = 0.0;
            time_utils::measure_execution(
                [&]() { this->start_first_submap(scan_cloud, T_odom_lidar, sequence, stamp); }, dt_start);
            this->add_delta_time(ProcessName::insert_scan, dt_start);
            return;
        }

        double dt_insert = 0.0;
        time_utils::measure_execution([&]() { this->insert_into_active(scan_cloud, T_odom_lidar, sequence, stamp); },
                                      dt_insert);

        if (this->overlap_frames_left_ > 0U) {
            time_utils::measure_execution([&]() { this->insert_into_old(scan_cloud, T_odom_lidar, sequence, stamp); },
                                          dt_insert);
            --this->overlap_frames_left_;
            if (this->overlap_frames_left_ == 0U) {
                // The overlap insert and the old submap finalization share the insert stage.
                time_utils::measure_execution([&]() { this->finalize_old_submap(); }, dt_insert);
            }
        }
        this->add_delta_time(ProcessName::insert_scan, dt_insert);

        {
            double dt_update = 0.0;
            time_utils::measure_execution(
                [&]() { this->maybe_start_next_submap(scan_cloud, T_odom_lidar, sequence, stamp); }, dt_update);
            this->add_delta_time(ProcessName::update_submap, dt_update);
        }
    }

    /// @brief Finalize the submaps that are still in progress.
    /// @note After this call the object must not be reused.
    void flush() {
        this->clear_current_processing_time();

        double dt_finalize = 0.0;
        if (this->overlap_frames_left_ > 0U) {
            this->overlap_frames_left_ = 0U;
            time_utils::measure_execution([&]() { this->finalize_old_submap(); }, dt_finalize);
        }
        if (this->active_map_ != nullptr) {
            time_utils::measure_execution([&]() { this->finalize_active_submap(); }, dt_finalize);
        }
        this->add_delta_time(ProcessName::finalize_submap, dt_finalize);
    }

    /// @brief Assemble the finalized submaps into one point cloud in the map frame.
    /// @param result Output point cloud. Covariances are included when the submaps have them.
    /// @param voxel_size If positive, the assembled cloud is downsampled before output.
    /// @return true when at least one finalized submap contributed points.
    bool build_map_cloud(PointCloudShared& result, const float voxel_size = 0.0f) const {
        // Count only the submap clouds that are actually placed in the map frame.
        size_t total = 0U;
        bool with_cov = true;
        for (const auto& entry : this->clouds_) {
            if (entry.first >= this->submaps_.size()) {
                continue;
            }
            const auto& record = this->submaps_[entry.first];
            if (!record.finalized || !record.has_T_map) {
                continue;
            }
            total += entry.second.size();
            with_cov = with_cov && entry.second.has_cov();
        }
        if (total == 0U) {
            result.resize_points(0);
            result.resize_covs(0);
            return false;
        }

        PointCloudShared assembled(this->queue_);
        PointCloudShared* target = voxel_size > 0.0f ? &assembled : &result;

        target->resize_points(total);
        if (with_cov) {
            target->resize_covs(total);
        } else {
            // Drop stale covariances from a previous call on the same output cloud.
            target->resize_covs(0);
        }

        size_t offset = 0U;
        for (const auto& entry : this->clouds_) {
            if (entry.first >= this->submaps_.size()) {
                continue;
            }
            const auto& record = this->submaps_[entry.first];
            if (!record.finalized || !record.has_T_map) {
                continue;
            }
            offset = this->append_transformed(entry.second, record.T_map_S, *target, offset);
        }

        target->resize_points(offset);
        if (with_cov) {
            target->resize_covs(offset);
        }
        if (offset == 0U) {
            result.resize_points(0);
            result.resize_covs(0);
            return false;
        }

        if (voxel_size > 0.0f) {
            algorithms::filter::VoxelGrid grid(this->queue_, voxel_size);
            grid.downsampling(assembled, result);
        }
        return true;
    }

    const std::vector<SubmapRecord>& submaps() const { return this->submaps_; }

    std::optional<Eigen::Isometry3f> map_to_odom() const {
        if (this->active_map_ == nullptr) {
            return std::nullopt;
        }
        const auto& active = this->submaps_[this->active_id_];
        if (!active.has_T_map) {
            return std::nullopt;
        }
        return active.T_map_S * active.T_odom_S.inverse();
    }
    const std::vector<MappingEdge>& edges() const { return this->edges_; }
    const GlobalMappingParams& params() const { return this->params_; }

    const auto& get_current_processing_time() const { return this->current_processing_time_; }
    const auto& get_total_processing_times() const { return this->total_processing_times_; }

    /// @brief Number of submaps that can be placed in the map frame.
    size_t finalized_submap_count() const {
        size_t count = 0U;
        for (const auto& record : this->submaps_) {
            if (record.finalized && record.has_T_map) {
                ++count;
            }
        }
        return count;
    }

    /// @brief Storage diagnostics of the working maps.
    struct StorageSnapshot {
        size_t active_voxels = 0U;
        size_t active_capacity = 0U;
        size_t old_voxels = 0U;
        size_t old_capacity = 0U;
        uint64_t rehash_failures = 0U;
        uint64_t insertion_failures = 0U;
    };

    /// @brief Read a consistent snapshot of the storage diagnostics.
    StorageSnapshot storage_snapshot() const {
        StorageSnapshot snapshot;
        if (this->active_map_ != nullptr) {
            const auto stats = this->active_map_->storage_stats();
            snapshot.active_voxels = stats.num_voxels;
            snapshot.active_capacity = stats.capacity;
            snapshot.rehash_failures += stats.rehash_failure_count;
            snapshot.insertion_failures += stats.insertion_failure_count;
        }
        if (this->old_map_ != nullptr) {
            const auto stats = this->old_map_->storage_stats();
            snapshot.old_voxels = stats.num_voxels;
            snapshot.old_capacity = stats.capacity;
            snapshot.rehash_failures += stats.rehash_failure_count;
            snapshot.insertion_failures += stats.insertion_failure_count;
        }
        return snapshot;
    }

private:
    void validate_params() const {
        // registration_voxel_size is first used when a submap is finalized, so reject it at construction.
        if (!(this->params_.registration_voxel_size > 0.0f)) {
            throw std::invalid_argument("GlobalMappingParams::registration_voxel_size must be positive");
        }
        if (!(this->params_.submap_restart_load_factor > 0.0f) || this->params_.submap_restart_load_factor >= 1.0f) {
            throw std::invalid_argument("GlobalMappingParams::submap_restart_load_factor must be in (0, 1)");
        }
        if (this->params_.covariance_neighbor_num < 4U) {
            throw std::invalid_argument("GlobalMappingParams::covariance_neighbor_num must be at least 4");
        }
    }

    void create_map(std::unique_ptr<algorithms::mapping::OccupancyGridMap>& map) {
        map = std::make_unique<algorithms::mapping::OccupancyGridMap>(this->queue_, this->params_.voxel_size,
                                                                      this->params_.initial_capacity);
        map->set_free_space_updates_enabled(this->params_.free_space_updates_enabled);
        map->set_voxel_pruning_enabled(this->params_.voxel_pruning_enabled);
    }

    /// @brief Drop points with non-finite coordinates before hashing and covariance estimation.
    void filter_invalid_points(PointCloudShared& cloud) const {
        const size_t N = cloud.size();
        if (N == 0U) {
            return;
        }

        const bool has_rgb = cloud.has_rgb();
        const bool has_intensity = cloud.has_intensity();

        this->queue_.set_accessed_by_host(cloud.points_ptr(), N);
        if (has_rgb) {
            this->queue_.set_accessed_by_host(cloud.rgb_ptr(), N);
        }
        if (has_intensity) {
            this->queue_.set_accessed_by_host(cloud.intensities_ptr(), N);
        }

        size_t write = 0U;
        for (size_t i = 0; i < N; ++i) {
            const PointType& point = (*cloud.points)[i];
            if (!std::isfinite(point.x()) || !std::isfinite(point.y()) || !std::isfinite(point.z())) {
                continue;
            }
            (*cloud.points)[write] = point;
            if (has_rgb) {
                (*cloud.rgb)[write] = (*cloud.rgb)[i];
            }
            if (has_intensity) {
                (*cloud.intensities)[write] = (*cloud.intensities)[i];
            }
            ++write;
        }

        this->queue_.clear_accessed_by_host(cloud.points_ptr(), N);
        if (has_rgb) {
            this->queue_.clear_accessed_by_host(cloud.rgb_ptr(), N);
        }
        if (has_intensity) {
            this->queue_.clear_accessed_by_host(cloud.intensities_ptr(), N);
        }

        cloud.resize_points(write);
        if (has_rgb) {
            cloud.resize_rgb(write);
        }
        if (has_intensity) {
            cloud.resize_intensities(write);
        }
    }

    void estimate_covariances(PointCloudShared& cloud) const {
        const size_t N = cloud.size();
        if (N == 0U) {
            return;
        }
        const size_t k = std::min(this->params_.covariance_neighbor_num, N);
        if (k < 4U) {
            return;
        }

        cloud.resize_covs(N);
        auto tree = algorithms::knn::KDTree::build(this->queue_, cloud);
        algorithms::covariance::estimate_async(*tree, cloud, k).wait_and_throw();
    }

    void start_first_submap(const PointCloudShared& scan_cloud, const Eigen::Isometry3f& T_odom_lidar,
                            const uint64_t sequence, const double stamp) {
        SubmapRecord record;
        record.id = 0U;
        record.T_odom_S = T_odom_lidar;
        record.T_map_S = T_odom_lidar;
        record.has_T_map = true;
        record.first_sequence = sequence;
        record.last_sequence = sequence;
        record.first_stamp = stamp;
        record.last_stamp = stamp;
        this->submaps_.push_back(record);

        this->active_map_ = this->map_a_.get();
        this->active_id_ = 0U;
        this->active_map_->clear_preserving_capacity();
        this->active_map_->add_point_cloud(scan_cloud, Eigen::Isometry3f::Identity());
    }

    void insert_into_active(const PointCloudShared& scan_cloud, const Eigen::Isometry3f& T_odom_lidar,
                            const uint64_t sequence, const double stamp) {
        const Eigen::Isometry3f T_S_L = this->submaps_[this->active_id_].T_odom_S.inverse() * T_odom_lidar;
        this->active_map_->add_point_cloud(scan_cloud, T_S_L);

        auto& record = this->submaps_[this->active_id_];
        record.last_sequence = sequence;
        record.last_stamp = stamp;
    }

    void insert_into_old(const PointCloudShared& scan_cloud, const Eigen::Isometry3f& T_odom_lidar,
                         const uint64_t sequence, const double stamp) {
        const Eigen::Isometry3f T_S_L = this->submaps_[this->old_id_].T_odom_S.inverse() * T_odom_lidar;
        this->old_map_->add_point_cloud(scan_cloud, T_S_L);

        auto& record = this->submaps_[this->old_id_];
        record.last_sequence = sequence;
        record.last_stamp = stamp;
    }

    void maybe_start_next_submap(const PointCloudShared& scan_cloud, const Eigen::Isometry3f& T_odom_lidar,
                                 const uint64_t sequence, const double stamp) {
        if (this->overlap_frames_left_ > 0U || this->standby_map_ == nullptr) {
            return;
        }

        const auto stats = this->active_map_->storage_stats();
        if (stats.load_factor < this->params_.submap_restart_load_factor) {
            return;
        }

        // The starting scan is inserted into both maps so that the overlap is guaranteed.
        this->old_map_ = this->active_map_;
        this->old_id_ = this->active_id_;

        this->active_map_ = this->standby_map_;
        this->active_map_->clear_preserving_capacity();
        this->standby_map_ = nullptr;

        const auto& previous = this->submaps_[this->old_id_];
        SubmapRecord record;
        record.id = this->submaps_.size();
        record.T_odom_S = T_odom_lidar;
        record.first_sequence = sequence;
        record.last_sequence = sequence;
        record.first_stamp = stamp;
        record.last_stamp = stamp;
        if (previous.has_T_map) {
            // Provisional placement from the frontend relative pose; replaced when GICP succeeds.
            record.T_map_S = previous.T_map_S * (previous.T_odom_S.inverse() * T_odom_lidar);
            record.has_T_map = true;
        }
        this->submaps_.push_back(record);

        this->active_id_ = record.id;
        this->active_map_->add_point_cloud(scan_cloud, Eigen::Isometry3f::Identity());
        this->overlap_frames_left_ = this->params_.overlap_frames;

        if (this->overlap_frames_left_ == 0U) {
            this->finalize_old_submap();
        }
    }

    void finalize_old_submap() {
        this->finalize_record(this->old_id_, this->old_map_, this->active_id_, this->active_map_, true);

        this->old_map_->clear_preserving_capacity();
        this->standby_map_ = this->old_map_;
        this->old_map_ = nullptr;
    }

    void finalize_active_submap() {
        this->finalize_record(this->active_id_, this->active_map_, this->active_id_, this->active_map_, false);
        this->active_map_ = nullptr;
    }

    void finalize_record(const size_t id, algorithms::mapping::OccupancyGridMap* map, const size_t neighbor_id,
                         algorithms::mapping::OccupancyGridMap* neighbor_map, const bool connect) {
        if (id >= this->submaps_.size()) {
            return;
        }
        auto& record = this->submaps_[id];
        record.finalized = true;

        PointCloudShared cloud(this->queue_);
        map->extract_all_points(cloud);
        record.num_points = cloud.size();
        this->clouds_.emplace_back(id, cloud);

        if (connect && neighbor_id != id && record.has_T_map) {
            const auto edge = this->estimate_adjacent_edge(id, neighbor_id, cloud, neighbor_map);
            this->edges_.push_back(edge);

            auto& neighbor = this->submaps_[neighbor_id];
            neighbor.T_map_S = record.T_map_S * edge.Z;
            neighbor.has_T_map = true;
        }

        this->save_submap(record, cloud);
    }

    MappingEdge estimate_adjacent_edge(const size_t from_id, const size_t to_id, const PointCloudShared& from_cloud,
                                       algorithms::mapping::OccupancyGridMap* to_map) {
        MappingEdge edge;
        edge.from = from_id;
        edge.to = to_id;

        const Eigen::Isometry3f odom_relative =
            this->submaps_[from_id].T_odom_S.inverse() * this->submaps_[to_id].T_odom_S;
        edge.Z = odom_relative;

        if (to_map == nullptr || from_cloud.size() < 4U) {
            return edge;
        }

        PointCloudShared to_cloud(this->queue_);
        to_map->extract_all_points(to_cloud);
        if (to_cloud.size() < 4U) {
            return edge;
        }

        // Lightweight clouds keep adjacent registration bounded and suppress density differences.
        algorithms::filter::VoxelGrid grid(this->queue_, this->params_.registration_voxel_size);
        PointCloudShared source(this->queue_);
        PointCloudShared target(this->queue_);
        grid.downsampling(from_cloud, source);
        grid.downsampling(to_cloud, target);
        if (source.size() < 4U || target.size() < 4U) {
            return edge;
        }
        // The registration solver requires covariances on both clouds.
        if (!source.has_cov() || !target.has_cov()) {
            return edge;
        }

        auto target_tree = algorithms::knn::KDTree::build(this->queue_, target);

        algorithms::registration::Registration registration(this->queue_);
        algorithms::registration::RegistrationResult result;
        // align() returns T_target_source, so the initial guess must map from the source frame to the target frame.
        const Eigen::Isometry3f guess = odom_relative.inverse();
        try {
            result = registration.align(source, target, *target_tree, guess.matrix());
        } catch (const std::exception&) {
            // Keep the chain connected through the frontend relative pose.
            return edge;
        }

        edge.inlier_ratio =
            source.size() > 0U ? static_cast<float>(result.inlier) / static_cast<float>(source.size()) : 0.0f;
        edge.error = result.error;

        const Eigen::Isometry3f measured = result.T;  // T_target_source
        const Eigen::Isometry3f delta = odom_relative * measured;
        edge.translation_change = delta.translation().norm();
        constexpr float kRadToDeg = 57.29577951308232f;
        edge.rotation_change_deg = Eigen::AngleAxisf(delta.rotation()).angle() * kRadToDeg;

        edge.verified = result.converged && edge.inlier_ratio >= this->params_.registration_inlier_ratio_threshold &&
                        edge.translation_change <= this->params_.registration_max_translation_change &&
                        edge.rotation_change_deg <= this->params_.registration_max_rotation_change_deg;
        edge.kind = edge.verified ? MappingEdge::Kind::GICP : MappingEdge::Kind::OdomFallback;
        if (edge.verified) {
            // The chain uses T_from_to, while align() measured T_to_from.
            edge.Z = measured.inverse();
        }
        return edge;
    }

    void save_submap(const SubmapRecord& record, const PointCloudShared& cloud) {
        if (this->params_.output_directory.empty()) {
            return;
        }

        // A persistence failure must not abort the submap state machine or escape a destructor.
        try {
            std::error_code ec;
            std::filesystem::create_directories(this->params_.output_directory, ec);
            if (ec) {
                return;
            }

            std::ostringstream base;
            base << this->params_.output_directory << "/submap_" << std::setw(6) << std::setfill('0') << record.id;

            const std::string pcd_path = base.str() + ".pcd";
            PointCloudWriter::writePCD(pcd_path, cloud, true);

            std::ofstream json(base.str() + ".json");
            if (!json) {
                return;
            }
            const auto T_odom = record.T_odom_S.matrix();
            const auto T_map = record.T_map_S.matrix();
            json << std::fixed << std::setprecision(9);
            json << "{\n";
            json << "  \"submap_id\": " << record.id << ",\n";
            json << "  \"finalized\": " << (record.finalized ? "true" : "false") << ",\n";
            json << "  \"has_T_map\": " << (record.has_T_map ? "true" : "false") << ",\n";
            json << "  \"first_sequence\": " << record.first_sequence << ",\n";
            json << "  \"last_sequence\": " << record.last_sequence << ",\n";
            json << "  \"first_stamp\": " << record.first_stamp << ",\n";
            json << "  \"last_stamp\": " << record.last_stamp << ",\n";
            json << "  \"num_points\": " << record.num_points << ",\n";
            this->write_matrix(json, "T_odom_S", T_odom);
            this->write_matrix(json, "T_map_S", T_map);
            json << "  \"edges\": [";
            bool first_edge = true;
            for (const auto& edge : this->edges_) {
                if (edge.from != record.id && edge.to != record.id) {
                    continue;
                }
                if (!first_edge) {
                    json << ",";
                }
                first_edge = false;
                json << "\n    {\"from\": " << edge.from << ", \"to\": " << edge.to << ", \"kind\": \""
                     << (edge.kind == MappingEdge::Kind::GICP ? "gicp" : "odom_fallback") << "\""
                     << ", \"verified\": " << (edge.verified ? "true" : "false")
                     << ", \"inlier_ratio\": " << edge.inlier_ratio
                     << ", \"translation_change\": " << edge.translation_change
                     << ", \"rotation_change_deg\": " << edge.rotation_change_deg << ", \"error\": " << edge.error
                     << ", \"Z\": ";
                this->write_matrix_value(json, edge.Z.matrix());
                json << "}";
            }
            json << "\n  ]\n}\n";
        } catch (const std::exception&) {
            // Persistence is best-effort; the submap state machine must keep running.
        }
    }

    void write_matrix(std::ofstream& stream, const char* name, const Eigen::Matrix4f& matrix) const {
        stream << "  \"" << name << "\": ";
        this->write_matrix_value(stream, matrix);
        stream << ",\n";
    }

    static void write_matrix_value(std::ostream& stream, const Eigen::Matrix4f& matrix) {
        stream << "[";
        for (int row = 0; row < 4; ++row) {
            if (row > 0) {
                stream << ", ";
            }
            stream << "[";
            for (int col = 0; col < 4; ++col) {
                if (col > 0) {
                    stream << ", ";
                }
                stream << matrix(row, col);
            }
            stream << "]";
        }
        stream << "]";
    }

    size_t append_transformed(const PointCloudShared& cloud, const Eigen::Isometry3f& T_map_S, PointCloudShared& result,
                              const size_t offset) const {
        const size_t N = cloud.size();
        if (N == 0U || offset + N > result.size()) {
            return offset;
        }

        const Eigen::Matrix3f rotation = T_map_S.linear();
        const Eigen::Vector3f translation = T_map_S.translation();

        this->queue_.set_accessed_by_host(cloud.points_ptr(), N);
        for (size_t i = 0; i < N; ++i) {
            const PointType& point = (*cloud.points)[i];
            PointType transformed;
            transformed.head<3>() = rotation * point.head<3>() + translation;
            transformed.w() = point.w();
            (*result.points)[offset + i] = transformed;
        }
        this->queue_.clear_accessed_by_host(cloud.points_ptr(), N);

        if (cloud.has_cov() && result.has_cov()) {
            this->queue_.set_accessed_by_host(cloud.covs_ptr(), N);
            for (size_t i = 0; i < N; ++i) {
                const Covariance& covariance = (*cloud.covs)[i];
                Covariance rotated = Covariance::Zero();
                rotated.block<3, 3>(0, 0) = rotation * covariance.block<3, 3>(0, 0) * rotation.transpose();
                (*result.covs)[offset + i] = rotated;
            }
            this->queue_.clear_accessed_by_host(cloud.covs_ptr(), N);
        }
        return offset + N;
    }

    sycl_utils::DeviceQueue queue_;
    GlobalMappingParams params_;

    std::unique_ptr<algorithms::mapping::OccupancyGridMap> map_a_;
    std::unique_ptr<algorithms::mapping::OccupancyGridMap> map_b_;

    algorithms::mapping::OccupancyGridMap* active_map_ = nullptr;
    algorithms::mapping::OccupancyGridMap* old_map_ = nullptr;
    algorithms::mapping::OccupancyGridMap* standby_map_ = nullptr;

    size_t active_id_ = 0U;
    size_t old_id_ = 0U;
    size_t overlap_frames_left_ = 0U;

    std::vector<SubmapRecord> submaps_;
    std::vector<MappingEdge> edges_;
    std::deque<std::pair<size_t, PointCloudShared>> clouds_;

    enum class ProcessName {
        filter_invalid_points = 0,
        compute_covariances,
        insert_scan,
        update_submap,
        finalize_submap,
    };
    const std::map<ProcessName, std::string> pn_map_ = {
        {ProcessName::filter_invalid_points, "1. filter invalid points"},
        {ProcessName::compute_covariances, "2. compute covariances"},
        {ProcessName::insert_scan, "3. insert scan"},
        {ProcessName::update_submap, "4. update submap"},
        {ProcessName::finalize_submap, "5. finalize submap"},
    };

    std::map<std::string, double> current_processing_time_;
    std::map<std::string, std::vector<double>> total_processing_times_;

    void clear_current_processing_time() {
        this->current_processing_time_.clear();
        for (const auto& item : this->pn_map_) {
            // The finalize stage completes only in flush(), so it is not part of a scan.
            if (item.first == ProcessName::finalize_submap) {
                continue;
            }
            this->current_processing_time_[item.second] = 0.0;
        }
    }
    void add_delta_time(const ProcessName name, const double dt) {
        const auto& label = this->pn_map_.at(name);
        this->total_processing_times_[label].push_back(dt);
        this->current_processing_time_[label] = dt;
    }
};

}  // namespace pipeline
}  // namespace sycl_points
