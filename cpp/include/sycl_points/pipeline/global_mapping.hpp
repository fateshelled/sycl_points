#pragma once

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstdint>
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
#include "sycl_points/algorithms/filter/preprocess_filter.hpp"
#include "sycl_points/algorithms/filter/voxel_downsampling.hpp"
#include "sycl_points/algorithms/graph/pose_graph_solver.hpp"
#include "sycl_points/algorithms/knn/kdtree.hpp"
#include "sycl_points/algorithms/mapping/occupancy_grid_map.hpp"
#include "sycl_points/algorithms/registration/pipeline/robust.hpp"
#include "sycl_points/algorithms/registration/registration.hpp"
#include "sycl_points/io/point_cloud_writer.hpp"
#include "sycl_points/io/submap_writer.hpp"
#include "sycl_points/pipeline/loop_closure.hpp"
#include "sycl_points/points/point_cloud.hpp"
#include "sycl_points/utils/eigen_utils.hpp"
#include "sycl_points/utils/time_utils.hpp"

namespace sycl_points {
namespace pipeline {

/// @brief Reason that triggered starting a new submap.
enum class SubmapRestartReason {
    NONE = 0,
    CAPACITY,
    DISTANCE,
    ROTATION,
};

inline const char* to_string(const SubmapRestartReason reason) {
    switch (reason) {
        case SubmapRestartReason::NONE:
            return "none";
        case SubmapRestartReason::CAPACITY:
            return "capacity";
        case SubmapRestartReason::DISTANCE:
            return "distance";
        case SubmapRestartReason::ROTATION:
            return "rotation";
    }
    return "none";
}

/// @brief Optional per-scan gravity-up observation in the LiDAR frame.
struct GravityObservation {
    Eigen::Vector3f gravity_up_lidar = Eigen::Vector3f::Zero();
    float sigma_rad = 0.0f;  // angular std-dev [rad] (> 0)
};

/// @brief Parameters of the global mapping backend.
struct GlobalMappingParams {
    /// @brief Voxel size of the stored submaps in meters.
    float voxel_size = 0.1f;
    /// @brief Initial hash table capacity of each working map.
    size_t initial_capacity = 1920001U;
    /// @brief Enable free-space ray updates in the stored submaps.
    bool free_space_updates_enabled = true;
    /// @brief When true, free-space raycasting only decrements already-hit voxels without inserting empty cells.
    bool free_space_existing_only = false;
    /// @brief Enable frame-age based voxel pruning. Disabled for stored submaps.
    bool voxel_pruning_enabled = false;
    /// @brief Stored voxel count (occupied and free-space) of the current submap that starts the next one (fallback).
    size_t submap_restart_load_capacity = 960000U;
    /// @brief Ratio multiplied by the EMA-smoothed scan range (p75) to set the adaptive restart distance
    ///        (`<= 0` disables adaptive distance restart).
    float submap_restart_range_ratio = 0.5f;
    /// @brief Lower clamp [m] for the adaptive distance restart threshold.
    float submap_restart_min_distance = 3.0f;
    /// @brief Upper clamp [m] for the adaptive distance restart threshold.
    float submap_restart_max_distance = 25.0f;
    /// @brief Cumulative rotation [deg] within the active submap that starts the next one (`<= 0` disables).
    float submap_restart_max_rotation_deg = 90.0f;
    /// @brief Number of scans inserted into both the old and the new submap.
    size_t overlap_frames = 10U;
    /// @brief Voxel size used to build the lightweight clouds for submap registration.
    ///        Downsampling is skipped when <= voxel_size (submap clouds are used directly).
    float registration_voxel_size = 0.2f;
    /// @brief Number of neighbors used to estimate per-point covariances.
    size_t covariance_neighbor_num = 10U;
    /// @brief Minimum inlier ratio of an accepted adjacent registration.
    float registration_inlier_ratio_threshold = 0.7f;
    /// @brief Maximum translation change from the frontend relative pose in meters.
    float registration_max_translation_change = 0.5f;
    /// @brief Maximum rotation change from the frontend relative pose in degrees.
    float registration_max_rotation_change_deg = 2.0f;
    /// @brief Maximum submap index gap for adjacent GICP edges (1 preserves 1-hop chain behavior).
    size_t adjacent_max_gap = 1U;
    /// @brief Maximum translation distance [m] between k-hop (k >= 2) submaps (<= 0 disables distance filtering).
    float adjacent_max_distance = 0.0f;
    /// @brief Minimum inlier ratio of an accepted loop-closure registration.
    float loop_inlier_ratio_threshold = 0.5f;
    /// @brief Maximum translation change from the initial loop guess in meters.
    float loop_max_translation_change = 5.0f;
    /// @brief Maximum rotation change from the initial loop guess in degrees.
    float loop_max_rotation_change_deg = 20.0f;
    /// @brief Shared GICP registration parameters used for both adjacent submap alignment and loop verification.
    algorithms::registration::RegistrationParams registration;
    /// @brief Robust-scale annealing schedule used around shared submap/loop GICP.
    algorithms::registration::RegistrationRobustScheduleParams registration_robust_schedule;
    /// @brief Fallback rotation sigma [rad] when GICP registration fails or cannot provide a Hessian.
    float odom_fallback_sigma_rotation = 0.05f;
    /// @brief Fallback translation sigma [m] when GICP registration fails or cannot provide a Hessian.
    float odom_fallback_sigma_translation = 0.1f;
    /// @brief Scale multiplier applied to the GICP Hessian when forming edge information matrices.
    float gicp_information_scale = 1.0f;
    /// @brief Sparse pose-graph optimizer parameters.
    algorithms::graph::PoseGraphSolverParams graph_solver;
    /// @brief Per-submap unary roll/pitch gravity-direction prior applied when observations are provided (e.g. LIO).
    struct GravityPrior {
        bool enable = true;
        float sigma_rad = 0.03f;        // [rad] floor angular std-dev combined with accumulated scan sigma
        float huber_delta_rad = 0.05f;  // [rad] Huber threshold (<= 0 disables)
        size_t min_observations = 1U;   // min valid gravity scans per submap to attach a prior
    };
    GravityPrior gravity_prior;
    /// @brief Asynchronous Branch-and-Bound loop closure parameters.
    LoopClosureParams loop_closure;
    /// @brief L-infinity box filter applied to incoming scans in the LiDAR frame.
    struct BoxFilter {
        bool enable = true;
        float min = 0.4f;
        float max = 100.0f;
    };
    BoxFilter scan_box_filter;
    /// @brief Directory for saved submaps. Empty disables persistence.
    std::string output_directory;
    bool async_submap_pcd = false;
    bool retain_processing_history = true;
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
    float travel_distance = 0.0f;
    float rotation_deg = 0.0f;
    float scene_range = 0.0f;
    float restart_distance_threshold = 0.0f;
    SubmapRestartReason restart_reason = SubmapRestartReason::NONE;
    /// @brief Finalized submap point cloud in the submap local frame. Null until finalized.
    PointCloudShared::ConstPtr cloud = nullptr;
    /// @brief Lazily prepared cloud used for registration (aliases `cloud` when registration_voxel_size <= voxel_size).
    PointCloudShared::ConstPtr registration_cloud = nullptr;
    /// @brief Lazily built KDTree over `registration_cloud` for repeated registration as a target.
    std::shared_ptr<const algorithms::knn::KDTree> registration_kdtree = nullptr;
    /// @brief Precision-weighted sum of gravity-up unit vectors in the submap local frame.
    Eigen::Vector3d gravity_up_weighted_sum = Eigen::Vector3d::Zero();
    double gravity_weight_sum = 0.0;
    size_t gravity_observation_count = 0U;

    bool has_gravity_prior(const size_t min_observations = 1U) const {
        return this->gravity_observation_count >= min_observations && this->gravity_weight_sum > 0.0 &&
               this->gravity_up_weighted_sum.allFinite() && this->gravity_up_weighted_sum.norm() > 1e-6;
    }

    Eigen::Vector3d gravity_up_local() const { return this->gravity_up_weighted_sum.normalized(); }
};

/// @brief Measurement connecting two submaps.
struct MappingEdge {
    enum class Kind { GICP, OdomFallback, LoopGICP };

    size_t from = 0U;
    size_t to = 0U;
    Kind kind = Kind::OdomFallback;
    bool verified = false;
    Eigen::Isometry3f Z = Eigen::Isometry3f::Identity();
    Eigen::Matrix<double, 6, 6> information = Eigen::Matrix<double, 6, 6>::Identity();
    bool has_gicp_information = false;
    float inlier_ratio = 0.0f;
    float translation_change = 0.0f;
    float rotation_change_deg = 0.0f;
    float error = 0.0f;

    bool is_loop() const { return this->kind == Kind::LoopGICP; }

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

/// @brief Builds segment submaps from accepted frontend scans and connects adjacent submaps.
/// @note The class is intended to be driven from a single processing thread.
class GlobalMapping {
public:
    GlobalMapping(const sycl_utils::DeviceQueue& queue, const GlobalMappingParams& params = GlobalMappingParams(),
                  std::optional<sycl_utils::DeviceQueue> loop_queue = std::nullopt)
        : queue_(queue),
          params_(params),
          scan_cloud_(queue),
          extract_scratch_cloud_(queue),
          registration_target_cloud_(queue),
          assembled_map_cloud_(queue),
          registration_voxel_grid_(queue,
                                   params.registration_voxel_size > 0.0f ? params.registration_voxel_size : 1.0f),
          map_voxel_grid_(queue, params.voxel_size > 0.0f ? params.voxel_size : 1.0f),
          registration_(std::make_shared<algorithms::registration::Registration>(queue, params.registration)),
          robust_aligner_(registration_, make_registration_pipeline_params(params)) {
        this->validate_params();
        this->create_map(this->map_a_);
        this->create_map(this->map_b_);
        this->standby_map_ = this->map_b_.get();
        if (this->params_.loop_closure.enable) {
            const sycl_utils::DeviceQueue worker_queue =
                loop_queue.has_value()
                    ? *loop_queue
                    : sycl_utils::DeviceQueue(this->queue_.get_context(), this->queue_.get_device());
            this->loop_worker_ = std::make_unique<LoopClosureWorker>(
                worker_queue, this->params_.loop_closure, this->loop_verification_params());
        }
    }

    ~GlobalMapping() {
        if (this->loop_worker_) {
            this->loop_worker_->finish(true);
        }
    }

    /// @brief Insert one accepted scan.
    /// @param cloud Point cloud in the LiDAR frame. Covariances are estimated internally.
    /// @param T_odom_lidar LiDAR pose in the frontend odom frame at the scan reference time.
    /// @param sequence Frontend mapping scan sequence number.
    /// @param stamp Scan reference time in seconds.
    void add_scan(const PointCloudShared& cloud, const Eigen::Isometry3f& T_odom_lidar, const uint64_t sequence,
                  const double stamp, const std::optional<GravityObservation>& gravity = std::nullopt) {
        if (!cloud.points || cloud.points->empty()) {
            this->clear_current_processing_time();
            return;
        }
        this->copy_cloud(cloud, this->scan_cloud_);
        this->add_scan_in_place(this->scan_cloud_, T_odom_lidar, sequence, stamp, gravity);
    }

    void add_scan_in_place(PointCloudShared& scan, const Eigen::Isometry3f& T_odom_lidar, const uint64_t sequence,
                           const double stamp, const std::optional<GravityObservation>& gravity = std::nullopt) {
        this->clear_current_processing_time();
        if (!scan.points || scan.points->empty()) {
            return;
        }
        if (!scan.queue.ptr || scan.queue.ptr->get_context() != this->queue_.ptr->get_context()) {
            throw std::invalid_argument("In-place mapping requires a scan in the mapping context");
        }
        {
            double dt_preprocess = 0.0;
            time_utils::measure_execution([&]() { this->preprocess_scan(scan); }, dt_preprocess);
            this->add_delta_time(ProcessName::preprocessing, dt_preprocess);
        }
        if (scan.size() == 0U) {
            return;
        }
        {
            double dt_covariance = 0.0;
            time_utils::measure_execution([&]() { this->estimate_covariances(scan); }, dt_covariance);
            this->add_delta_time(ProcessName::compute_covariances, dt_covariance);
        }

        if (this->active_map_ == nullptr) {
            double dt_start = 0.0;
            time_utils::measure_execution(
                [&]() { this->start_first_submap(scan, T_odom_lidar, sequence, stamp, gravity); }, dt_start);
            this->add_delta_time(ProcessName::insert_scan, dt_start);
            return;
        }

        double dt_insert = 0.0;
        time_utils::measure_execution(
            [&]() { this->insert_into_active(scan, T_odom_lidar, sequence, stamp, gravity); }, dt_insert);

        if (this->overlap_frames_left_ > 0U) {
            time_utils::measure_execution(
                [&]() { this->insert_into_old(scan, T_odom_lidar, sequence, stamp, gravity); }, dt_insert);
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
                [&]() { this->maybe_start_next_submap(scan, T_odom_lidar, sequence, stamp, gravity); }, dt_update);
            this->add_delta_time(ProcessName::update_submap, dt_update);
        }

        if (this->has_pending_loop_closures()) {
            this->apply_pending_loop_closures(true);
        }
    }

    /// @brief Finalize the submaps that are still in progress and optimize the pose graph.
    /// @param wait_for_loop_closure When true, block until every queued loop-closure query has been processed and
    ///        apply the results before the final optimization. This can take up to
    ///        `max_pending_queries * max_candidates_per_submap * bnb.timeout` (plus GICP time). When false (default),
    ///        queued queries are cancelled, an in-flight search is interrupted, and only detections that are already
    ///        complete are applied.
    /// @note After this call the object must not be reused.
    void flush(const bool wait_for_loop_closure = false) {
        this->current_processing_time_.clear();

        double dt_finalize = 0.0;
        if (this->overlap_frames_left_ > 0U) {
            this->overlap_frames_left_ = 0U;
            time_utils::measure_execution([&]() { this->finalize_old_submap(); }, dt_finalize);
        }
        if (this->active_map_ != nullptr) {
            time_utils::measure_execution([&]() { this->finalize_active_submap(); }, dt_finalize);
        }
        this->add_delta_time(ProcessName::finalize_submap, dt_finalize);

        if (this->loop_worker_) {
            this->loop_worker_->finish(!wait_for_loop_closure);
            this->apply_pending_loop_closures(false);
        }

        this->submap_writer_.finish();
        this->optimize_pose_graph();

        if (this->metadata_dirty_ && !this->params_.output_directory.empty()) {
            for (const auto& record : this->submaps_) {
                if (record.finalized) {
                    this->save_submap_metadata(record);
                }
            }
            this->metadata_dirty_ = false;
        }
    }

    /// @brief Assemble the finalized submaps into one point cloud in the map frame.
    /// @param result Output point cloud. Covariances are included when the submaps have them.
    /// @param voxel_size If positive, the assembled cloud is downsampled before output.
    /// @return true when at least one finalized submap contributed points.
    bool build_map_cloud(PointCloudShared& result, const float voxel_size = 0.0f) const {
        // Count only the submap clouds that are actually placed in the map frame.
        size_t total = 0U;
        bool with_cov = true;
        for (const auto& record : this->submaps_) {
            if (!record.finalized || !record.has_T_map || !record.cloud) {
                continue;
            }
            total += record.cloud->size();
            with_cov = with_cov && record.cloud->has_cov();
        }
        if (total == 0U) {
            result.resize_points(0);
            result.resize_covs(0);
            return false;
        }

        PointCloudShared* target = voxel_size > 0.0f ? &this->assembled_map_cloud_ : &result;

        target->resize_points(total);
        if (with_cov) {
            target->resize_covs(total);
        } else {
            // Drop stale covariances from a previous call on the same output cloud.
            target->resize_covs(0);
        }

        size_t offset = 0U;
        for (const auto& record : this->submaps_) {
            if (!record.finalized || !record.has_T_map || !record.cloud) {
                continue;
            }
            offset = this->append_transformed(*record.cloud, record.T_map_S, *target, offset);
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
            this->map_voxel_grid_.set_voxel_size(voxel_size);
            this->map_voxel_grid_.downsampling(this->assembled_map_cloud_, result);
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
    uint64_t graph_revision() const { return this->graph_revision_; }
    const algorithms::graph::PoseGraphSolverResult& last_optimization_result() const {
        return this->last_optimization_result_;
    }

    /// @brief Add a pre-computed non-adjacent (loop) edge between finalized submaps and optionally
    ///        solve the pose graph.
    /// @note Both endpoints must be finalized submaps with valid PSD, non-zero information matrices.
    ///       When `optimize_now` is true, optimization runs synchronously in the calling thread over
    ///       all submaps (cost grows with submap and edge count). Pass `optimize_now = false` to batch
    ///       multiple edges before calling `optimize_pose_graph()`.
    bool add_loop_edge(const size_t from_id, const size_t to_id, const Eigen::Isometry3f& Z_from_to,
                       const Eigen::Matrix<double, 6, 6>& information, const bool optimize_now = true) {
        if (from_id >= this->submaps_.size() || to_id >= this->submaps_.size() || from_id == to_id ||
            !this->submaps_[from_id].finalized || !this->submaps_[to_id].finalized ||
            !this->submaps_[from_id].has_T_map || !this->submaps_[to_id].has_T_map || !Z_from_to.matrix().allFinite()) {
            return false;
        }
        const auto sanitized_info = algorithms::graph::PoseGraphSolver::sanitize_information_matrix(information, true);
        if (!sanitized_info.has_value()) {
            return false;
        }

        MappingEdge edge;
        edge.from = from_id;
        edge.to = to_id;
        edge.kind = MappingEdge::Kind::LoopGICP;
        edge.verified = true;
        edge.Z = Z_from_to;
        edge.information = *sanitized_info;
        edge.has_gicp_information = true;
        this->edges_.push_back(edge);
        this->metadata_dirty_ = true;

        if (optimize_now) {
            this->optimize_pose_graph();
        }
        return true;
    }

    /// @brief Register two finalized submap clouds via GICP and add a loop edge if verified with a
    ///        valid GICP-derived information matrix.
    /// @note When `optimize_now` is true, optimization runs synchronously in the calling thread over
    ///       all submaps. Pass `optimize_now = false` to batch multiple loop additions.
    std::optional<MappingEdge> register_and_add_loop_edge(const size_t from_id, const size_t to_id,
                                                          const Eigen::Isometry3f& initial_Z_from_to,
                                                          const bool optimize_now = true) {
        if (from_id >= this->submaps_.size() || to_id >= this->submaps_.size() || from_id == to_id ||
            !this->submaps_[from_id].finalized || !this->submaps_[to_id].finalized ||
            !this->submaps_[from_id].has_T_map || !this->submaps_[to_id].has_T_map ||
            !initial_Z_from_to.matrix().allFinite()) {
            return std::nullopt;
        }

        const auto from_cloud = this->get_or_build_registration_cloud(this->submaps_[from_id]);
        const auto to_cloud = this->get_or_build_registration_cloud(this->submaps_[to_id]);
        if (!from_cloud || !to_cloud || from_cloud->size() < 4U || to_cloud->size() < 4U || !from_cloud->has_cov() ||
            !to_cloud->has_cov()) {
            return std::nullopt;
        }

        const auto target_tree = this->get_or_build_registration_kdtree(this->submaps_[to_id]);
        if (!target_tree) {
            return std::nullopt;
        }

        const MappingEdge edge = this->register_submap_pair(from_id, to_id, *from_cloud, *to_cloud, *target_tree,
                                                            initial_Z_from_to, MappingEdge::Kind::LoopGICP);
        if (!edge.verified || !edge.has_gicp_information) {
            return std::nullopt;
        }

        this->edges_.push_back(edge);
        this->metadata_dirty_ = true;
        if (optimize_now) {
            this->optimize_pose_graph();
        }
        return edge;
    }

    /// @brief Lock-free check indicating whether the background loop detector has pending detections.
    bool has_pending_loop_closures() const {
        return this->loop_worker_ && this->loop_worker_->has_pending_results();
    }

    /// @brief Check whether loop-closure submaps, pose updates, or queries are waiting to be processed.
    bool has_pending_loop_work() const {
        return this->loop_worker_ && this->loop_worker_->has_pending_work();
    }

    /// @brief Process pending loop-closure inputs and at most one queued loop query.
    bool process_next_loop_closure() {
        return this->loop_worker_ && this->loop_worker_->process_next();
    }

    /// @brief Request immediate cancellation of any in-flight loop-closure search.
    void request_cancel_loop_closure() {
        if (this->loop_worker_) {
            this->loop_worker_->request_cancel();
        }
    }

    /// @brief Check whether queued submap persistence jobs are waiting to be written.
    bool has_pending_submap_writes() const { return this->submap_writer_.has_pending(); }

    /// @brief Process at most one queued submap persistence job.
    bool process_next_submap_write() { return this->submap_writer_.process_next(); }

    /// @brief Lock-free check indicating whether per-candidate loop-closure attempts are ready to drain.
    bool has_pending_loop_attempts() const {
        return this->loop_worker_ && this->loop_worker_->has_pending_attempts();
    }

    /// @brief Drain diagnostic records of evaluated loop-closure candidates from the background worker.
    std::vector<LoopClosureAttempt> drain_loop_attempts() {
        if (!this->loop_worker_) {
            return {};
        }
        return this->loop_worker_->drain_attempts();
    }

    /// @brief Drain verified loop-closure detections from the background worker, add them as
    ///        `LoopGICP` edges, and optionally optimize the pose graph.
    std::vector<LoopClosureDetection> apply_pending_loop_closures(const bool optimize_now = true) {
        if (!this->loop_worker_) {
            return {};
        }
        std::vector<LoopClosureDetection> detections;
        std::vector<LoopClosureDetection> applied;
        double dt_apply = 0.0;
        time_utils::measure_execution(
            [&]() {
                detections = this->loop_worker_->drain_results();
                if (detections.empty()) {
                    return;
                }

                applied.reserve(detections.size());
                for (const auto& det : detections) {
                    if (det.from >= this->submaps_.size() || det.to >= this->submaps_.size() || det.from == det.to ||
                        !this->submaps_[det.from].finalized || !this->submaps_[det.to].finalized ||
                        !this->submaps_[det.from].has_T_map || !this->submaps_[det.to].has_T_map ||
                        !det.Z.matrix().allFinite()) {
                        continue;
                    }
                    const bool duplicate =
                        std::any_of(this->edges_.begin(), this->edges_.end(), [&](const MappingEdge& e) {
                            return e.is_loop() &&
                                   ((e.from == det.from && e.to == det.to) || (e.from == det.to && e.to == det.from));
                        });
                    if (duplicate) {
                        continue;
                    }
                    const auto sanitized_info =
                        algorithms::graph::PoseGraphSolver::sanitize_information_matrix(det.information, true);
                    if (!sanitized_info.has_value()) {
                        continue;
                    }

                    MappingEdge edge;
                    edge.from = det.from;
                    edge.to = det.to;
                    edge.kind = MappingEdge::Kind::LoopGICP;
                    edge.verified = true;
                    edge.Z = det.Z;
                    edge.information = *sanitized_info;
                    edge.has_gicp_information = true;
                    edge.inlier_ratio = det.inlier_ratio;
                    edge.translation_change = det.translation_change;
                    edge.rotation_change_deg = det.rotation_change_deg;
                    edge.error = det.error;
                    this->edges_.push_back(edge);
                    this->metadata_dirty_ = true;
                    ++this->applied_loops_;
                    applied.push_back(det);
                }
            },
            dt_apply);
        if (detections.empty()) {
            return {};
        }
        this->add_delta_time(ProcessName::apply_loop_closure, dt_apply);

        if (!applied.empty() && optimize_now) {
            this->optimize_pose_graph();
        }
        return applied;
    }

    /// @brief Read loop-closure statistics combined with the number of applied edges.
    LoopClosureStats loop_closure_stats() const {
        LoopClosureStats stats;
        if (this->loop_worker_) {
            stats = this->loop_worker_->stats();
        }
        stats.loops_applied = this->applied_loops_;
        return stats;
    }

    /// @brief Solve the submap pose graph synchronously in the current processing thread.
    /// @note Runtime scales with the total number of submaps and edges; call at loop closure or
    ///       flush() rather than per scan.
    algorithms::graph::PoseGraphSolverResult optimize_pose_graph() {
        algorithms::graph::PoseGraphSolverResult result;
        double dt_optimize = 0.0;
        time_utils::measure_execution(
            [&]() {
                if (this->submaps_.size() < 2U || this->edges_.empty()) {
                    result.status = algorithms::graph::PoseGraphSolverResult::Status::CONVERGED;
                    result.converged = true;
                    return;
                }

                std::vector<Eigen::Isometry3d> poses(this->submaps_.size(), Eigen::Isometry3d::Identity());
                for (size_t i = 0; i < this->submaps_.size(); ++i) {
                    if (!this->submaps_[i].has_T_map) {
                        result.status = algorithms::graph::PoseGraphSolverResult::Status::INVALID_INPUT;
                        return;
                    }
                    poses[i] = this->submaps_[i].T_map_S.cast<double>();
                    algorithms::graph::detail::normalize_isometry_d(poses[i]);
                }

                std::vector<algorithms::graph::PoseGraphEdge> graph_edges;
                graph_edges.reserve(this->edges_.size());
                std::vector<bool> node_has_edge(this->submaps_.size(), false);
                const bool robust_enabled =
                    this->params_.graph_solver.robust_loss != algorithms::graph::PoseGraphRobustLoss::NONE;
                for (const auto& edge : this->edges_) {
                    if (edge.from >= this->submaps_.size() || edge.to >= this->submaps_.size() ||
                        edge.from == edge.to) {
                        continue;
                    }
                    algorithms::graph::PoseGraphEdge ge;
                    ge.from = edge.from;
                    ge.to = edge.to;
                    ge.Z = edge.Z.cast<double>();
                    algorithms::graph::detail::normalize_isometry_d(ge.Z);
                    ge.information = edge.information;
                    ge.use_robust_loss = edge.is_loop() && robust_enabled;
                    graph_edges.push_back(ge);
                    node_has_edge[edge.from] = true;
                    node_has_edge[edge.to] = true;
                }

                std::vector<algorithms::graph::PoseGraphGravityPrior> gravity_priors;
                if (this->params_.gravity_prior.enable) {
                    const size_t min_obs = this->params_.gravity_prior.min_observations;
                    const double sigma_floor = static_cast<double>(this->params_.gravity_prior.sigma_rad);
                    const double sigma_floor_sq = sigma_floor * sigma_floor;
                    const double huber_delta = static_cast<double>(this->params_.gravity_prior.huber_delta_rad);
                    const Eigen::Vector3d world_up =
                        this->submaps_[0].has_gravity_prior(min_obs)
                            ? (poses[0].linear() * this->submaps_[0].gravity_up_local()).normalized()
                            : Eigen::Vector3d::UnitZ();
                    gravity_priors.reserve(this->submaps_.size());
                    for (size_t i = 0; i < this->submaps_.size(); ++i) {
                        if (!this->submaps_[i].has_gravity_prior(min_obs)) {
                            continue;
                        }
                        const double sigma_eff_sq = sigma_floor_sq + (1.0 / this->submaps_[i].gravity_weight_sum);
                        algorithms::graph::PoseGraphGravityPrior gp;
                        gp.node = i;
                        gp.world_up = world_up;
                        gp.body_up_meas = this->submaps_[i].gravity_up_local();
                        gp.information = 1.0 / sigma_eff_sq;
                        gp.huber_delta_rad = huber_delta;
                        gravity_priors.push_back(gp);
                    }
                }

                algorithms::graph::PoseGraphSolver solver(this->params_.graph_solver);
                result = solver.optimize(poses, graph_edges, {0U}, gravity_priors);
                if (result.valid() && result.accepted_steps > 0U) {
                    auto pose_changed = [](const Eigen::Isometry3f& a, const Eigen::Isometry3f& b) {
                        const float dt = (a.translation() - b.translation()).norm();
                        const float dr = std::abs(Eigen::AngleAxisf(a.linear().transpose() * b.linear()).angle());
                        return dt > kPoseChangeTranslationEps || dr > kPoseChangeRotationEps;
                    };

                    bool any_pose_changed = false;
                    for (size_t i = 0; i < this->submaps_.size(); ++i) {
                        const Eigen::Isometry3f next_T = poses[i].cast<float>();
                        if (!this->submaps_[i].has_T_map || pose_changed(this->submaps_[i].T_map_S, next_T)) {
                            any_pose_changed = true;
                        }
                        this->submaps_[i].T_map_S = next_T;
                        this->submaps_[i].has_T_map = true;
                    }

                    // Keep an unconnected active submap in an overlap window aligned with its predecessor.
                    if (this->old_map_ != nullptr && this->active_map_ != nullptr &&
                        this->active_id_ < this->submaps_.size() && this->old_id_ < this->submaps_.size() &&
                        this->active_id_ != this->old_id_ && !node_has_edge[this->active_id_]) {
                        const auto& old_record = this->submaps_[this->old_id_];
                        auto& active_record = this->submaps_[this->active_id_];
                        if (old_record.has_T_map) {
                            const Eigen::Isometry3f propagated =
                                old_record.T_map_S * (old_record.T_odom_S.inverse() * active_record.T_odom_S);
                            if (!active_record.has_T_map || pose_changed(active_record.T_map_S, propagated)) {
                                any_pose_changed = true;
                            }
                            active_record.T_map_S = propagated;
                            active_record.has_T_map = true;
                        }
                    }

                    if (any_pose_changed) {
                        ++this->graph_revision_;
                        this->metadata_dirty_ = true;
                        if (this->loop_worker_) {
                            std::vector<std::pair<size_t, Eigen::Isometry3f>> updated_poses;
                            updated_poses.reserve(this->submaps_.size());
                            for (const auto& record : this->submaps_) {
                                if (record.finalized && record.has_T_map) {
                                    updated_poses.emplace_back(record.id, record.T_map_S);
                                }
                            }
                            this->loop_worker_->update_poses(std::move(updated_poses));
                        }
                    }
                }
            },
            dt_optimize);
        this->add_delta_time(ProcessName::optimize_graph, dt_optimize);
        this->last_optimization_result_ = result;
        return result;
    }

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
        if (this->params_.submap_restart_load_capacity == 0U) {
            throw std::invalid_argument("GlobalMappingParams::submap_restart_load_capacity must be positive");
        }
        if (!std::isfinite(this->params_.submap_restart_range_ratio) ||
            this->params_.submap_restart_range_ratio < 0.0f) {
            throw std::invalid_argument("GlobalMappingParams::submap_restart_range_ratio must be finite and non-negative");
        }
        if (!std::isfinite(this->params_.submap_restart_min_distance) ||
            this->params_.submap_restart_min_distance < 0.0f) {
            throw std::invalid_argument(
                "GlobalMappingParams::submap_restart_min_distance must be finite and non-negative");
        }
        if (!std::isfinite(this->params_.submap_restart_max_distance) ||
            this->params_.submap_restart_max_distance < 0.0f) {
            throw std::invalid_argument(
                "GlobalMappingParams::submap_restart_max_distance must be finite and non-negative");
        }
        if (this->params_.submap_restart_range_ratio > 0.0f) {
            if (this->params_.submap_restart_max_distance <= 0.0f) {
                throw std::invalid_argument(
                    "GlobalMappingParams::submap_restart_max_distance must be positive when range_ratio > 0");
            }
            if (this->params_.submap_restart_min_distance > this->params_.submap_restart_max_distance) {
                throw std::invalid_argument(
                    "GlobalMappingParams::submap_restart_min_distance must be <= max_distance");
            }
        }
        if (!std::isfinite(this->params_.submap_restart_max_rotation_deg) ||
            this->params_.submap_restart_max_rotation_deg < 0.0f) {
            throw std::invalid_argument(
                "GlobalMappingParams::submap_restart_max_rotation_deg must be finite and non-negative");
        }
        if (this->params_.covariance_neighbor_num < 4U) {
            throw std::invalid_argument("GlobalMappingParams::covariance_neighbor_num must be at least 4");
        }
        if (this->params_.adjacent_max_gap < 1U) {
            throw std::invalid_argument("GlobalMappingParams::adjacent_max_gap must be at least 1");
        }
        if (!std::isfinite(this->params_.adjacent_max_distance) || this->params_.adjacent_max_distance < 0.0f) {
            throw std::invalid_argument("GlobalMappingParams::adjacent_max_distance must be finite and non-negative");
        }
        if (!std::isfinite(this->params_.odom_fallback_sigma_rotation) ||
            this->params_.odom_fallback_sigma_rotation <= 0.0f) {
            throw std::invalid_argument("GlobalMappingParams::odom_fallback_sigma_rotation must be positive");
        }
        if (!std::isfinite(this->params_.odom_fallback_sigma_translation) ||
            this->params_.odom_fallback_sigma_translation <= 0.0f) {
            throw std::invalid_argument("GlobalMappingParams::odom_fallback_sigma_translation must be positive");
        }
        if (!std::isfinite(this->params_.gicp_information_scale) || this->params_.gicp_information_scale <= 0.0f) {
            throw std::invalid_argument("GlobalMappingParams::gicp_information_scale must be positive");
        }
        if (!std::isfinite(this->params_.gravity_prior.sigma_rad) || this->params_.gravity_prior.sigma_rad <= 0.0f) {
            throw std::invalid_argument("GlobalMappingParams::gravity_prior.sigma_rad must be positive");
        }
        if (!std::isfinite(this->params_.gravity_prior.huber_delta_rad) ||
            this->params_.gravity_prior.huber_delta_rad < 0.0f) {
            throw std::invalid_argument(
                "GlobalMappingParams::gravity_prior.huber_delta_rad must be finite and non-negative");
        }
        if (this->params_.gravity_prior.min_observations < 1U) {
            throw std::invalid_argument("GlobalMappingParams::gravity_prior.min_observations must be at least 1");
        }
        if (!std::isfinite(this->params_.loop_inlier_ratio_threshold) ||
            this->params_.loop_inlier_ratio_threshold < 0.0f || this->params_.loop_inlier_ratio_threshold > 1.0f) {
            throw std::invalid_argument("GlobalMappingParams::loop_inlier_ratio_threshold must be in [0, 1]");
        }
        if (!std::isfinite(this->params_.loop_max_translation_change) ||
            this->params_.loop_max_translation_change <= 0.0f) {
            throw std::invalid_argument("GlobalMappingParams::loop_max_translation_change must be positive");
        }
        if (!std::isfinite(this->params_.loop_max_rotation_change_deg) ||
            this->params_.loop_max_rotation_change_deg <= 0.0f) {
            throw std::invalid_argument("GlobalMappingParams::loop_max_rotation_change_deg must be positive");
        }
        if (this->params_.scan_box_filter.enable) {
            if (!std::isfinite(this->params_.scan_box_filter.min) || this->params_.scan_box_filter.min < 0.0f) {
                throw std::invalid_argument("GlobalMappingParams::scan_box_filter.min must be non-negative");
            }
            if (!std::isfinite(this->params_.scan_box_filter.max) || this->params_.scan_box_filter.max <= 0.0f) {
                throw std::invalid_argument("GlobalMappingParams::scan_box_filter.max must be positive");
            }
            if (this->params_.scan_box_filter.min >= this->params_.scan_box_filter.max) {
                throw std::invalid_argument("GlobalMappingParams::scan_box_filter.min must be less than max");
            }
        }
        algorithms::graph::PoseGraphSolver validate_solver(this->params_.graph_solver);
        validate_loop_closure_params(this->params_.loop_closure, this->loop_verification_params());
    }

    LoopVerificationParams loop_verification_params() const {
        LoopVerificationParams v;
        v.inlier_ratio_threshold = this->params_.loop_inlier_ratio_threshold;
        v.max_translation_change = this->params_.loop_max_translation_change;
        v.max_rotation_change_deg = this->params_.loop_max_rotation_change_deg;
        v.gicp_information_scale = this->params_.gicp_information_scale;
        v.registration = this->params_.registration;
        v.registration_robust_schedule = this->params_.registration_robust_schedule;
        return v;
    }

    void create_map(std::unique_ptr<algorithms::mapping::OccupancyGridMap>& map) {
        map = std::make_unique<algorithms::mapping::OccupancyGridMap>(this->queue_, this->params_.voxel_size,
                                                                      this->params_.initial_capacity);
        map->set_free_space_updates_enabled(this->params_.free_space_updates_enabled);
        map->set_free_space_existing_only(this->params_.free_space_existing_only);
        map->set_voxel_pruning_enabled(this->params_.voxel_pruning_enabled);
    }

    /// @brief Apply scan-level preprocessing (L-infinity box filter or finite-point filtering).
    void preprocess_scan(PointCloudShared& cloud) {
        this->scan_ranges_.clear();
        this->last_scan_range_ = 0.0f;
        const size_t N = cloud.size();
        if (N == 0U) {
            return;
        }

        const bool has_rgb = cloud.has_rgb();
        const bool has_intensity = cloud.has_intensity();
        const bool has_cov = cloud.has_cov();
        const bool has_normal = cloud.has_normal();
        const bool has_time = cloud.has_timestamps();
        const auto& box = this->params_.scan_box_filter;
        double max_offset = 0.0;

        this->scan_ranges_.reserve(N);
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
            if (box.enable) {
                const float distance = point.head<3>().cwiseAbs().maxCoeff();
                if (!std::isfinite(point.w()) || distance < box.min || distance > box.max) {
                    continue;
                }
            }
            this->scan_ranges_.push_back(point.head<3>().norm());
            if (write != i) {
                (*cloud.points)[write] = point;
                if (has_rgb) {
                    (*cloud.rgb)[write] = (*cloud.rgb)[i];
                }
                if (has_intensity) {
                    (*cloud.intensities)[write] = (*cloud.intensities)[i];
                }
                if (has_normal) {
                    (*cloud.normals)[write] = (*cloud.normals)[i];
                }
                if (has_cov) {
                    (*cloud.covs)[write] = (*cloud.covs)[i];
                }
                if (has_time) {
                    (*cloud.timestamp_offsets)[write] = (*cloud.timestamp_offsets)[i];
                }
            }
            if (has_time) {
                max_offset = std::max(max_offset, static_cast<double>((*cloud.timestamp_offsets)[write]));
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

        if (!this->scan_ranges_.empty()) {
            const size_t idx =
                std::min((3U * this->scan_ranges_.size()) / 4U, this->scan_ranges_.size() - 1U);
            auto nth = this->scan_ranges_.begin() + static_cast<std::ptrdiff_t>(idx);
            std::nth_element(this->scan_ranges_.begin(), nth, this->scan_ranges_.end());
            this->last_scan_range_ = *nth;
        }

        cloud.resize_points(write);
        if (has_normal) {
            cloud.resize_normals(write);
        }
        if (has_cov) {
            cloud.resize_covs(write);
        }
        if (has_time) {
            cloud.timestamp_offsets->resize(write);
            cloud.end_time_ms = cloud.start_time_ms + max_offset;
        }
        if (has_rgb) {
            cloud.resize_rgb(write);
        }
        if (has_intensity) {
            cloud.resize_intensities(write);
        }
    }

    void estimate_covariances(PointCloudShared& cloud) {
        const size_t N = cloud.size();
        if (N == 0U) {
            return;
        }
        const size_t k = std::min(this->params_.covariance_neighbor_num, N);
        if (k < 4U) {
            return;
        }

        cloud.resize_covs(N);
        this->scratch_tree_.rebuild(cloud);
        auto knn_events = this->scratch_tree_.knn_search_async(cloud, k, this->covariance_knn_result_);
        algorithms::covariance::estimate_async(this->covariance_knn_result_, cloud, knn_events.evs).wait_and_throw();
    }

    static void accumulate_gravity(SubmapRecord& record, const Eigen::Isometry3f& T_odom_lidar,
                                   const std::optional<GravityObservation>& gravity) {
        if (!gravity.has_value() || !gravity->gravity_up_lidar.allFinite() ||
            !std::isfinite(gravity->sigma_rad) || gravity->sigma_rad <= 0.0f) {
            return;
        }
        const float norm = gravity->gravity_up_lidar.norm();
        if (!std::isfinite(norm) || norm <= 1e-6f) {
            return;
        }
        const Eigen::Vector3f u_lidar = gravity->gravity_up_lidar / norm;
        const Eigen::Matrix3f R_S_L = record.T_odom_S.linear().transpose() * T_odom_lidar.linear();
        const Eigen::Vector3d u_S = (R_S_L * u_lidar).cast<double>();
        if (!u_S.allFinite()) {
            return;
        }
        const double sigma = std::max(static_cast<double>(gravity->sigma_rad), 1e-3);
        const double w = 1.0 / (sigma * sigma);
        record.gravity_up_weighted_sum += w * u_S;
        record.gravity_weight_sum += w;
        ++record.gravity_observation_count;
    }

    void start_first_submap(const PointCloudShared& scan_cloud, const Eigen::Isometry3f& T_odom_lidar,
                            const uint64_t sequence, const double stamp,
                            const std::optional<GravityObservation>& gravity) {
        SubmapRecord record;
        record.id = 0U;
        record.T_odom_S = T_odom_lidar;
        record.T_map_S = T_odom_lidar;
        record.has_T_map = true;
        record.first_sequence = sequence;
        record.last_sequence = sequence;
        record.first_stamp = stamp;
        record.last_stamp = stamp;
        accumulate_gravity(record, T_odom_lidar, gravity);
        this->submaps_.push_back(record);

        this->active_map_ = this->map_a_.get();
        this->active_id_ = 0U;
        this->active_map_->add_point_cloud(scan_cloud, Eigen::Isometry3f::Identity());
        this->update_scene_range_ema(this->last_scan_range_, stamp);
        this->reset_active_metrics(T_odom_lidar);
    }

    void insert_into_active(const PointCloudShared& scan_cloud, const Eigen::Isometry3f& T_odom_lidar,
                            const uint64_t sequence, const double stamp,
                            const std::optional<GravityObservation>& gravity) {
        const Eigen::Isometry3f T_S_L = this->submaps_[this->active_id_].T_odom_S.inverse() * T_odom_lidar;
        this->active_map_->add_point_cloud(scan_cloud, T_S_L);

        auto& record = this->submaps_[this->active_id_];
        record.last_sequence = sequence;
        record.last_stamp = stamp;
        accumulate_gravity(record, T_odom_lidar, gravity);
        this->update_scene_range_ema(this->last_scan_range_, stamp);
        this->update_active_metrics(T_odom_lidar);
    }

    void insert_into_old(const PointCloudShared& scan_cloud, const Eigen::Isometry3f& T_odom_lidar,
                         const uint64_t sequence, const double stamp,
                         const std::optional<GravityObservation>& gravity) {
        const Eigen::Isometry3f T_S_L = this->submaps_[this->old_id_].T_odom_S.inverse() * T_odom_lidar;
        this->old_map_->add_point_cloud(scan_cloud, T_S_L);

        auto& record = this->submaps_[this->old_id_];
        record.last_sequence = sequence;
        record.last_stamp = stamp;
        accumulate_gravity(record, T_odom_lidar, gravity);
    }

    float current_scene_range() const { return this->has_scene_range_ema_ ? this->scene_range_ema_ : 0.0f; }

    void update_scene_range_ema(const float scan_range, const double stamp) {
        if (!(scan_range > 0.0f) || !std::isfinite(scan_range)) {
            return;
        }
        if (!this->has_scene_range_ema_) {
            this->scene_range_ema_ = scan_range;
            this->has_scene_range_ema_ = true;
            this->last_scene_range_stamp_ = stamp;
            return;
        }
        const double raw_dt = stamp - this->last_scene_range_stamp_;
        const float dt = (std::isfinite(raw_dt) && raw_dt > 0.0) ? static_cast<float>(raw_dt) : kSceneRangeEmaFallbackDtSec;
        const float alpha = 1.0f - std::exp(-dt / kSceneRangeEmaTimeConstantSec);
        this->scene_range_ema_ += alpha * (scan_range - this->scene_range_ema_);
        if (std::isfinite(stamp) && stamp > this->last_scene_range_stamp_) {
            this->last_scene_range_stamp_ = stamp;
        }
    }

    float current_adaptive_restart_distance() const {
        if (this->params_.submap_restart_range_ratio <= 0.0f) {
            return 0.0f;
        }
        return std::clamp(this->current_scene_range() * this->params_.submap_restart_range_ratio,
                          this->params_.submap_restart_min_distance, this->params_.submap_restart_max_distance);
    }

    void sync_active_record_metrics() {
        if (this->active_id_ >= this->submaps_.size()) {
            return;
        }
        auto& record = this->submaps_[this->active_id_];
        record.travel_distance = this->active_travel_distance_;
        record.rotation_deg = this->active_rotation_deg_;
        record.scene_range = this->current_scene_range();
        record.restart_distance_threshold = this->current_adaptive_restart_distance();
    }

    void reset_active_metrics(const Eigen::Isometry3f& T_odom_lidar) {
        this->active_last_pose_ = T_odom_lidar;
        this->has_active_last_pose_ = true;
        this->active_travel_distance_ = 0.0f;
        this->active_rotation_deg_ = 0.0f;
        this->sync_active_record_metrics();
    }

    void update_active_metrics(const Eigen::Isometry3f& T_odom_lidar) {
        constexpr float kRadToDeg = 57.29577951308232f;
        if (this->has_active_last_pose_) {
            const Eigen::Isometry3f delta = this->active_last_pose_.inverse() * T_odom_lidar;
            this->active_travel_distance_ += delta.translation().norm();
            this->active_rotation_deg_ += std::abs(Eigen::AngleAxisf(delta.rotation()).angle()) * kRadToDeg;
        }
        this->active_last_pose_ = T_odom_lidar;
        this->has_active_last_pose_ = true;
        this->sync_active_record_metrics();
    }

    SubmapRestartReason check_submap_restart_reason() const {
        if (this->active_map_ == nullptr) {
            return SubmapRestartReason::NONE;
        }
        const auto stats = this->active_map_->storage_stats();
        if (stats.num_voxels >= this->params_.submap_restart_load_capacity) {
            return SubmapRestartReason::CAPACITY;
        }
        const float dist_thresh = this->current_adaptive_restart_distance();
        if (dist_thresh > 0.0f && this->active_travel_distance_ >= dist_thresh) {
            return SubmapRestartReason::DISTANCE;
        }
        if (this->params_.submap_restart_max_rotation_deg > 0.0f &&
            this->active_rotation_deg_ >= this->params_.submap_restart_max_rotation_deg) {
            return SubmapRestartReason::ROTATION;
        }
        return SubmapRestartReason::NONE;
    }

    void maybe_start_next_submap(const PointCloudShared& scan_cloud, const Eigen::Isometry3f& T_odom_lidar,
                                 const uint64_t sequence, const double stamp,
                                 const std::optional<GravityObservation>& gravity) {
        if (this->overlap_frames_left_ > 0U || this->standby_map_ == nullptr) {
            return;
        }

        const SubmapRestartReason reason = this->check_submap_restart_reason();
        if (reason == SubmapRestartReason::NONE) {
            return;
        }

        this->submaps_[this->active_id_].restart_reason = reason;
        this->sync_active_record_metrics();

        // The starting scan is inserted into both maps so that the overlap is guaranteed.
        this->old_map_ = this->active_map_;
        this->old_id_ = this->active_id_;

        this->active_map_ = this->standby_map_;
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
        accumulate_gravity(record, T_odom_lidar, gravity);
        this->submaps_.push_back(record);

        this->active_id_ = record.id;
        this->active_map_->add_point_cloud(scan_cloud, Eigen::Isometry3f::Identity());
        this->reset_active_metrics(T_odom_lidar);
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

        map->extract_all_points(this->extract_scratch_cloud_);
        auto cloud = std::make_shared<PointCloudShared>(this->queue_, this->extract_scratch_cloud_);
        record.num_points = cloud->size();
        record.cloud = cloud;

        if (connect && neighbor_id != id && record.has_T_map) {
            const auto edge = this->estimate_adjacent_edge(id, neighbor_id, neighbor_map);
            this->edges_.push_back(edge);

            auto& neighbor = this->submaps_[neighbor_id];
            neighbor.T_map_S = record.T_map_S * edge.Z;
            neighbor.has_T_map = true;
        }

        const bool multihop_added = this->connect_multihop_adjacent_edges(id);
        const bool has_gravity =
            this->params_.gravity_prior.enable &&
            this->submaps_[id].has_gravity_prior(this->params_.gravity_prior.min_observations);
        if (multihop_added || (connect && has_gravity)) {
            this->optimize_pose_graph();
        }

        this->save_submap(this->submaps_[id], *cloud);
        this->enqueue_submap_for_loop_closure(this->submaps_[id]);
    }

    void enqueue_submap_for_loop_closure(SubmapRecord& record) {
        if (!this->loop_worker_ || !record.finalized || !record.has_T_map) {
            return;
        }
        const auto reg_cloud = this->get_or_build_registration_cloud(record);
        if (!reg_cloud || reg_cloud->size() < 4U || !reg_cloud->has_cov()) {
            return;
        }
        LoopSubmapSnapshot snapshot;
        snapshot.id = record.id;
        snapshot.T_odom_S = record.T_odom_S;
        snapshot.T_map_S = record.T_map_S;
        snapshot.shared_registration_cloud = reg_cloud;
        this->loop_worker_->enqueue_submap(std::move(snapshot));
    }

    Eigen::Matrix<double, 6, 6> fallback_information() const {
        return algorithms::graph::PoseGraphSolver::make_diagonal_information(
            static_cast<double>(this->params_.odom_fallback_sigma_rotation),
            static_cast<double>(this->params_.odom_fallback_sigma_translation));
    }

    PointCloudShared::ConstPtr get_or_build_registration_cloud(SubmapRecord& record) {
        if (!record.finalized || !record.cloud) {
            return nullptr;
        }
        if (record.registration_cloud) {
            return record.registration_cloud;
        }
        if (this->params_.registration_voxel_size > this->params_.voxel_size) {
            // Lightweight clouds keep registration bounded and suppress density differences.
            auto downsampled = std::make_shared<PointCloudShared>(this->queue_);
            this->registration_voxel_grid_.set_voxel_size(this->params_.registration_voxel_size);
            this->registration_voxel_grid_.downsampling(*record.cloud, *downsampled);
            record.registration_cloud = std::move(downsampled);
        } else {
            record.registration_cloud = record.cloud;
        }
        return record.registration_cloud;
    }

    std::shared_ptr<const algorithms::knn::KDTree> get_or_build_registration_kdtree(SubmapRecord& record) {
        if (record.registration_kdtree) {
            return record.registration_kdtree;
        }
        const auto reg_cloud = this->get_or_build_registration_cloud(record);
        if (!reg_cloud || reg_cloud->size() < 4U) {
            return nullptr;
        }
        record.registration_kdtree = algorithms::knn::KDTree::build(this->queue_, *reg_cloud);
        return record.registration_kdtree;
    }

    bool connect_multihop_adjacent_edges(const size_t id) {
        if (this->params_.adjacent_max_gap < 2U || id < 2U || id >= this->submaps_.size()) {
            return false;
        }
        auto& current = this->submaps_[id];
        if (!current.finalized || !current.has_T_map) {
            return false;
        }
        const auto target_cloud = this->get_or_build_registration_cloud(current);
        if (!target_cloud || target_cloud->size() < 4U || !target_cloud->has_cov()) {
            return false;
        }

        std::shared_ptr<const algorithms::knn::KDTree> target_tree;
        bool added = false;
        const size_t max_gap = std::min(this->params_.adjacent_max_gap, id);
        for (size_t gap = 2U; gap <= max_gap; ++gap) {
            const size_t prev_id = id - gap;
            auto& prev = this->submaps_[prev_id];
            if (!prev.finalized || !prev.has_T_map) {
                continue;
            }
            if (this->params_.adjacent_max_distance > 0.0f) {
                const float distance = (current.T_map_S.translation() - prev.T_map_S.translation()).norm();
                if (distance > this->params_.adjacent_max_distance) {
                    continue;
                }
            }
            const auto source_cloud = this->get_or_build_registration_cloud(prev);
            if (!source_cloud || source_cloud->size() < 4U || !source_cloud->has_cov()) {
                continue;
            }
            if (!target_tree) {
                target_tree = this->get_or_build_registration_kdtree(current);
                if (!target_tree) {
                    return added;
                }
            }
            const Eigen::Isometry3f initial_Z = prev.T_map_S.inverse() * current.T_map_S;
            if (!initial_Z.matrix().allFinite()) {
                continue;
            }
            const MappingEdge edge = this->register_submap_pair(prev_id, id, *source_cloud, *target_cloud, *target_tree,
                                                                initial_Z, MappingEdge::Kind::GICP, false);
            if (!edge.verified || !edge.has_gicp_information) {
                continue;
            }
            this->edges_.push_back(edge);
            this->metadata_dirty_ = true;
            added = true;
        }
        return added;
    }

    MappingEdge register_submap_pair(const size_t from_id, const size_t to_id, const PointCloudShared& source_cloud,
                                     const PointCloudShared& target_cloud, const algorithms::knn::KDTree& target_tree,
                                     const Eigen::Isometry3f& initial_Z_from_to, const MappingEdge::Kind gicp_kind,
                                     const bool add_fallback_prior = true) {
        MappingEdge edge;
        edge.from = from_id;
        edge.to = to_id;
        edge.Z = initial_Z_from_to;
        edge.information = this->fallback_information();
        edge.has_gicp_information = false;

        if (source_cloud.size() < 4U || target_cloud.size() < 4U) {
            return edge;
        }
        // The registration solver requires covariances on both clouds.
        if (!source_cloud.has_cov() || !target_cloud.has_cov()) {
            return edge;
        }

        const bool is_loop = (gicp_kind == MappingEdge::Kind::LoopGICP);

        algorithms::registration::RegistrationResult result;
        // align() returns T_target_source, so the initial guess must map from the source frame to the target frame.
        const Eigen::Isometry3f guess = initial_Z_from_to.inverse();
        try {
            result = this->robust_aligner_.align(source_cloud, target_cloud, target_tree, guess.matrix());
        } catch (const std::exception&) {
            // Keep the chain connected through the initial relative pose.
            return edge;
        }

        edge.inlier_ratio = source_cloud.size() > 0U
                                ? static_cast<float>(result.inlier) / static_cast<float>(source_cloud.size())
                                : 0.0f;
        edge.error = result.error;

        const Eigen::Isometry3f measured = result.T;  // T_target_source
        const Eigen::Isometry3f delta = initial_Z_from_to * measured;
        edge.translation_change = delta.translation().norm();
        constexpr float kRadToDeg = 57.29577951308232f;
        edge.rotation_change_deg = Eigen::AngleAxisf(delta.rotation()).angle() * kRadToDeg;

        const float inlier_threshold =
            is_loop ? this->params_.loop_inlier_ratio_threshold : this->params_.registration_inlier_ratio_threshold;
        const float max_translation_change =
            is_loop ? this->params_.loop_max_translation_change : this->params_.registration_max_translation_change;
        const float max_rotation_change_deg =
            is_loop ? this->params_.loop_max_rotation_change_deg : this->params_.registration_max_rotation_change_deg;

        edge.verified = result.converged && edge.inlier_ratio >= inlier_threshold &&
                        edge.translation_change <= max_translation_change &&
                        edge.rotation_change_deg <= max_rotation_change_deg;
        edge.kind = edge.verified ? gicp_kind : MappingEdge::Kind::OdomFallback;
        if (edge.verified) {
            // The graph edge uses T_from_to, while align() measured T_to_from.
            edge.Z = measured.inverse();

            algorithms::registration::LinearizedResult final_lin;
            final_lin.H = result.H_raw;
            final_lin.error = result.error_raw;
            final_lin.inlier = result.inlier;
            try {
                final_lin = this->registration_->compute_linearized_result(source_cloud, target_cloud, target_tree,
                                                                           measured.matrix());
            } catch (const std::exception&) {
                // Fall back to the last iteration's linearization from align().
            }

            const auto s_sq = algorithms::graph::PoseGraphSolver::reduced_chi2_scale(
                static_cast<double>(final_lin.error), final_lin.inlier);
            if (s_sq.has_value()) {
                const double calibrated_scale = static_cast<double>(this->params_.gicp_information_scale) / (*s_sq);
                const auto info = algorithms::graph::PoseGraphSolver::information_from_gicp_hessian(final_lin.H, edge.Z,
                                                                                                    calibrated_scale);
                if (info.has_value()) {
                    // 1-hop adjacent edges carry a frontend odometry prior, so add fallback_information() to
                    // keep degenerate directions constrained; k-hop (k >= 2) and loop edges keep pure geometric
                    // information to avoid double-counting the odometry prior.
                    const bool use_prior = !is_loop && add_fallback_prior;
                    edge.information = use_prior ? (*info + this->fallback_information()) : *info;
                    edge.has_gicp_information = true;
                }
            }
            if ((is_loop || !add_fallback_prior) && !edge.has_gicp_information) {
                edge.verified = false;
                edge.kind = MappingEdge::Kind::OdomFallback;
            }
        }
        return edge;
    }

    MappingEdge estimate_adjacent_edge(const size_t from_id, const size_t to_id,
                                       algorithms::mapping::OccupancyGridMap* to_map) {
        const Eigen::Isometry3f odom_relative =
            this->submaps_[from_id].T_odom_S.inverse() * this->submaps_[to_id].T_odom_S;
        auto make_fallback_edge = [&]() {
            MappingEdge edge;
            edge.from = from_id;
            edge.to = to_id;
            edge.Z = odom_relative;
            edge.information = this->fallback_information();
            return edge;
        };

        const auto from_cloud = this->get_or_build_registration_cloud(this->submaps_[from_id]);
        if (to_map == nullptr || !from_cloud || from_cloud->size() < 4U || !from_cloud->has_cov()) {
            return make_fallback_edge();
        }

        to_map->extract_all_points(this->extract_scratch_cloud_);
        const PointCloudShared* target_cloud = &this->extract_scratch_cloud_;
        if (this->params_.registration_voxel_size > this->params_.voxel_size) {
            this->registration_voxel_grid_.set_voxel_size(this->params_.registration_voxel_size);
            this->registration_voxel_grid_.downsampling(this->extract_scratch_cloud_, this->registration_target_cloud_);
            target_cloud = &this->registration_target_cloud_;
        }
        if (target_cloud->size() < 4U || !target_cloud->has_cov()) {
            return make_fallback_edge();
        }

        this->scratch_tree_.rebuild(*target_cloud);
        return this->register_submap_pair(from_id, to_id, *from_cloud, *target_cloud, this->scratch_tree_,
                                          odom_relative, MappingEdge::Kind::GICP);
    }

    static const char* edge_kind_name(const MappingEdge::Kind kind) {
        switch (kind) {
            case MappingEdge::Kind::GICP:
                return "gicp";
            case MappingEdge::Kind::OdomFallback:
                return "odom_fallback";
            case MappingEdge::Kind::LoopGICP:
                return "loop_gicp";
        }
        return "odom_fallback";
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
            if (this->params_.async_submap_pcd) {
                PointCloudCPU snapshot;
                snapshot.points->assign(cloud.points->begin(), cloud.points->end());
                if (cloud.has_cov()) {
                    snapshot.covs->assign(cloud.covs->begin(), cloud.covs->end());
                }
                if (cloud.has_rgb()) {
                    snapshot.rgb->assign(cloud.rgb->begin(), cloud.rgb->end());
                }
                if (cloud.has_intensity()) {
                    snapshot.intensities->assign(cloud.intensities->begin(), cloud.intensities->end());
                }
                std::ostringstream metadata;
                this->write_metadata(metadata, record);
                this->submap_writer_.enqueue({base.str(), std::move(snapshot), metadata.str()});
            } else {
                PointCloudWriter::writePCD(pcd_path, cloud, true);
                this->save_submap_metadata(record);
            }
        } catch (const std::exception&) {
            // Persistence is best-effort; the submap state machine must keep running.
        }
    }

    void save_submap_metadata(const SubmapRecord& record) {
        if (this->params_.output_directory.empty()) {
            return;
        }

        try {
            std::error_code ec;
            std::filesystem::create_directories(this->params_.output_directory, ec);
            if (ec) {
                return;
            }

            std::ostringstream base;
            base << this->params_.output_directory << "/submap_" << std::setw(6) << std::setfill('0') << record.id;

            if (!std::filesystem::exists(base.str() + ".pcd")) {
                return;
            }
            std::ofstream json(base.str() + ".json");
            if (!json) {
                return;
            }
            this->write_metadata(json, record);
        } catch (const std::exception&) {
            // Persistence is best-effort; the submap state machine must keep running.
        }
    }

    void write_metadata(std::ostream& json, const SubmapRecord& record) const {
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
        json << "  \"travel_distance\": " << record.travel_distance << ",\n";
        json << "  \"rotation_deg\": " << record.rotation_deg << ",\n";
        json << "  \"scene_range\": " << record.scene_range << ",\n";
        json << "  \"restart_distance_threshold\": " << record.restart_distance_threshold << ",\n";
        json << "  \"restart_reason\": \"" << to_string(record.restart_reason) << "\",\n";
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
                 << edge_kind_name(edge.kind) << "\"" << ", \"verified\": " << (edge.verified ? "true" : "false")
                 << ", \"has_gicp_information\": " << (edge.has_gicp_information ? "true" : "false")
                 << ", \"inlier_ratio\": " << edge.inlier_ratio
                 << ", \"translation_change\": " << edge.translation_change
                 << ", \"rotation_change_deg\": " << edge.rotation_change_deg << ", \"error\": " << edge.error
                 << ", \"Z\": ";
            this->write_matrix_value(json, edge.Z.matrix());
            json << ", \"information\": ";
            this->write_matrix_value(json, edge.information);
            json << "}";
        }
        json << "\n  ]\n}\n";
    }

    void write_matrix(std::ostream& stream, const char* name, const Eigen::Matrix4f& matrix) const {
        stream << "  \"" << name << "\": ";
        this->write_matrix_value(stream, matrix);
        stream << ",\n";
    }

    template <typename Derived>
    static void write_matrix_value(std::ostream& stream, const Eigen::MatrixBase<Derived>& matrix) {
        stream << "[";
        for (Eigen::Index row = 0; row < matrix.rows(); ++row) {
            if (row > 0) {
                stream << ", ";
            }
            stream << "[";
            for (Eigen::Index col = 0; col < matrix.cols(); ++col) {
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

    void copy_cloud(const PointCloudShared& src, PointCloudShared& dst) const {
        if (!dst.queue.ptr) {
            throw std::runtime_error("[GlobalMapping] Destination point cloud queue is not initialised");
        }
        if (!src.queue.ptr) {
            throw std::runtime_error("[GlobalMapping] Source point cloud queue is not initialised");
        }
        if (!src.points) {
            throw std::runtime_error("[GlobalMapping] Source point cloud points are not initialised");
        }

        const size_t N = src.size();
        const bool same_context = dst.queue.ptr->get_context() == src.queue.ptr->get_context();
        sycl_utils::events copy_events;
        sycl::queue& copy_queue = *src.queue.ptr;

        this->copy_attribute(dst.covs, src.covs, N, src.has_cov(), same_context, copy_queue, copy_events);
        this->copy_attribute(dst.normals, src.normals, N, src.has_normal(), same_context, copy_queue, copy_events);
        this->copy_attribute(dst.rgb, src.rgb, N, src.has_rgb(), same_context, copy_queue, copy_events);
        this->copy_attribute(dst.intensities, src.intensities, N, src.has_intensity(), same_context, copy_queue,
                             copy_events);
        this->copy_attribute(dst.points, src.points, N, true, same_context, copy_queue, copy_events);
        this->copy_attribute(dst.timestamp_offsets, src.timestamp_offsets, N, src.has_timestamps(), same_context,
                             copy_queue, copy_events);
        dst.start_time_ms = src.has_timestamps() ? src.start_time_ms : 0.0;
        dst.end_time_ms = src.has_timestamps() ? src.end_time_ms : 0.0;

        copy_events.wait_and_throw();
    }

    template <typename Container>
    void copy_attribute(std::shared_ptr<Container>& dest, const std::shared_ptr<Container>& src, const size_t count,
                        const bool should_copy, const bool same_context, sycl::queue& copy_queue,
                        sycl_utils::events& copy_events) const {
        if (!dest) {
            dest = std::make_shared<Container>(0, *this->queue_.ptr);
        }
        if (!should_copy || count == 0U || !src) {
            dest->resize(0);
            return;
        }
        dest->resize(count);
        if (same_context) {
            copy_events += copy_queue.memcpy(dest->data(), src->data(), count * sizeof(typename Container::value_type));
        } else {
            std::copy(src->begin(), src->end(), dest->begin());
        }
    }

    sycl_utils::DeviceQueue queue_;
    GlobalMappingParams params_;

    PointCloudShared scan_cloud_;
    PointCloudShared extract_scratch_cloud_;
    PointCloudShared registration_target_cloud_;
    mutable PointCloudShared assembled_map_cloud_;
    algorithms::filter::VoxelGrid registration_voxel_grid_;
    mutable algorithms::filter::VoxelGrid map_voxel_grid_;
    static algorithms::registration::RegistrationPipelineParams make_registration_pipeline_params(
        const GlobalMappingParams& params) {
        algorithms::registration::RegistrationPipelineParams pipeline_params;
        pipeline_params.registration = params.registration;
        pipeline_params.robust = params.registration_robust_schedule;
        pipeline_params.robust.distribute_total_iterations = true;
        return pipeline_params;
    }

    algorithms::registration::Registration::Ptr registration_;
    algorithms::registration::pipeline::RobustAligner robust_aligner_;
    algorithms::knn::KDTree scratch_tree_{this->queue_};
    algorithms::knn::KNNResult covariance_knn_result_;

    std::unique_ptr<algorithms::mapping::OccupancyGridMap> map_a_;
    std::unique_ptr<algorithms::mapping::OccupancyGridMap> map_b_;

    algorithms::mapping::OccupancyGridMap* active_map_ = nullptr;
    algorithms::mapping::OccupancyGridMap* old_map_ = nullptr;
    algorithms::mapping::OccupancyGridMap* standby_map_ = nullptr;

    size_t active_id_ = 0U;
    size_t old_id_ = 0U;
    size_t overlap_frames_left_ = 0U;

    std::vector<float> scan_ranges_;
    float last_scan_range_ = 0.0f;
    Eigen::Isometry3f active_last_pose_ = Eigen::Isometry3f::Identity();
    bool has_active_last_pose_ = false;
    float active_travel_distance_ = 0.0f;
    float active_rotation_deg_ = 0.0f;
    float scene_range_ema_ = 0.0f;
    bool has_scene_range_ema_ = false;
    double last_scene_range_stamp_ = 0.0;

    static constexpr float kSceneRangeEmaTimeConstantSec = 2.0f;  // [s]
    static constexpr float kSceneRangeEmaFallbackDtSec = 0.1f;     // [s] used when stamp delta <= 0

    std::vector<SubmapRecord> submaps_;
    std::vector<MappingEdge> edges_;
    uint64_t graph_revision_ = 0U;
    bool metadata_dirty_ = false;
    algorithms::graph::PoseGraphSolverResult last_optimization_result_;

    static constexpr float kPoseChangeTranslationEps = 1e-5f;  // [m]
    static constexpr float kPoseChangeRotationEps = 1e-5f;     // [rad]

    enum class ProcessName {
        preprocessing = 0,
        compute_covariances,
        insert_scan,
        update_submap,
        finalize_submap,
        apply_loop_closure,
        optimize_graph,
    };
    const std::map<ProcessName, std::string> pn_map_ = {
        {ProcessName::preprocessing, "1. preprocessing"},
        {ProcessName::compute_covariances, "2. compute covariances"},
        {ProcessName::insert_scan, "3. insert scan"},
        {ProcessName::update_submap, "4. update submap"},
        {ProcessName::finalize_submap, "5. finalize submap"},
        {ProcessName::apply_loop_closure, "5b. apply loop closure"},
        {ProcessName::optimize_graph, "6. optimize graph"},
    };

    std::map<std::string, double> current_processing_time_;
    std::map<std::string, std::vector<double>> total_processing_times_;
    SubmapWriter submap_writer_;
    std::unique_ptr<LoopClosureWorker> loop_worker_;
    uint64_t applied_loops_ = 0U;

    void clear_current_processing_time() {
        this->current_processing_time_.clear();
        for (const auto& item : this->pn_map_) {
            // The finalize, loop application, and graph optimization stages do not run on every scan.
            if (item.first == ProcessName::finalize_submap || item.first == ProcessName::apply_loop_closure ||
                item.first == ProcessName::optimize_graph) {
                continue;
            }
            this->current_processing_time_[item.second] = 0.0;
        }
    }
    void add_delta_time(const ProcessName name, const double dt) {
        const auto& label = this->pn_map_.at(name);
        if (this->params_.retain_processing_history) {
            this->total_processing_times_[label].push_back(dt);
        }
        this->current_processing_time_[label] = dt;
    }
};

}  // namespace pipeline
}  // namespace sycl_points
