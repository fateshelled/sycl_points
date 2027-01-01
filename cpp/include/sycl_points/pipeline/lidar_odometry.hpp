#pragma once

#include <cmath>
#include <deque>
#include <map>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "sycl_points/algorithms/deskew/relative_pose_deskew.hpp"
#include "sycl_points/algorithms/imu/imu_initial_alignment.hpp"
#include "sycl_points/algorithms/imu/imu_preintegration.hpp"
#include "sycl_points/algorithms/imu/imu_velocity_corrector.hpp"
#include "sycl_points/algorithms/registration/registration_pipeline.hpp"
#include "sycl_points/pipeline/detail/initial_alignment_coordinator.hpp"
#include "sycl_points/pipeline/lidar_odometry_params.hpp"
#include "sycl_points/pipeline/motion_predictor.hpp"
#include "sycl_points/pipeline/pointcloud_processing.hpp"
#include "sycl_points/pipeline/submapping.hpp"
#include "sycl_points/points/point_cloud.hpp"
#include "sycl_points/utils/time_utils.hpp"

namespace sycl_points {
namespace pipeline {
namespace lidar_odometry {
using LidarOdometryParams = lidar_odometry::Parameters;

class LiDAROdometryPipeline {
public:
    using Ptr = std::shared_ptr<LiDAROdometryPipeline>;
    using ConstPtr = std::shared_ptr<const LiDAROdometryPipeline>;

    enum class ResultType : std::int8_t {
        success = 0,  //
        first_frame,
        waiting_initial_alignment,
        error = 100,
        old_timestamp,
        small_number_of_points
    };

    LiDAROdometryPipeline(const LidarOdometryParams& params) {
        this->params_ = params;
        // Ensure the IMU buffer is large enough to satisfy the alignment window.
        // The pop_front rule keeps span ≤ buffer_duration_sec, so equal values can fail.
        if (this->params_.imu.enable && this->params_.imu.initial_alignment.enable) {
            const double need = static_cast<double>(this->params_.imu.initial_alignment.required_duration_sec) + 0.2;
            if (this->params_.imu.buffer_duration_sec < need) {
                this->params_.imu.buffer_duration_sec = need;
            }
        }
        this->initialize();
    }

    auto get_device_queue() const { return this->queue_ptr_; }

    const auto& get_error_message() const { return this->error_message_; }
    const auto& get_current_processing_time() const { return this->current_processing_time_; }
    const auto& get_total_processing_times() const { return this->total_processing_times_; }

    /// @brief Current / previous LiDAR pose in the odom (world) frame.
    ///        odom is gravity-aligned; T_odom_to_lidar is tracked directly (single-stage).
    const auto& get_odom() const { return this->odom_; }
    const auto& get_prev_odom() const { return this->prev_odom_; }
    /// @brief Whether IMU deskew succeeded for the last processed input scan.
    ///        With IMU deskew disabled the input needs no IMU correction.
    bool last_input_deskew_succeeded() const { return this->last_input_deskew_succeeded_; }
    /// @brief Effective velocity-update setting after IMU deskew exclusion at initialization.
    bool velocity_update_enabled() const { return this->params_.lo.pipeline.velocity_update.enable; }
    const auto& get_last_keyframe_pose() const { return this->submap_->get_last_keyframe_pose(); }

    /// @brief Keyframe poses in the odom (world) frame.
    const auto& get_keyframe_poses() const { return this->submap_->get_keyframe_poses(); }

    const PointCloudShared& get_preprocessed_point_cloud() const { return *this->preprocessed_pc_; }
    const PointCloudShared& get_submap_point_cloud() const { return this->submap_->get_submap_point_cloud(); }
    /// @brief Export all points retained in the internal map, independent of the local target range.
    void extract_full_submap_point_cloud(PointCloudShared& result) const {
        this->submap_->extract_full_point_cloud(result);
    }
    const PointCloudShared& get_last_keyframe_point_cloud() const {
        return this->submap_->get_last_keyframe_point_cloud();
    }
    const PointCloudShared* get_registration_input_point_cloud() const {
        return this->registration_pipeline_->get_registration_input_point_cloud();
    }

    const auto& get_registration_result() const { return *this->reg_result_; }

    /// @brief Feed a single IMU measurement into the buffer and preintegrator.
    ///        Out-of-order or duplicate timestamps are silently dropped.
    ///        No-op when IMU is disabled (params_.imu.enable == false).
    ///        Buffering always runs when enabled; preintegration runs only if initialized.
    ///        Thread-safe: may be called concurrently with process().
    void add_imu_measurement(const imu::IMUMeasurement& meas) {
        if (!this->params_.imu.enable) return;

        std::lock_guard<std::mutex> lock(imu_mutex_);

        // Drop invalid data
        if (!meas.accel.allFinite() || !meas.gyro.allFinite()) {
            return;
        }

        // Drop out-of-order / duplicate timestamps
        if (!this->imu_buffer_.empty() && meas.timestamp <= this->imu_buffer_.back().timestamp) {
            return;
        }

        // Add to buffer and trim entries older than buffer_duration_sec
        if (!this->accel_unit_detector_.is_resolved()) {
            this->accel_unit_detector_.observe(meas.accel);
        }
        const double latest_timestamp = meas.timestamp;
        this->imu_buffer_.push_back(meas);
        while (latest_timestamp - this->imu_buffer_.front().timestamp > this->params_.imu.buffer_duration_sec) {
            this->imu_buffer_.pop_front();
        }
    }

    /// @brief Return a snapshot of the current IMU buffer (for deskewing etc.).
    ///        Thread-safe.
    std::deque<imu::IMUMeasurement> get_imu_buffer() const {
        std::lock_guard<std::mutex> lock(imu_mutex_);
        return this->imu_buffer_;
    }

    ResultType process(const PointCloudShared::Ptr scan, double timestamp) {
        this->error_message_.clear();
        this->last_input_deskew_succeeded_ = !this->is_imu_deskew_enabled();

        std::string accel_unit_diag;
        if (this->params_.imu.enable && !this->sync_detected_accel_scale(&accel_unit_diag) && this->is_first_frame_) {
            this->error_message_ =
                "initial_alignment: waiting for IMU accel_unit auto-detection (" + accel_unit_diag + ")";
            return ResultType::waiting_initial_alignment;
        }

        // Adaptive initial roll/pitch alignment (IMU ANOVA + optional LiDAR motion check).
        // Runs once before the first scan is accepted as the reference frame.
        // Only active when IMU is enabled and initial_alignment.enable == true.
        if (this->is_first_frame_ && this->alignment_coordinator_ && this->alignment_coordinator_->enabled() &&
            !this->alignment_coordinator_->is_done()) {
            const auto out =
                this->alignment_coordinator_->process(scan, timestamp, this->get_imu_buffer(), this->imu_bias_);
            if (out.status != imu::InitialAlignmentEstimator::Status::success) {
                this->error_message_ = std::string("initial_alignment: ") + out.error_message;
                return ResultType::waiting_initial_alignment;
            }
            this->apply_initial_alignment(out);
        }

        if (this->last_frame_time_ > 0.0) {
            const float dt = static_cast<float>(timestamp - this->last_frame_time_);
            if (dt > 0.0f) {
                this->dt_ = dt;
            } else {
                this->error_message_ = "old timestamp";
                return ResultType::old_timestamp;
            }
        }
        this->clear_current_processing_time();

        // preprocess
        double dt_preprocessing = 0.0;
        {
            try {
                time_utils::measure_execution([&]() { this->preprocess(scan); }, dt_preprocessing);
            } catch (const std::exception& e) {
                this->error_message_ = std::string("preprocess: ") + e.what();
                std::cerr << "[LiDAR Odometry] " << this->error_message_ << std::endl;
                return ResultType::error;
            }
        }

        // compute covariances
        {
            double dt_covariance = 0.0;
            try {
                time_utils::measure_execution([&]() { compute_covariances(); }, dt_covariance);
            } catch (const std::exception& e) {
                this->error_message_ = std::string("compute_covariances: ") + e.what();
                std::cerr << "[LiDAR Odometry] " << this->error_message_ << std::endl;
                return ResultType::error;
            }
            this->add_delta_time(ProcessName::compute_covariances, dt_covariance);
        }

        // refine filter (angle incidence filter + intensity zscore)
        {
            double dt_refine_filter = 0.0;
            try {
                time_utils::measure_execution([&]() { this->refine_filter(this->preprocessed_pc_); }, dt_refine_filter);
            } catch (const std::exception& e) {
                this->error_message_ = std::string("refine_filter: ") + e.what();
                std::cerr << "[LiDAR Odometry] " << this->error_message_ << std::endl;
                return ResultType::error;
            }
            dt_preprocessing += dt_refine_filter;
            this->add_delta_time(ProcessName::preprocessing, dt_preprocessing);
        }

        // check point cloud size
        if (this->preprocessed_pc_->size() <= this->params_.registration.min_num_points) {
            this->error_message_ = "point cloud size is too small";
            return ResultType::small_number_of_points;
        }

        // first frame processing
        if (this->is_first_frame_) {
            try {
                // Anchor the first keyframe at the post-alignment LiDAR pose (odom_ in
                // the odom/world frame) so that subsequent add_frame() calls share the
                // same reference frame.  Without this, the first submap content lives
                // in the sensor frame while later frames live in odom — visible as a
                // small (gravity-correction) tilt mismatch in rviz until the voxel hash
                // map accumulates enough data to swap in.
                this->submap_->add_first_frame(*this->preprocessed_pc_, timestamp, this->odom_);
            } catch (const std::exception& e) {
                this->error_message_ = std::string("build_submap (first frame): ") + e.what();
                std::cerr << "[LiDAR Odometry] " << this->error_message_ << std::endl;
                return ResultType::error;
            }

            this->is_first_frame_ = false;
            this->last_frame_time_ = timestamp;

            // Reset IMU integrator so the next window starts from the initial pose.
            // Use odom_.rotation() (post-alignment if applied) rather than params_.pose.initial
            // so the aligned roll/pitch propagates into the IMU linearization point.
            if (this->imu_preintegration_) {
                const Eigen::Matrix3f R_world_imu =
                    this->odom_.rotation() * this->params_.imu.T_imu_to_lidar.rotation();
                std::lock_guard<std::mutex> lock(imu_mutex_);
                this->imu_preintegration_->reset(this->imu_bias_, Eigen::Matrix<float, 15, 15>::Zero(), R_world_imu);
                this->imu_R_world_at_reset_ = R_world_imu;
                this->imu_v_world_at_reset_ = this->initial_velocity_world_;
                this->last_imu_reset_timestamp_ = timestamp;
            }

            return ResultType::first_frame;
        }

        // Integrate IMU buffer for the current window [last_reset, timestamp].
        if (this->imu_preintegration_) {
            this->imu_batch_.clear();
            {
                std::lock_guard<std::mutex> lock(imu_mutex_);
                this->imu_batch_.reserve(this->imu_buffer_.size());
                imu::build_measurement_window(this->imu_buffer_, this->last_imu_reset_timestamp_, timestamp,
                                              this->imu_batch_);
            }
            constexpr double kTimestampToleranceSec = 1e-6;
            this->imu_window_complete_ =
                this->imu_batch_.size() >= 2 &&
                std::abs(this->imu_batch_.front().timestamp - this->last_imu_reset_timestamp_) <=
                    kTimestampToleranceSec &&
                std::abs(this->imu_batch_.back().timestamp - timestamp) <= kTimestampToleranceSec;
            this->imu_preintegration_->integrate_batch(this->imu_batch_);
        }

        // Registration
        {
            double dt_registration = 0.0;
            try {
                *this->reg_result_ = time_utils::measure_execution([&]() { return registration(); }, dt_registration);
            } catch (const std::exception& e) {
                this->error_message_ = std::string("registration: ") + e.what();
                std::cerr << "[LiDAR Odometry] " << this->error_message_ << std::endl;
                return ResultType::error;
            }
            this->add_delta_time(ProcessName::registration, dt_registration);
        }
        this->last_imu_reset_timestamp_ = timestamp;

        // Submapping
        {
            double dt_build_submap = 0.0;
            try {
                time_utils::measure_execution([&]() { return submapping(*this->reg_result_, timestamp); },
                                              dt_build_submap);
            } catch (const std::exception& e) {
                this->error_message_ = std::string("submapping: ") + e.what();
                std::cerr << "[LiDAR Odometry] " << this->error_message_ << std::endl;
                return ResultType::error;
            }
            this->add_delta_time(ProcessName::build_submap, dt_build_submap);
        }

        // Apply constant-velocity deskew to the full (non-sampled) preprocessed_pc_ for publishing.
        // Submap uses the sampled reg_pc_ptr from registration; this keeps the published cloud full-resolution.
        if (this->params_.lo.pipeline.velocity_update.enable &&  //
            !this->is_imu_deskew_enabled()) {
            algorithms::deskew::deskew_point_cloud_constant_velocity(*this->preprocessed_pc_, *this->preprocessed_pc_,
                                                                     this->odom_, this->reg_result_->T, this->dt_);
        }

        // update Velocity and Odometry
        {
            this->prev_odom_ = this->odom_;
            this->odom_ = this->reg_result_->T;
            this->last_frame_time_ = timestamp;

            const auto delta_pose = this->prev_odom_.inverse() * this->odom_;
            const Eigen::AngleAxisf delta_angle_axis(delta_pose.rotation());

            this->linear_velocity_ = delta_pose.translation() / this->dt_;
            this->angular_velocity_ = Eigen::AngleAxisf(delta_angle_axis.angle() / this->dt_, delta_angle_axis.axis());

            if (this->imu_preintegration_ && this->params_.motion_prediction.mode == MotionPredictionMode::IMU_SE3) {
                const Eigen::Matrix3f R_world_imu_prev =
                    this->prev_odom_.rotation() * this->params_.imu.T_imu_to_lidar.rotation();
                this->imu_velocity_corrector_.update(this->odom_.translation() - this->prev_odom_.translation(),
                                                     R_world_imu_prev, this->params_.imu.preintegration.gravity);
            }

            this->registrated_ = true;
        }
        return ResultType::success;
    }

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
private:
    sycl_utils::DeviceQueue::Ptr queue_ptr_ = nullptr;

    PointCloudShared::Ptr preprocessed_pc_ = nullptr;  // Sensor coordinate
    bool is_first_frame_ = true;
    bool last_input_deskew_succeeded_ = true;
    pointcloud_processing::ProcessingContext processing_ctx_;

    shared_vector_ptr<float> icp_weights_ = nullptr;

    pointcloud_processing::PCProcessor::Ptr pc_processor_ = nullptr;
    algorithms::registration::RegistrationPipeline::Ptr registration_pipeline_ = nullptr;

    bool registrated_ = false;
    algorithms::registration::RegistrationResult::Ptr reg_result_ = nullptr;

    Eigen::Vector3f linear_velocity_;     // [m/s] in previous LiDAR body frame
    Eigen::AngleAxisf angular_velocity_;  // [rad/s]
    /// Previous / current LiDAR pose (T_odom_to_lidar) in the odom (world) frame.
    Eigen::Isometry3f prev_odom_;
    Eigen::Isometry3f odom_;

    submapping::Submap::Ptr submap_ = nullptr;

    double last_frame_time_ = -1.0;  // [s]
    float dt_ = -1.0f;               // [s]

    Parameters params_;

    MotionPredictor::Ptr motion_predictor_ = nullptr;

    imu::IMUPreintegration::Ptr imu_preintegration_ = nullptr;
    imu::IMUVelocityCorrector imu_velocity_corrector_;
    /// Held IMU bias.  Initialized from params_.imu.bias and updated by initial alignment.
    /// Subsequent IMU processing (preintegration reset, motion prediction, velocity corrector)
    /// reads this member rather than params_.imu.bias so params remain immutable at runtime.
    imu::IMUBias imu_bias_;
    imu::AccelUnitDetector accel_unit_detector_;
    bool accel_scale_synced_ = true;
    detail::InitialAlignmentCoordinator::Ptr alignment_coordinator_ = nullptr;
    Eigen::Vector3f initial_velocity_world_ = Eigen::Vector3f::Zero();
    std::deque<imu::IMUMeasurement> imu_buffer_;
    mutable std::mutex imu_mutex_;            ///< Guards imu_buffer_ (written by IMU callback, read by LiDAR callback).
    double last_imu_reset_timestamp_ = -1.0;  ///< LiDAR timestamp of the last IMU reset.
    /// Window-start IMU pose/velocity snapshotted at the latest preintegration reset.
    /// Required by predict_relative_transform() to compensate gravity and the constant-
    /// velocity contribution.  Updated together with imu_preintegration_->reset().
    Eigen::Matrix3f imu_R_world_at_reset_ = Eigen::Matrix3f::Identity();
    Eigen::Vector3f imu_v_world_at_reset_ = Eigen::Vector3f::Zero();
    std::vector<imu::IMUMeasurement> imu_batch_;  ///< Reusable buffer for per-frame IMU snapshots.
    bool imu_window_complete_ = false;

    std::string error_message_;

    enum class ProcessName {
        preprocessing = 0,
        compute_covariances,
        registration,
        build_submap,
    };
    const std::map<ProcessName, std::string> pn_map_ = {
        {ProcessName::preprocessing, "1. preprocessing"},
        {ProcessName::compute_covariances, "2. compute covariances"},
        {ProcessName::registration, "3. registration"},
        {ProcessName::build_submap, "4. build submap"},
    };

    std::map<std::string, double> current_processing_time_;
    std::map<std::string, std::vector<double>> total_processing_times_;
    void clear_current_processing_time() {
        this->current_processing_time_.clear();
        this->current_processing_time_[pn_map_.at(ProcessName::preprocessing)] = 0.0;
        this->current_processing_time_[pn_map_.at(ProcessName::compute_covariances)] = 0.0;
        this->current_processing_time_[pn_map_.at(ProcessName::registration)] = 0.0;
        this->current_processing_time_[pn_map_.at(ProcessName::build_submap)] = 0.0;
    }
    void clear_total_processing_times() {
        this->total_processing_times_.clear();
        this->total_processing_times_[pn_map_.at(ProcessName::preprocessing)] = {};
        this->total_processing_times_[pn_map_.at(ProcessName::compute_covariances)] = {};
        this->total_processing_times_[pn_map_.at(ProcessName::registration)] = {};
        this->total_processing_times_[pn_map_.at(ProcessName::build_submap)] = {};
    }
    void add_delta_time(ProcessName name, double dt) {
        this->total_processing_times_[pn_map_.at(name)].push_back(dt);
        this->current_processing_time_[pn_map_.at(name)] = dt;
    }

    bool is_imu_deskew_enabled() const { return this->params_.imu.enable && this->params_.imu.deskew.enable; }

    void initialize() {
        // SYCL queue
        {
            // const auto device_selector = sycl_utils::device_selector::default_selector_v;
            // sycl::device dev(device_selector);
            const auto dev =
                sycl_utils::device_selector::select_device(this->params_.device.vendor, this->params_.device.type);
            this->queue_ptr_ = std::make_shared<sycl_utils::DeviceQueue>(dev);
            this->icp_weights_ = std::make_shared<shared_vector<float>>(*this->queue_ptr_->ptr);
        }

        // initialize buffer
        {
            this->preprocessed_pc_ = std::make_shared<PointCloudShared>(*this->queue_ptr_);
        }

        // set Initial pose (T_odom_to_lidar in the gravity-aligned odom/world frame).
        // params_.pose.initial = initial_base_link * T_base_link_to_lidar (composed by
        // the ROS node).  When IMU initial alignment is enabled it overwrites the
        // rotation with the gravity-corrected value in apply_initial_alignment().
        {
            this->odom_ = this->params_.pose.initial;
            this->prev_odom_ = this->params_.pose.initial;

            this->linear_velocity_ = Eigen::Vector3f::Zero();
            this->angular_velocity_ = Eigen::AngleAxisf::Identity();
        }

        // Point cloud processor
        {
            this->pc_processor_ = std::make_shared<pointcloud_processing::PCProcessor>(
                *this->queue_ptr_, this->params_.scan, this->params_.covariance_estimation, this->params_.imu);
        }

        // Submapping
        {
            this->submap_ = std::make_shared<submapping::Submap>(*this->queue_ptr_, this->params_);
        }

        // Registration
        {
            auto reg_pipeline_params = this->params_.make_registration_pipeline_params();
            if (this->is_imu_deskew_enabled() && reg_pipeline_params.velocity_update.enable) {
                std::cerr << "[LiDAR Odometry] VelocityUpdate is disabled because IMU deskew is enabled." << std::endl;
                reg_pipeline_params.velocity_update.enable = false;
                this->params_.lo.pipeline.velocity_update.enable = false;
            }
            this->registration_pipeline_ = std::make_shared<algorithms::registration::RegistrationPipeline>(
                *this->queue_ptr_, reg_pipeline_params);
            this->reg_result_ = std::make_shared<algorithms::registration::RegistrationResult>();
            this->registrated_ = false;
        }
        // utilities
        {
            this->clear_total_processing_times();
        }

        // Motion predictor
        {
            this->motion_predictor_ = std::make_shared<MotionPredictor>(this->params_.motion_prediction);
            if (!this->params_.imu.enable &&
                this->params_.motion_prediction.mode == MotionPredictionMode::GYRO_LIDAR_CV) {
                std::cerr << "[LiDAR Odometry] " << MotionPredictionMode_to_string(this->params_.motion_prediction.mode)
                          << " requires IMU; falling back to LIDAR_CV." << std::endl;
            }
        }

        // Held IMU bias (mutated by initial alignment; default = configured bias)
        this->imu_bias_ = this->params_.imu.bias;
        this->accel_unit_detector_ = imu::AccelUnitDetector(
            this->params_.imu.accel_unit_mode, this->params_.imu.preintegration.accel_scale,
            this->params_.imu.accel_unit_auto_detect);
        this->accel_scale_synced_ = this->accel_unit_detector_.is_resolved();
        if (this->accel_unit_detector_.is_resolved()) {
            this->params_.imu.preintegration.accel_scale = this->accel_unit_detector_.scale();
            if (this->pc_processor_) {
                this->pc_processor_->set_imu_accel_scale(this->accel_unit_detector_.scale());
            }
        }

        // IMU preintegration (optional).
        // R_world_imu is the IMU's rotation in the odom (world) frame at startup.
        // The first-frame block will overwrite this with the post-alignment value
        // (gravity-corrected) before any IMU integration runs.
        if (this->params_.imu.enable && this->params_.motion_prediction.mode != MotionPredictionMode::LIDAR_CV) {
            this->imu_preintegration_ = std::make_shared<imu::IMUPreintegration>(this->params_.imu.preintegration);
            const Eigen::Matrix3f R_world_imu =
                this->params_.pose.initial.rotation() * this->params_.imu.T_imu_to_lidar.rotation();
            this->imu_preintegration_->reset(this->imu_bias_, Eigen::Matrix<float, 15, 15>::Zero(), R_world_imu);
            this->imu_R_world_at_reset_ = R_world_imu;
            this->imu_v_world_at_reset_ = Eigen::Vector3f::Zero();
        }
        if (this->params_.imu.enable) {
            this->alignment_coordinator_ = std::make_shared<detail::InitialAlignmentCoordinator>(
                *this->queue_ptr_, this->pc_processor_, this->params_.imu.initial_alignment,
                this->params_.imu.preintegration.gravity, this->params_.imu.T_imu_to_lidar,
                this->params_.imu.preintegration.accel_scale);
        }
    }

    bool sync_detected_accel_scale(std::string* waiting_detail = nullptr) {
        bool resolved = false;
        float detected_scale = 1.0f;
        imu::AccelUnitMode detected_mode = imu::AccelUnitMode::M_S2;
        bool has_median = false;
        float detected_median = 0.0f;
        {
            std::lock_guard<std::mutex> lock(imu_mutex_);
            resolved = this->accel_unit_detector_.is_resolved();
            detected_scale = this->accel_unit_detector_.scale();
            detected_mode = this->accel_unit_detector_.resolved_mode();
            has_median = this->accel_unit_detector_.has_median_norm();
            detected_median = this->accel_unit_detector_.last_median_norm();
            if (!resolved && waiting_detail != nullptr) {
                *waiting_detail = this->accel_unit_detector_.diagnostic_summary();
            }
        }
        if (resolved && !this->accel_scale_synced_) {
            this->params_.imu.preintegration.accel_scale = detected_scale;
            if (this->imu_preintegration_) {
                this->imu_preintegration_->set_accel_scale(detected_scale);
            }
            if (this->pc_processor_) {
                this->pc_processor_->set_imu_accel_scale(detected_scale);
            }
            if (this->alignment_coordinator_) {
                this->alignment_coordinator_->set_accel_scale(detected_scale);
            }
            this->accel_scale_synced_ = true;
            if (this->params_.imu.accel_unit_mode == imu::AccelUnitMode::AUTO) {
                std::cout << "[IMU] auto-detected accel_unit: " << imu::to_string(detected_mode)
                          << " (median |a|=" << (has_median ? std::to_string(detected_median) : "n/a")
                          << " -> accel_scale=" << detected_scale << ")" << std::endl;
            }
        }
        return resolved || this->params_.imu.accel_unit_mode != imu::AccelUnitMode::AUTO;
    }

    /// @brief Apply a successful alignment result to the LO state.
    /// Replaces the odometry rotation with the gravity-corrected initial orientation
    /// (user yaw preserved, roll/pitch from gravity), conditionally updates the held
    /// gyro bias when estimated, and seeds initial velocity if moving.
    void apply_initial_alignment(const imu::InitialAlignmentEstimator::Output& out) {
        const float yaw_user = imu::detail::yaw_from_rotation(this->params_.pose.initial.rotation());
        const Eigen::Matrix3f R_odom_lidar =
            Eigen::AngleAxisf(yaw_user, Eigen::Vector3f::UnitZ()).toRotationMatrix() * out.R_gravity_lidar;
        this->odom_.linear() = R_odom_lidar;
        this->prev_odom_.linear() = R_odom_lidar;
        if (out.gyro_bias_estimated) {
            this->imu_bias_.gyro_bias = out.gyro_bias;
        }
        if (out.has_initial_velocity) {
            this->linear_velocity_ = out.initial_velocity_lidar;
            this->initial_velocity_world_ = R_odom_lidar * out.initial_velocity_lidar;
        } else {
            this->initial_velocity_world_.setZero();
        }
    }

    void preprocess(const PointCloudShared::Ptr scan) {
        if (this->is_imu_deskew_enabled()) {
            auto imu_buf_snapshot = this->get_imu_buffer();
            const Eigen::Vector3f velocity_world =
                this->is_first_frame_ ? this->initial_velocity_world_
                                      : (this->prev_odom_.rotation() * this->linear_velocity_);
            this->last_input_deskew_succeeded_ = this->pc_processor_->deskew_with_imu(
                *scan, *scan, imu_buf_snapshot, this->odom_, this->imu_bias_, velocity_world);
        }
        this->pc_processor_->prefilter(*scan, *this->preprocessed_pc_);
    }

    void refine_filter(const PointCloudShared::Ptr scan) {
        this->pc_processor_->refine_filter(*scan, this->processing_ctx_);
    }

    void compute_covariances() {
        const bool needs_covs =
            (this->params_.registration.factor.reg_type == algorithms::registration::RegType::GICP ||
             this->params_.registration.factor.rotation_constraint.enable ||
             this->params_.scan.preprocess.angle_incidence_filter.enable);
        const bool needs_gaussian =
            this->params_.scan.intensity_gaussian.enable && this->preprocessed_pc_->has_intensity();
        const bool needs_local_mean_norm =
            this->params_.scan.intensity_local_mean_norm.enable && this->preprocessed_pc_->has_intensity();

        if (!needs_covs && !needs_gaussian && !needs_local_mean_norm) return;

        this->processing_ctx_ = this->pc_processor_->prepare_context(*this->preprocessed_pc_);
        this->pc_processor_->compute_covariances(*this->preprocessed_pc_, this->processing_ctx_);
    }

    /// @brief Predict the initial ICP pose using IMU preintegration.
    /// @return Absolute predicted pose T_odom_to_lidar_curr (Isometry3f).
    Eigen::Isometry3f imu_motion_prediction() {
        // T_imu_rel: relative pose in IMU body frame, with gravity and initial velocity
        // already accounted for inside predict_relative_transform().
        const TransformMatrix T_imu_rel = this->imu_preintegration_->predict_relative_transform(
            this->imu_R_world_at_reset_, this->imu_v_world_at_reset_, this->imu_bias_);

        // Convert to LiDAR-frame relative transform:
        // T_lidar_rel = T_imu_to_lidar * T_imu_rel * T_imu_to_lidar^{-1}
        const Eigen::Isometry3f& T_i2l = this->params_.imu.T_imu_to_lidar;
        Eigen::Isometry3f T_imu_rel_iso = Eigen::Isometry3f::Identity();
        T_imu_rel_iso.linear() = T_imu_rel.block<3, 3>(0, 0);
        T_imu_rel_iso.translation() = T_imu_rel.block<3, 1>(0, 3);

        const Eigen::Isometry3f T_lidar_rel = T_i2l * T_imu_rel_iso * T_i2l.inverse();

        return this->odom_ * T_lidar_rel;
    }

    algorithms::registration::RegistrationResult registration() {
        Eigen::Vector3f v_reset = Eigen::Vector3f::Zero();
        const bool has_imu_prediction =
            this->imu_preintegration_ && this->imu_window_complete_ && this->imu_preintegration_->get_dt_total() > 0.0;

        MotionPredictionCandidates candidates;
        if (has_imu_prediction) {
            const Eigen::Matrix3f delta_R_imu = this->imu_preintegration_->get_corrected(this->imu_bias_).Delta_R;
            const Eigen::Matrix3f& R_i2l = this->params_.imu.T_imu_to_lidar.rotation();
            candidates.gyro_delta_rotation_lidar = R_i2l * delta_R_imu * R_i2l.transpose();
            if (this->params_.motion_prediction.mode == MotionPredictionMode::IMU_SE3) {
                candidates.imu_se3_pose = this->imu_motion_prediction();
            }
        }

        const Eigen::Isometry3f init_T =
            this->motion_predictor_->predict(this->linear_velocity_, this->angular_velocity_, this->odom_, this->dt_,
                                             this->reg_result_, this->registrated_, candidates);

        if (this->imu_preintegration_ && this->params_.motion_prediction.mode == MotionPredictionMode::IMU_SE3) {
            // linear_velocity_ is in the previous LiDAR body frame.
            v_reset = this->imu_velocity_corrector_.get_reset_velocity(
                *this->imu_preintegration_, this->imu_bias_, this->prev_odom_.rotation() * this->linear_velocity_);
        }

        // Provide the previous registration result as a MAP prior so the optimizer
        // stays anchored to init_T in directions with weak geometric constraints.
        if (this->registrated_) {
            this->registration_pipeline_->registration()->set_map_prior_state(*this->reg_result_, init_T);
        }

        algorithms::registration::Registration::ExecutionOptions options;
        options.dt = this->dt_;
        options.prev_pose = this->odom_.matrix();

        auto result =
            this->registration_pipeline_->align(*this->preprocessed_pc_, this->submap_->get_submap_point_cloud(),
                                                this->submap_->get_submap_kdtree(), init_T.matrix(), options);

        // Reset from the just-registered pose (t_k), so both covariance propagation and the
        // next frame's imu_motion_prediction() use the correct window-start orientation.
        // imu_v_world_at_reset_ intentionally retains the velocity corrector's value, which
        // carries a known one-frame (~100 ms @ 10 Hz) approximation that IMU gravity/bias
        // compensation absorbs; only the orientation is corrected here. Fixing the velocity lag too
        // would require splitting the corrector's snapshot/return protocol (see IMUVelocityCorrector).
        if (this->imu_preintegration_) {
            this->imu_R_world_at_reset_ = result.T.rotation() * this->params_.imu.T_imu_to_lidar.rotation();
            this->imu_v_world_at_reset_ = v_reset;
            this->imu_preintegration_->reset(this->imu_bias_, Eigen::Matrix<float, 15, 15>::Zero(),
                                             this->imu_R_world_at_reset_);
        }

        return result;
    }

    void submapping(const algorithms::registration::RegistrationResult& reg_result, double timestamp) {
        // Always non-null after align() — registration_input_pc_ / deskewed_pc_ are guaranteed to be set.
        const auto reg_pc_ptr = this->registration_pipeline_->get_deskewed_point_cloud();
        if (reg_pc_ptr == nullptr) {
            throw std::runtime_error("[LiDAR Odometry] get_deskewed_point_cloud() returned nullptr unexpectedly.");
        }

        shared_vector_ptr<float> icp_weights = nullptr;
        const size_t total_samples = this->params_.submap.point_random_sampling_num;
        if (reg_pc_ptr->size() > total_samples) {
            // Robust ICP weighted mixed random sampling
            const auto robust_auto_scale = this->params_.lo.pipeline.robust.auto_scale;
            const float robust_scale = robust_auto_scale ? this->params_.lo.pipeline.robust.min_scale
                                                         : this->params_.registration.factor.robust.default_scale;
            this->registration_pipeline_->compute_icp_robust_weights(
                this->submap_->get_submap_point_cloud(), this->submap_->get_submap_kdtree(), reg_result.T.matrix(),
                robust_scale, *this->icp_weights_);
            icp_weights = this->icp_weights_;
        }

        const float inlier_ratio = this->registration_pipeline_->get_inlier_ratio(reg_result);
        this->submap_->add_frame(*reg_pc_ptr, reg_result, inlier_ratio, timestamp, icp_weights);
    }
};

}  // namespace lidar_odometry
}  // namespace pipeline
}  // namespace sycl_points
