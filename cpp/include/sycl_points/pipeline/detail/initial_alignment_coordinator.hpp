#pragma once

#include <Eigen/Geometry>
#include <deque>
#include <memory>

#include "sycl_points/algorithms/imu/imu_initial_alignment.hpp"
#include "sycl_points/pipeline/detail/initial_alignment_motion_checker.hpp"
#include "sycl_points/pipeline/pointcloud_processing.hpp"
#include "sycl_points/points/point_cloud.hpp"

namespace sycl_points {
namespace pipeline {
namespace detail {

/// @brief Shared coordinator wiring `InitialAlignmentEstimator` and the optional
///        `InitialAlignmentMotionChecker` across LO, LIO, and Graph odometry pipelines.
class InitialAlignmentCoordinator {
public:
    using Ptr = std::shared_ptr<InitialAlignmentCoordinator>;

    InitialAlignmentCoordinator(const sycl_utils::DeviceQueue& queue,
                                const pointcloud_processing::PCProcessor::Ptr& pc_processor,
                                const imu::InitialAlignmentParams& params,
                                const Eigen::Vector3f& gravity_world,
                                const Eigen::Isometry3f& T_imu_to_lidar,
                                float accel_scale = 1.0f)
        : params_(params),
          estimator_(std::make_shared<imu::InitialAlignmentEstimator>(params, gravity_world, T_imu_to_lidar,
                                                                      accel_scale)) {
        if (this->params_.enable && this->params_.lidar_motion_check.enable && pc_processor) {
            this->motion_checker_ = std::make_shared<InitialAlignmentMotionChecker>(
                queue, pc_processor, this->params_.lidar_motion_check, this->params_.required_duration_sec);
        }
    }

    bool enabled() const { return this->estimator_->enabled(); }
    bool is_done() const { return this->estimator_->is_done(); }

    /// @brief Update the raw accelerometer scale factor (e.g. after auto-detection).
    void set_accel_scale(float accel_scale) { this->estimator_->set_accel_scale(accel_scale); }

    /// @brief Run one startup alignment step using the latest scan and IMU buffer snapshot.
    imu::InitialAlignmentEstimator::Output process(const PointCloudShared::ConstPtr& scan, double timestamp,
                                                   const std::deque<imu::IMUMeasurement>& imu_buffer,
                                                   const imu::IMUBias& current_bias) {
        const bool imu_span_ready = imu::detail::has_required_imu_span(imu_buffer, this->params_.required_duration_sec);
        const bool will_timeout = this->estimator_->is_timeout_reached(timestamp);

        imu::LiDARMotionHint lidar_hint;
        if (this->motion_checker_ && scan) {
            lidar_hint =
                this->motion_checker_->update(*scan, timestamp, imu_span_ready, imu_span_ready && will_timeout);
        }

        const auto out = this->estimator_->try_align(timestamp, imu_buffer, current_bias, lidar_hint);
        if (out.status == imu::InitialAlignmentEstimator::Status::success && this->motion_checker_) {
            this->motion_checker_->reset();
        }
        return out;
    }

private:
    imu::InitialAlignmentParams params_;
    imu::InitialAlignmentEstimator::Ptr estimator_;
    std::shared_ptr<InitialAlignmentMotionChecker> motion_checker_;
};

}  // namespace detail
}  // namespace pipeline
}  // namespace sycl_points
