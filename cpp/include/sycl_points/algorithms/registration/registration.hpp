#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>

#include "sycl_points/algorithms/feature/covariance.hpp"
#include "sycl_points/algorithms/knn/knn.hpp"
#include "sycl_points/algorithms/registration/degenerate_regularization.hpp"
#include "sycl_points/algorithms/registration/dogleg_step.hpp"
#include "sycl_points/algorithms/registration/factor.hpp"
#include "sycl_points/algorithms/registration/linearized_result.hpp"
#include "sycl_points/algorithms/registration/registration_params.hpp"
#include "sycl_points/algorithms/registration/result.hpp"
#include "sycl_points/algorithms/registration/rotation_constraint.hpp"
#include "sycl_points/algorithms/robust/robust.hpp"
#include "sycl_points/points/point_cloud.hpp"
#include "sycl_points/utils/usm_buffer.hpp"

namespace sycl_points {
namespace algorithms {
namespace registration {

namespace detail {

/// @brief Device copyable linearized result storage packed into one TransferBuffer slot
struct alignas(64) LinearizedStorage {
    // H is 6x6 -> 16 + 16 + 4
    sycl::float16 H0;  // H(0, 0) ~ H(2, 3)
    sycl::float16 H1;  // H(2, 4) ~ H(5, 1)
    sycl::float4 H2;   // H(5, 2) ~ H(5, 5)
    // b is 6x1 -> 3 + 3
    sycl::float3 b0;  // b(0) ~ b(2)
    sycl::float3 b1;  // b(3) ~ b(5)
    // error is scalar
    float error;
    // inlier point num
    uint32_t inlier;
};
static_assert(std::is_trivially_copyable_v<LinearizedStorage>);

struct alignas(16) ErrorInlierStorage {
    float error;
    uint32_t inlier;
};
static_assert(std::is_trivially_copyable_v<ErrorInlierStorage>);

/// @brief Device copyable linearized result backed by a single TransferBuffer
struct LinearizedDevice {
    sycl_utils::TransferBuffer<LinearizedStorage> buffer;
    size_t size;

    LinearizedDevice(const sycl_utils::DeviceQueue& q, size_t N = 1) : buffer(q), size(N) {
        this->buffer.resize(size);
    }

    LinearizedStorage* device_ptr() noexcept { return this->buffer.device_ptr(); }

    sycl_utils::events sync_to_host_async(const std::vector<sycl::event>& deps = {}) {
        return this->buffer.sync_to_host_async(this->size, deps);
    }

    LinearizedResult toCPU(size_t i = 0) const {
        const auto& s = this->buffer.host_ptr()[i];
        const LinearizedResult result = {.H = eigen_utils::from_sycl_vec({s.H0, s.H1, s.H2}),
                                         .b = eigen_utils::from_sycl_vec({s.b0, s.b1}),
                                         .error = s.error,
                                         .inlier = s.inlier};
        return result;
    }
};
}  // namespace detail

/// @brief Point cloud registration
class Registration {
public:
    using Ptr = std::shared_ptr<Registration>;

    struct ExecutionOptions {
        float robust_scale;
        float rotation_robust_scale;
        size_t max_iterations;
        float dt;
        TransformMatrix prev_pose;

        ExecutionOptions()
            : robust_scale(-1.0f),
              rotation_robust_scale(-1.0f),
              max_iterations(0),
              dt(0.1f),
              prev_pose(TransformMatrix::Identity()) {}
    };

    /// @brief Constructor
    /// @param queue SYCL queue
    /// @param params Registration parameters
    Registration(const sycl_utils::DeviceQueue& queue, const RegistrationParams& params = RegistrationParams())
        : params_(params), queue_(queue) {
        this->neighbors_.allocate(this->queue_, 1, 1);

        this->linearized_on_device_ = std::make_shared<detail::LinearizedDevice>(this->queue_);
        this->error_frozen_buf_.reset_queue(this->queue_);
        this->error_frozen_buf_.resize(1);
        this->error_buf_.reset_queue(this->queue_);
        this->error_buf_.resize(1);
        this->genz_counters_.reset_queue(this->queue_);
        this->genz_counters_.resize(2);

        this->degenerate_reg_.set_params(this->params_.degenerate_reg);
        this->map_prior_.set_params(this->params_.map_prior);
    }

    /// @brief Construct a factor evaluator without LiDAR-only solver settings.
    Registration(const sycl_utils::DeviceQueue& queue, const RegistrationFactorParams& params)
        : Registration(queue, RegistrationParams(params)) {}

    Registration(const Registration&) = delete;
    Registration& operator=(const Registration&) = delete;
    Registration(Registration&&) = delete;
    Registration& operator=(Registration&&) = delete;

    /// @brief Set the MAP prior state for the upcoming align() call.
    ///        Must be called once per frame, after motion prediction and before align().
    /// @param prev_result  Registration result of the previous frame.
    /// @param T_pred       Predicted pose used as the initial guess for the current frame.
    void set_map_prior_state(const RegistrationResult& prev_result, const Eigen::Isometry3f& T_pred) {
        this->map_prior_.update(prev_result, T_pred);
    }

    /// @brief validate parameters
    void validate_params(const PointCloudShared& source, const PointCloudShared& target,
                         RegistrationParams& params) const {
        if (params.reg_type == RegType::POINT_TO_PLANE) {
            if (!target.has_normal()) {
                if (!target.has_cov()) {
                    throw std::runtime_error(
                        "[Registration::validate_params] "
                        "Normal vector or covariance matrices of target must be pre-computed before performing "
                        "Point-to-Plane ICP matching.");
                }
                std::cout << "[Caution] Normal vectors for Point-to-Plane ICP are not provided. " << std::endl;
                std::cout << "          Attempting to derive them from pre-computed covariance matrices." << std::endl;
                covariance::extract_normals(target);
            }
        }
        if (params.reg_type == RegType::GICP) {
            if (!source.has_cov() || !target.has_cov()) {
                throw std::runtime_error(
                    "[Registration::validate_params] "
                    "Covariance matrices of source and target must be pre-computed before performing GICP matching.");
            }
        }
        if (params.reg_type == RegType::GENZ) {
            if (!target.has_cov()) {
                throw std::runtime_error(
                    "[Registration::validate_params] "
                    "Covariance matrices of target must be pre-computed before performing GenZ-ICP matching.");
            }
            if (!target.has_normal()) {
                if (target.has_cov()) {
                    std::cout << "[Caution] Normal vectors for GenZ-ICP are not provided. " << std::endl;
                    std::cout << "          Attempting to derive them from pre-computed covariance matrices."
                              << std::endl;
                    covariance::extract_normals(target);
                }
            }
        }
        if (params.reg_type == RegType::POINT_TO_DISTRIBUTION) {
            if (!target.has_cov()) {
                throw std::runtime_error(
                    "[Registration::validate_params] "
                    "Covariance matrices of target must be pre-computed before performing Point-to-Distribution ICP "
                    "matching.");
            }
        }
        if (params.rotation_constraint.enable) {
            if (!source.has_cov()) {
                throw std::runtime_error(
                    "[Registration::validate_params] "
                    "Covariance matrices of source are required for performing rotation constraint matching.");
            }
            if (!target.has_cov()) {
                throw std::runtime_error(
                    "[Registration::validate_params] "
                    "Covariance matrices of target are required for performing rotation constraint matching.");
            }
        }
        if (params.robust.type != robust::RobustLossType::NONE) {
            if (params.robust.default_scale <= 0.0f) {
                std::cout << "[Caution] `robust.default_scale` must be greater than zero. Disable robust loss."
                          << std::endl;
                params.robust.type = robust::RobustLossType::NONE;
            }
        }
    }

    /// @brief do registration
    /// @param source Source point cloud
    /// @param target Target point cloud
    /// @param target_knn Target KNN search
    /// @param initial_guess Initial transformation matrix
    /// @return Registration result
    RegistrationResult align(const PointCloudShared& source, const PointCloudShared& target,
                             const knn::KNNBase& target_knn,
                             const TransformMatrix& initial_guess = TransformMatrix::Identity(),
                             const ExecutionOptions& options = ExecutionOptions()) {
        const size_t N = source.size();
        RegistrationResult result;
        result.T.matrix() = initial_guess;

        if (N == 0) {
            return result;
        }

        this->validate_params(source, target, this->params_);

        {
            float trust_region_radius = this->params_.dogleg.initial_trust_region_radius;
            const float robust_scale =
                options.robust_scale > 0.0f ? options.robust_scale : this->params_.robust.default_scale;
            const float rotation_robust_scale = options.rotation_robust_scale > 0.0f
                                                    ? options.rotation_robust_scale
                                                    : this->params_.rotation_constraint.robust.default_scale;

            float lm_lambda = this->params_.lm.init_lambda;

            const Eigen::Isometry3f T_initial(initial_guess);

            const size_t max_iterations = options.max_iterations > 0 ? options.max_iterations : this->params_.max_iterations;
            for (size_t iter = 0; iter < max_iterations; ++iter) {
                // Nearest neighbor search on device
                auto knn_event = target_knn.nearest_neighbor_search_async(
                    source, this->neighbors_, {}, result.T.matrix(), this->params_.max_correspondence_distance);

                // Linearize on device for the current robust scale
                const LinearizedResult linearized_result = this->linearize(
                    source, target, result.T.matrix(), robust_scale, rotation_robust_scale, knn_event.evs);

                /*
                H_raw / b_raw / error_raw are updated here — at the start of each iteration, before the optimizer step.
                This means they reflect the linearization at the current result.T, which becomes one step behind the
                final result.T once the optimizer updates the pose.  Near convergence the step size is controlled by the
                convergence criteria (translation/rotation thresholds), so the mismatch is negligible for practical MAP
                prior calibration.
                If higher accuracy is required, add one final linearize() call at the converged pose after the loop.
                */
                result.H_raw = linearized_result.H;
                result.b_raw = linearized_result.b;
                result.error_raw = linearized_result.error;

                // Degeneracy mitigation: NL-Reg (soft Tikhonov penalty) or TSVD (hard subspace truncation)
                const LinearizedResult regularized_result =
                    this->degenerate_reg_.regularize(linearized_result, result.T, T_initial);

                // MAP prior: adds Omega_prior to H and b to anchor the solution near T_pred
                const LinearizedResult prior_result = this->map_prior_.apply(regularized_result, result.T);

                // Optimize on Host
                switch (this->params_.optimization_method) {
                    case OptimizationMethod::LEVENBERG_MARQUARDT:
                        this->optimize_levenberg_marquardt(source, target, result, prior_result, lm_lambda, iter,
                                                           robust_scale, rotation_robust_scale);
                        break;
                    case OptimizationMethod::POWELL_DOGLEG:
                        this->optimize_powell_dogleg(source, target, result, prior_result, trust_region_radius, iter,
                                                     robust_scale, rotation_robust_scale);
                        break;
                    case OptimizationMethod::GAUSS_NEWTON:
                        this->optimize_gauss_newton(result, prior_result, iter);
                        break;
                }
                if (result.converged) {
                    break;
                }
            }
        }

        return result;
    }

    /// @brief Computes geometry ICP robust weights in source-point order for the provided alignment state
    void compute_icp_robust_weights(const PointCloudShared& source, const PointCloudShared& target,
                                    const knn::KNNBase& target_knn, const TransformMatrix& pose, float robust_scale,
                                    shared_vector<float>& out) const {
        const size_t N = source.size();
        out.assign(N, 0.0f);
        if (N == 0) {
            return;
        }

        auto knn_event = target_knn.nearest_neighbor_search_async(source, this->neighbors_, {}, pose,
                                                                  this->params_.max_correspondence_distance);
        auto events = this->dispatch([&]<RegType reg, robust::RobustLossType loss>() {
            return this->compute_icp_robust_weights_async<reg, loss>(source, target, pose, robust_scale, out,
                                                                     knn_event.evs);
        });
        events.wait_and_throw();
    }

    /// @brief Compute ICP Hessian and gradient at a given pose without running the full optimization.
    ///
    /// Performs one KNN search followed by the SYCL parallel-reduction linearization kernel.
    /// Degenerate regularization is applied when @p initial_pose is provided, which prevents
    /// unbounded updates in ill-conditioned directions (e.g. yaw in outdoor LiDAR).
    /// Without regularization a near-zero Hessian eigenvalue combined with a non-zero gradient
    /// can produce arbitrarily large updates — particularly dangerous for rotation during turning.
    ///
    /// @param source        Source point cloud (sensor frame).
    /// @param target        Target point cloud (map/submap frame).
    /// @param target_knn    KNN structure built on @p target.
    /// @param pose          Current pose estimate T_world_sensor (4×4 matrix).
    /// @param initial_pose  Pose at the start of the optimisation window (used for degenerate
    ///                      regularization).  Pass TransformMatrix::Identity() to skip.
    /// @param options       Per-call execution overrides (robust scale etc.).
    /// @return Linearized ICP result: 6×6 H, 6×1 b, error, inlier count.
    LinearizedResult compute_linearized_result(const PointCloudShared& source, const PointCloudShared& target,
                                               const knn::KNNBase& target_knn, const TransformMatrix& pose,
                                               const TransformMatrix& initial_pose,
                                               const ExecutionOptions& options = ExecutionOptions()) {
        const float robust_scale =
            options.robust_scale > 0.0f ? options.robust_scale : this->params_.robust.default_scale;
        const float rotation_robust_scale = options.rotation_robust_scale > 0.0f
                                                ? options.rotation_robust_scale
                                                : this->params_.rotation_constraint.robust.default_scale;
        auto knn_event = target_knn.nearest_neighbor_search_async(source, this->neighbors_, {}, pose,
                                                                  this->params_.max_correspondence_distance);
        const auto raw = this->linearize(source, target, pose, robust_scale, rotation_robust_scale, knn_event.evs);
        return this->degenerate_reg_.regularize(raw, Eigen::Isometry3f(pose), Eigen::Isometry3f(initial_pose));
    }

    /// @brief Overload without degenerate regularization (backward-compatible).
    LinearizedResult compute_linearized_result(const PointCloudShared& source, const PointCloudShared& target,
                                               const knn::KNNBase& target_knn, const TransformMatrix& pose,
                                               const ExecutionOptions& options = ExecutionOptions()) {
        return compute_linearized_result(source, target, target_knn, pose, pose, options);
    }

    /// @brief Evaluate the robust ICP error at @p pose using the correspondences cached by
    ///        the most recent compute_linearized_result() call (frozen neighbours).
    ///
    /// Runs only the error parallel-reduction pass — no KNN re-search and no
    /// linearization — so the correspondences stay fixed at whatever pose the last
    /// compute_linearized_result() used.  This is the building block for the
    /// trust-region / line-search step-acceptance tests in the LIO LM and dogleg
    /// optimisers, which must compare the cost of a trial pose against the
    /// linearisation point without re-establishing correspondences.
    ///
    /// @param source   Source point cloud (must be the same cloud passed to the
    ///                 preceding compute_linearized_result() call, so the cached
    ///                 neighbours line up with the source points).
    /// @param target   Target point cloud (map/submap frame).
    /// @param pose     Trial pose T_world_sensor (4×4 matrix) to evaluate.
    /// @param options  Per-call execution overrides (robust scale etc.).
    /// @return {robust ICP error, inlier count} at @p pose with frozen correspondences.
    std::tuple<float, uint32_t> compute_error_frozen(const PointCloudShared& source, const PointCloudShared& target,
                                                     const TransformMatrix& pose,
                                                     const ExecutionOptions& options = ExecutionOptions()) const {
        std::lock_guard<std::mutex> lock(*this->error_frozen_mutex_);
        const float robust_scale =
            options.robust_scale > 0.0f ? options.robust_scale : this->params_.robust.default_scale;
        const float rotation_robust_scale = options.rotation_robust_scale > 0.0f
                                                ? options.rotation_robust_scale
                                                : this->params_.rotation_constraint.robust.default_scale;
        detail::ErrorInlierStorage* dev_ptr = this->error_frozen_buf_.device_ptr();
        auto events = this->dispatch([&]<RegType reg, robust::RobustLossType loss>() {
            return this->compute_error_parallel_reduction_async<reg, loss>(
                source, target, this->neighbors_, pose, robust_scale,
                rotation_robust_scale, &dev_ptr->error, &dev_ptr->inlier, true);
        });
        this->error_frozen_buf_.sync_to_host_async(1, events.evs).wait_and_throw();
        const auto& host = this->error_frozen_buf_.host_ptr()[0];
        return {host.error, host.inlier};
    }

    /// @brief Asynchronous form of compute_error_frozen(). The caller owns the
    ///        one-element USM result buffers and must keep them alive until all
    ///        returned events complete.
    sycl_utils::events compute_error_frozen_async(
        const PointCloudShared& source, const PointCloudShared& target, const TransformMatrix& pose,
        shared_vector<float>& error, shared_vector<uint32_t>& inlier,
        const ExecutionOptions& options = ExecutionOptions()) const {
        const float robust_scale =
            options.robust_scale > 0.0f ? options.robust_scale : this->params_.robust.default_scale;
        const float rotation_robust_scale = options.rotation_robust_scale > 0.0f
                                                ? options.rotation_robust_scale
                                                : this->params_.rotation_constraint.robust.default_scale;
        error[0] = 0.0f;
        inlier[0] = 0;
        return this->dispatch([&]<RegType reg, robust::RobustLossType loss>() {
            return this->compute_error_parallel_reduction_async<reg, loss>(
                source, target, this->neighbors_, pose, robust_scale,
                rotation_robust_scale, error.data(), inlier.data(), false);
        });
    }

private:
    RegistrationParams params_;
    sycl_utils::DeviceQueue queue_;

    mutable knn::KNNResult neighbors_;
    std::shared_ptr<detail::LinearizedDevice> linearized_on_device_ = nullptr;
    mutable sycl_utils::TransferBuffer<detail::ErrorInlierStorage> error_frozen_buf_;
    std::shared_ptr<std::mutex> error_frozen_mutex_ = std::make_shared<std::mutex>();
    mutable sycl_utils::TransferBuffer<detail::ErrorInlierStorage> error_buf_;
    std::shared_ptr<std::mutex> error_mutex_ = std::make_shared<std::mutex>();
    mutable sycl_utils::TransferBuffer<uint32_t> genz_counters_;

    DegenerateRegularization degenerate_reg_;
    MapPrior map_prior_;
    float genz_alpha_ = 1.0f;

    template <typename Func>
    sycl_utils::events dispatch(Func&& exec) const {
        sycl_utils::events events;
        auto dispatch_inner = [&]<RegType reg, typename RobustLossTypeTags, size_t... Js>(robust::RobustLossType loss,
                                                                                          std::index_sequence<Js...>) {
            // Search for RobustLossType candidates
            return (
                ((loss == std::tuple_element_t<Js, RobustLossTypeTags>::value)
                     ? (events += exec.template operator()<reg, std::tuple_element_t<Js, RobustLossTypeTags>::value>(),
                        true)
                     : false) ||
                ...);
        };
        auto dispatch_outer = [&]<typename RegTypeTags, typename RobustLossTypeTags, size_t... Is>(
                                  RegType reg, robust::RobustLossType loss, std::index_sequence<Is...>) {
            // Search for RegType candidates
            return (((reg == std::tuple_element_t<Is, RegTypeTags>::value)
                         ? dispatch_inner
                               .template operator()<std::tuple_element_t<Is, RegTypeTags>::value, RobustLossTypeTags>(
                                   loss, std::make_index_sequence<std::tuple_size_v<RobustLossTypeTags>>())
                         : false) ||
                    ...);
        };

        // Start search
        bool found = dispatch_outer.template operator()<RegTypeTags, robust::RobustLossTypeTags>(
            this->params_.reg_type, this->params_.robust.type,
            std::make_index_sequence<std::tuple_size_v<RegTypeTags>>());

        if (!found) {
            throw std::runtime_error("[Registration::dispatch] Combination not found in tags!");
        }
        return events;
    }

    bool is_converged(const Eigen::Vector<float, 6>& delta) const {
        return delta.template head<3>().norm() < this->params_.criteria.rotation &&
               delta.template tail<3>().norm() < this->params_.criteria.translation;
    }

    template <RegType reg, robust::RobustLossType loss>
    sycl_utils::events compute_icp_robust_weights_async(const PointCloudShared& source, const PointCloudShared& target,
                                                        const Eigen::Matrix4f transT, float robust_scale,
                                                        shared_vector<float>& out,
                                                        const std::vector<sycl::event>& depends) const {
        sycl_utils::events events;
        events += this->queue_.ptr->submit([&](sycl::handler& h) {
            const size_t N = source.size();
            const auto cur_T = eigen_utils::to_sycl_vec(transT);

            const auto source_ptr = source.points_ptr();
            const auto source_cov_ptr = source.has_cov() ? source.covs_ptr() : nullptr;

            const auto target_ptr = target.points_ptr();
            const auto target_cov_ptr = target.has_cov() ? target.covs_ptr() : nullptr;
            const auto target_normal_ptr = target.has_normal() ? target.normals_ptr() : nullptr;

            const auto neighbors_index_ptr = this->neighbors_.indices->data();
            const auto neighbors_distances_ptr = this->neighbors_.distances->data();

            const float max_corr_dist_squared =
                this->params_.max_correspondence_distance * this->params_.max_correspondence_distance;
            const float genz_alpha = this->genz_alpha_;
            const float genz_planarity_threshold = this->params_.genz.planarity_threshold;
            const float gicp_min_eigenvalue = this->params_.gicp.min_eigenvalue;
            const float gicp_max_eigenvalue = this->params_.gicp.max_eigenvalue;
            auto weights_ptr = out.data();

            h.depends_on(depends);
            h.parallel_for(sycl::range<1>(N), [=](sycl::id<1> id) {
                const size_t index = id[0];
                float weight = 0.0f;

                if (neighbors_distances_ptr[index] <= max_corr_dist_squared) {
                    const auto target_idx = neighbors_index_ptr[index];
                    const auto source_cov = source_cov_ptr ? source_cov_ptr[index] : Covariance::Identity();
                    const auto target_cov = target_cov_ptr ? target_cov_ptr[target_idx] : Covariance::Identity();
                    const auto target_normal = target_normal_ptr ? target_normal_ptr[target_idx] : Normal::Zero();

                    float genz_weight = 1.0f;  // compute, but not use
                    const float squared_error = kernel::calculate_geometry_error<reg>(
                        cur_T, source_ptr[index], source_cov, target_ptr[target_idx], target_cov, target_normal,
                        genz_alpha, genz_weight, genz_planarity_threshold, gicp_min_eigenvalue, gicp_max_eigenvalue);
                    const float residual_norm = kernel::residual_norm_from_squared_error(squared_error);

                    weight = robust::kernel::compute_weight<loss>(residual_norm, robust_scale);
                }

                weights_ptr[index] = weight;
            });
        });
        return events;
    }

    float compute_genz_alpha(const PointCloudShared& source,  //
                             const PointCloudShared& target,  //
                             float max_correspondence_distance, const std::vector<sycl::event>& depends = {}) const {
        uint32_t* counters_ptr = this->genz_counters_.device_ptr();

        auto event = this->queue_.ptr->submit([&](sycl::handler& h) {
            const size_t N = source.size();

            const size_t work_group_size = this->queue_.get_work_group_size_for_parallel_reduction();
            const size_t global_size = this->queue_.get_global_size_for_parallel_reduction(N);

            const auto target_cov_ptr = target.covs_ptr();
            const auto neighbors_index_ptr = this->neighbors_.indices->data();
            const auto neighbors_distances_ptr = this->neighbors_.distances->data();

            auto sum_inlier = sycl::reduction(&counters_ptr[0], sycl::plus<uint32_t>(),
                                              {sycl::property::reduction::initialize_to_identity{}});
            auto sum_plane = sycl::reduction(&counters_ptr[1], sycl::plus<uint32_t>(),
                                             {sycl::property::reduction::initialize_to_identity{}});

            const float planarity_threshold = this->params_.genz.planarity_threshold;
            const float max_corr_dist_squared = max_correspondence_distance * max_correspondence_distance;

            h.depends_on(depends);
            h.parallel_for(                                       //
                sycl::nd_range<1>(global_size, work_group_size),  // range
                sum_inlier, sum_plane,                            // reduction
                [=](sycl::nd_item<1> item, auto& sum_inlier_arg, auto& sum_plane_arg) {
                    const size_t index = item.get_global_id(0);
                    if (index >= N) return;

                    if (neighbors_distances_ptr[index] > max_corr_dist_squared) {
                        return;
                    }

                    const auto target_idx = neighbors_index_ptr[index];
                    if (kernel::is_genz_planar_correspondence(target_cov_ptr[target_idx], planarity_threshold)) {
                        ++sum_plane_arg;
                    }
                    ++sum_inlier_arg;
                });
        });
        this->genz_counters_.sync_to_host_async(2, {event}).wait_and_throw();
        const auto inlier_count = this->genz_counters_.host_ptr()[0];
        if (inlier_count == 0U) {
            return 1.0f;
        }
        return static_cast<float>(this->genz_counters_.host_ptr()[1]) / static_cast<float>(inlier_count);
    }

    template <RegType reg, robust::RobustLossType loss>
    sycl_utils::events linearize_parallel_reduction_async(const PointCloudShared& source,
                                                          const PointCloudShared& target, const Eigen::Matrix4f transT,
                                                          float robust_scale, float rotation_robust_scale,
                                                          const std::vector<sycl::event>& depends) {
        if constexpr (reg == RegType::GENZ) {
            this->genz_alpha_ = compute_genz_alpha(source, target, this->params_.max_correspondence_distance, depends);
            if (this->params_.verbose) {
                std::cout << "GenZ alpha: " << this->genz_alpha_ << std::endl;
            }
        }

        // The robust_scale argument controls the influence of the robust loss inside the reduction kernel.
        sycl_utils::events events;
        events += this->queue_.ptr->submit([&](sycl::handler& h) {
            const size_t N = source.size();

            const size_t work_group_size = this->queue_.get_work_group_size_for_parallel_reduction();
            const size_t global_size = this->queue_.get_global_size_for_parallel_reduction(N);

            // convert to sycl::float4
            const auto cur_T = eigen_utils::to_sycl_vec(transT);

            // get pointers
            // input
            const auto source_ptr = source.points_ptr();
            const auto source_cov_ptr = source.has_cov() ? source.covs_ptr() : nullptr;

            const auto target_ptr = target.points_ptr();
            const auto target_cov_ptr = target.has_cov() ? target.covs_ptr() : nullptr;
            const auto target_normal_ptr = target.has_normal() ? target.normals_ptr() : nullptr;

            const auto source_rgb_ptr = source.has_rgb() ? source.rgb_ptr() : nullptr;
            const auto target_rgb_ptr = target.has_rgb() ? target.rgb_ptr() : nullptr;

            const auto source_intensity_ptr = source.has_intensity() ? source.intensities_ptr() : nullptr;
            const auto target_intensity_ptr = target.has_intensity() ? target.intensities_ptr() : nullptr;

            const auto neighbors_index_ptr = this->neighbors_.indices->data();
            const auto neighbors_distances_ptr = this->neighbors_.distances->data();

            const float max_corr_dist_squared =
                this->params_.max_correspondence_distance * this->params_.max_correspondence_distance;
            const float genz_alpha = this->genz_alpha_;
            const float genz_planarity_threshold = this->params_.genz.planarity_threshold;
            const float gicp_min_eigenvalue = this->params_.gicp.min_eigenvalue;
            const float gicp_max_eigenvalue = this->params_.gicp.max_eigenvalue;

            const bool rotation_constraint_enable = this->params_.rotation_constraint.enable;
            const float rotation_constraint_robust_scale = rotation_robust_scale;
            const float rotation_constraint_weight = this->params_.rotation_constraint.weight;

            // reduction
            detail::LinearizedStorage* dev_ptr = this->linearized_on_device_->device_ptr();
            auto sum_H0 = sycl::reduction(&dev_ptr->H0, sycl::plus<sycl::float16>(),
                                          {sycl::property::reduction::initialize_to_identity{}});
            auto sum_H1 = sycl::reduction(&dev_ptr->H1, sycl::plus<sycl::float16>(),
                                          {sycl::property::reduction::initialize_to_identity{}});
            auto sum_H2 = sycl::reduction(&dev_ptr->H2, sycl::plus<sycl::float4>(),
                                          {sycl::property::reduction::initialize_to_identity{}});
            auto sum_b0 = sycl::reduction(&dev_ptr->b0, sycl::plus<sycl::float3>(),
                                          {sycl::property::reduction::initialize_to_identity{}});
            auto sum_b1 = sycl::reduction(&dev_ptr->b1, sycl::plus<sycl::float3>(),
                                          {sycl::property::reduction::initialize_to_identity{}});
            auto sum_error = sycl::reduction(&dev_ptr->error, sycl::plus<float>(),
                                             {sycl::property::reduction::initialize_to_identity{}});
            auto sum_inlier = sycl::reduction(&dev_ptr->inlier, sycl::plus<uint32_t>(),
                                              {sycl::property::reduction::initialize_to_identity{}});

            // wait for knn search
            h.depends_on(depends);

            h.parallel_for(                                                     //
                sycl::nd_range<1>(global_size, work_group_size),                // range
                sum_H0, sum_H1, sum_H2, sum_b0, sum_b1, sum_error, sum_inlier,  // reduction
                [=](sycl::nd_item<1> item, auto& sum_H0_arg, auto& sum_H1_arg, auto& sum_H2_arg, auto& sum_b0_arg,
                    auto& sum_b1_arg, auto& sum_error_arg, auto& sum_inlier_arg) {
                    const size_t index = item.get_global_id(0);
                    if (index >= N) return;

                    if (neighbors_distances_ptr[index] > max_corr_dist_squared) {
                        return;
                    }
                    const auto target_idx = neighbors_index_ptr[index];

                    const auto source_cov = source_cov_ptr ? source_cov_ptr[index] : Covariance::Identity();
                    const auto target_cov = target_cov_ptr ? target_cov_ptr[target_idx] : Covariance::Identity();

                    const auto target_normal = target_normal_ptr ? target_normal_ptr[target_idx] : Normal::Zero();

                    sycl::float16 total_H0;
                    sycl::float16 total_H1;
                    sycl::float4 total_H2;
                    sycl::float3 total_b0;
                    sycl::float3 total_b1;
                    float total_error = 0.0f;

                    // ICP term
                    {
                        float residual_norm = 0.0f;
                        float genz_weight = 1.0f;
                        const LinearizedKernelResult linearized =
                            kernel::linearize_geometry<reg>(cur_T,                                              //
                                                            source_ptr[index], source_cov,                      //
                                                            target_ptr[target_idx], target_cov, target_normal,  //
                                                            residual_norm,                                      //
                                                            genz_alpha, genz_weight, genz_planarity_threshold,
                                                            gicp_min_eigenvalue, gicp_max_eigenvalue);

                        // Apply robust kernel
                        const float robust_weight = robust::kernel::compute_weight<loss>(residual_norm, robust_scale);
                        const auto& [H0, H1, H2] = eigen_utils::to_sycl_vec(linearized.H);
                        const auto& [b0, b1] = eigen_utils::to_sycl_vec(linearized.b);
                        total_H0 = robust_weight * H0;
                        total_H1 = robust_weight * H1;
                        total_H2 = robust_weight * H2;
                        total_b0 = robust_weight * b0;
                        total_b1 = robust_weight * b1;

                        if constexpr (reg == RegType::GENZ) {
                            total_error =
                                genz_weight * robust::kernel::compute_error<loss>(residual_norm, robust_scale);
                        } else {
                            total_error = robust::kernel::compute_error<loss>(residual_norm, robust_scale);
                        }
                    }

                    // Rotation constraint term
                    if (rotation_constraint_enable) {
                        const LinearizedKernelResult linearized_rot =
                            kernel::linearize_rotation_constraint(source_cov, target_cov, cur_T);
                        const float residual_norm_rot =
                            kernel::residual_norm_from_squared_error(linearized_rot.squared_error);
                        const float robust_weight_rot =
                            robust::kernel::compute_weight<loss>(residual_norm_rot, rotation_constraint_robust_scale);

                        const auto& [H0_rot, H1_rot, H2_rot] = eigen_utils::to_sycl_vec(linearized_rot.H);
                        const auto& [b0_rot, b1_rot] = eigen_utils::to_sycl_vec(linearized_rot.b);

                        total_H0 += rotation_constraint_weight * robust_weight_rot * H0_rot;
                        total_H1 += rotation_constraint_weight * robust_weight_rot * H1_rot;
                        total_H2 += rotation_constraint_weight * robust_weight_rot * H2_rot;
                        total_b0 += rotation_constraint_weight * robust_weight_rot * b0_rot;
                        total_b1 += rotation_constraint_weight * robust_weight_rot * b1_rot;
                        total_error +=
                            rotation_constraint_weight *
                            robust::kernel::compute_error<loss>(residual_norm_rot, rotation_constraint_robust_scale);
                    }

                    // Reduction on device
                    {
                        sum_H0_arg += total_H0;
                        sum_H1_arg += total_H1;
                        sum_H2_arg += total_H2;
                        sum_b0_arg += total_b0;
                        sum_b1_arg += total_b1;
                        sum_error_arg += total_error;
                        ++sum_inlier_arg;
                    }
                });
        });
        return events;
    }

    LinearizedResult linearize(const PointCloudShared& source, const PointCloudShared& target,
                               const Eigen::Matrix4f transT, float robust_scale, float rotation_robust_scale,
                               const std::vector<sycl::event>& depends) {
        auto events = this->dispatch([&]<RegType reg, robust::RobustLossType loss>() {
            return this->linearize_parallel_reduction_async<reg, loss>(source, target, transT, robust_scale,
                                                                       rotation_robust_scale, depends);
        });

        this->linearized_on_device_->sync_to_host_async(events.evs).wait_and_throw();
        return this->linearized_on_device_->toCPU(0);
    }

    template <RegType reg, robust::RobustLossType loss>
    sycl_utils::events compute_error_parallel_reduction_async(
        const PointCloudShared& source, const PointCloudShared& target,
        const knn::KNNResult& knn_results, const Eigen::Matrix4f transT,
        float robust_scale, float rotation_robust_scale, float* error_ptr,
        uint32_t* inlier_ptr, bool init_to_identity) const {
        // The robust_scale argument ensures error reduction uses the caller-provided loss scale.
        sycl_utils::events events;
        auto event = this->queue_.ptr->submit([&](sycl::handler& h) {
            const size_t N = source.size();

            const size_t work_group_size = this->queue_.get_work_group_size_for_parallel_reduction();
            const size_t global_size = this->queue_.get_global_size_for_parallel_reduction(N);

            // convert to sycl::float4
            const auto cur_T = eigen_utils::to_sycl_vec(transT);

            // get pointers
            // input
            const auto source_ptr = source.points_ptr();
            const auto source_cov_ptr = source.has_cov() ? source.covs_ptr() : nullptr;
            const auto source_normal_ptr = source.has_normal() ? source.normals_ptr() : nullptr;
            const auto target_ptr = target.points_ptr();
            const auto target_cov_ptr = target.has_cov() ? target.covs_ptr() : nullptr;
            const auto target_normal_ptr = target.has_normal() ? target.normals_ptr() : nullptr;

            const auto neighbors_index_ptr = knn_results.indices->data();
            const auto neighbors_distances_ptr = knn_results.distances->data();

            const float max_corr_dist_squared =
                this->params_.max_correspondence_distance * this->params_.max_correspondence_distance;

            const float genz_alpha = this->genz_alpha_;
            const float genz_planarity_threshold = this->params_.genz.planarity_threshold;
            const float gicp_min_eigenvalue = this->params_.gicp.min_eigenvalue;
            const float gicp_max_eigenvalue = this->params_.gicp.max_eigenvalue;

            const bool rotation_constraint_enable = this->params_.rotation_constraint.enable;
            const float rotation_constraint_robust_scale = rotation_robust_scale;
            const float rotation_constraint_weight = this->params_.rotation_constraint.weight;

            // output
            auto sum_error = init_to_identity
                                 ? sycl::reduction(error_ptr, sycl::plus<float>(),
                                                   {sycl::property::reduction::initialize_to_identity{}})
                                 : sycl::reduction(error_ptr, sycl::plus<float>());
            auto sum_inlier = init_to_identity
                                  ? sycl::reduction(inlier_ptr, sycl::plus<uint32_t>(),
                                                    {sycl::property::reduction::initialize_to_identity{}})
                                  : sycl::reduction(inlier_ptr, sycl::plus<uint32_t>());

            h.parallel_for(                                       //
                sycl::nd_range<1>(global_size, work_group_size),  // range
                sum_error, sum_inlier,                            // reduction
                [=](sycl::nd_item<1> item, auto& sum_error_arg, auto& sum_inlier_arg) {
                    const size_t index = item.get_global_id(0);
                    if (index >= N) return;

                    if (neighbors_distances_ptr[index] > max_corr_dist_squared) {
                        return;
                    }
                    const auto target_idx = neighbors_index_ptr[index];
                    const auto source_cov = source_cov_ptr ? source_cov_ptr[index] : Covariance::Identity();
                    const auto target_cov = target_cov_ptr ? target_cov_ptr[target_idx] : Covariance::Identity();
                    const auto target_normal = target_normal_ptr ? target_normal_ptr[target_idx] : Normal::Zero();

                    float total_error = 0.0f;
                    // ICP term
                    {
                        float genz_weight = 1.0f;
                        const float squared_error = kernel::calculate_geometry_error<reg>(
                            cur_T,                                              //
                            source_ptr[index], source_cov,                      // source
                            target_ptr[target_idx], target_cov, target_normal,  // target
                            genz_alpha, genz_weight, genz_planarity_threshold, gicp_min_eigenvalue,
                            gicp_max_eigenvalue);
                        const float residual_norm = kernel::residual_norm_from_squared_error(squared_error);

                        // Apply robust kernel
                        if constexpr (reg == RegType::GENZ) {
                            total_error =
                                genz_weight * robust::kernel::compute_error<loss>(residual_norm, robust_scale);
                        } else {
                            total_error = robust::kernel::compute_error<loss>(residual_norm, robust_scale);
                        }
                    }

                    // Rotation constraint term
                    if (rotation_constraint_enable) {
                        const float squared_error_rot =
                            kernel::calculate_rotation_constraint_error(source_cov, target_cov, cur_T);
                        const float residual_norm_rot =
                            kernel::residual_norm_from_squared_error(squared_error_rot);
                        total_error +=
                            rotation_constraint_weight *
                            robust::kernel::compute_error<loss>(residual_norm_rot, rotation_constraint_robust_scale);
                    }

                    // Reduction
                    {
                        sum_error_arg += total_error;
                        ++sum_inlier_arg;
                    }
                });
        });
        events += event;
        return events;
    }

    std::tuple<float, uint32_t> compute_error(const PointCloudShared& source, const PointCloudShared& target,
                                              const knn::KNNResult& knn_results, const Eigen::Matrix4f transT,
                                              float robust_scale, float rotation_robust_scale) const {
        std::lock_guard<std::mutex> lock(*this->error_mutex_);
        detail::ErrorInlierStorage* dev_ptr = this->error_buf_.device_ptr();
        auto events = this->dispatch([&]<RegType reg, robust::RobustLossType loss>() {
            return this->compute_error_parallel_reduction_async<reg, loss>(
                source, target, knn_results, transT, robust_scale, rotation_robust_scale,
                &dev_ptr->error, &dev_ptr->inlier, true);
        });
        this->error_buf_.sync_to_host_async(1, events.evs).wait_and_throw();
        const auto& host = this->error_buf_.host_ptr()[0];
        return {host.error, host.inlier};
    }

    bool solve_linear_system(const Eigen::Matrix<float, 6, 6>& H, const Eigen::Vector<float, 6>& b,
                             Eigen::Vector<float, 6>& solution,
                             const Eigen::Matrix<float, 6, 6>& solution_projector =
                                 Eigen::Matrix<float, 6, 6>::Identity()) const {
        Eigen::LDLT<Eigen::Matrix<float, 6, 6>> ldlt;
        ldlt.compute(H);
        if (ldlt.info() == Eigen::Success) {
            solution = solution_projector * ldlt.solve(-b);
            return true;
        }
        solution.setZero();
        return false;
    }

    void optimize_gauss_newton(RegistrationResult& result, const LinearizedResult& linearized_result,
                               size_t iter) const {
        Eigen::Vector<float, 6> delta;
        const bool success = this->solve_linear_system(
            linearized_result.H + this->params_.gn.lambda * Eigen::Matrix<float, 6, 6>::Identity(), linearized_result.b,
            delta, linearized_result.solution_projector);
        if (success) {
            result.converged = this->is_converged(delta);
        } else {
            result.converged = false;
        }
        result.T = result.T * Eigen::Isometry3f(eigen_utils::lie::se3_exp(delta));
        result.iterations = iter;
        result.H = linearized_result.H;
        result.b = linearized_result.b;
        result.error = linearized_result.error;  // previous pose error
        result.inlier = linearized_result.inlier;

        if (this->params_.verbose) {
            std::cout << "iter [" << iter << "] ";
            std::cout << "error: " << result.error << ", ";
            std::cout << "inlier: " << result.inlier << ", ";
            std::cout << "dt: " << delta.tail<3>().norm() << ", ";
            std::cout << "dr: " << delta.head<3>().norm() << std::endl;
        }
    }

    bool optimize_levenberg_marquardt(const PointCloudShared& source, const PointCloudShared& target,
                                      RegistrationResult& result, const LinearizedResult& linearized_result,
                                      float& lambda, size_t iter, float robust_scale,
                                      float rotation_robust_scale) const {
        const auto& H = linearized_result.H;
        const auto& g = linearized_result.b;
        const float current_error = linearized_result.error;

        bool updated = false;
        float last_error = std::numeric_limits<float>::max();

        Eigen::Vector<float, 6> delta;
        for (size_t i = 0; i < this->params_.lm.max_inner_iterations; ++i) {
            const bool success =
                this->solve_linear_system(H + lambda * Eigen::Matrix<float, 6, 6>::Identity(), g, delta,
                                          linearized_result.solution_projector);
            if (success) {
                result.converged = this->is_converged(delta);
            } else {
                result.converged = false;
            }
            const Eigen::Isometry3f new_T = result.T * Eigen::Isometry3f(eigen_utils::lie::se3_exp(delta));

            const auto [new_gicp_error, inlier] = compute_error(source, target, this->neighbors_, new_T.matrix(),
                                                                robust_scale, rotation_robust_scale);
            const float new_error = new_gicp_error + this->map_prior_.prior_error(new_T);

            if (this->params_.verbose) {
                std::cout << "iter [" << iter << "] ";
                std::cout << "inner: " << i << ", ";
                std::cout << "lambda: " << lambda << ", ";
                std::cout << "error: " << new_error << ", ";
                std::cout << "inlier: " << inlier << ", ";
                std::cout << "dt: " << delta.tail<3>().norm() << ", ";
                std::cout << "dr: " << delta.head<3>().norm() << std::endl;
            }
            if (new_error <= current_error) {
                result.converged = this->is_converged(delta);
                result.T = new_T;
                result.error = new_error;
                result.inlier = inlier;
                updated = true;

                lambda = std::clamp(lambda / this->params_.lm.lambda_factor, this->params_.lm.min_lambda,
                                    this->params_.lm.max_lambda);

                break;
            } else if (std::fabs(new_error - last_error) <= 1e-6f) {
                result.converged = this->is_converged(delta);
                result.T = new_T;
                result.error = new_error;
                result.inlier = inlier;
                updated = false;

                break;
            } else {
                lambda = std::clamp(lambda * this->params_.lm.lambda_factor, this->params_.lm.min_lambda,
                                    this->params_.lm.max_lambda);
            }
            last_error = new_error;
        }

        result.iterations = iter;
        result.H = H;
        result.b = g;
        return updated;
    }

    bool optimize_powell_dogleg(const PointCloudShared& source, const PointCloudShared& target,
                                RegistrationResult& result, const LinearizedResult& linearized_result,
                                float& trust_region_radius, size_t iter, float robust_scale,
                                float rotation_robust_scale) const {
        bool updated = false;
        const auto& H = linearized_result.H;
        const auto& g = linearized_result.b;
        const float current_error = linearized_result.error;

        result.H = H;
        result.b = g;
        result.error = current_error;
        result.inlier = linearized_result.inlier;
        result.iterations = iter;

        const auto clamp_radius = [&](float radius) {
            return std::clamp(radius, this->params_.dogleg.min_trust_region_radius,
                              this->params_.dogleg.max_trust_region_radius);
        };

        trust_region_radius = clamp_radius(trust_region_radius);

        // Step geometry is shared with the 15-DOF LIO solver (dogleg_step.hpp).
        const DoglegStep<6> dl = compute_dogleg_step<6>(H, g, trust_region_radius);
        const Eigen::Vector<float, 6> p_dl = linearized_result.solution_projector * dl.p;
        const float step_norm = p_dl.norm();
        const float predicted_reduction = -(g.dot(p_dl) + 0.5f * p_dl.dot(H * p_dl));

        if (predicted_reduction <= 0.0f) {
            trust_region_radius = clamp_radius(trust_region_radius * this->params_.dogleg.gamma_decrease);
            return updated;
        }

        const Eigen::Isometry3f new_T = result.T * Eigen::Isometry3f(eigen_utils::lie::se3_exp(p_dl));
        const auto [new_gicp_error, inlier] =
            compute_error(source, target, this->neighbors_, new_T.matrix(), robust_scale, rotation_robust_scale);
        const float new_error = new_gicp_error + this->map_prior_.prior_error(new_T);

        const float actual_reduction = current_error - new_error;
        const float rho = actual_reduction / predicted_reduction;

        if (this->params_.verbose) {
            std::cout << "iter [" << iter << "] ";
            std::cout << "radius: " << trust_region_radius << ", ";
            std::cout << "rho: " << rho << ", ";
            std::cout << "error: " << new_error << ", ";
            std::cout << "inlier: " << inlier << ", ";
            std::cout << "dt: " << p_dl.tail<3>().norm() << ", ";
            std::cout << "dr: " << p_dl.head<3>().norm() << std::endl;
        }

        if (rho < this->params_.dogleg.eta1) {
            trust_region_radius = clamp_radius(trust_region_radius * this->params_.dogleg.gamma_decrease);
            return updated;
        }

        result.converged = this->is_converged(p_dl);
        result.T = new_T;
        result.error = new_error;
        result.inlier = inlier;
        updated = true;

        if (rho > this->params_.dogleg.eta2 && step_norm >= trust_region_radius * 0.99f) {
            trust_region_radius = clamp_radius(trust_region_radius * this->params_.dogleg.gamma_increase);
        }

        return updated;
    }
};

}  // namespace registration

}  // namespace algorithms

}  // namespace sycl_points
