#pragma once

#include <limits>

#include "sycl_points/algorithms/knn/result.hpp"
#include "sycl_points/points/point_cloud.hpp"


namespace sycl_points {

namespace algorithms {

namespace knn {

/// @brief KNN search base class
class KNNBase {
public:
    /// @brief async kNN search (defaults to unsorted for k > 1)
    /// @param queries query points
    /// @param k number of nearest neighbors to search
    /// @param result Search result
    /// @param depends depends sycl events
    /// @param transT Transform matrix applied to query points
    /// @param sorted whether to sort neighbors by ascending distance (default: false)
    /// @return knn search event
    virtual sycl_utils::events knn_search_async(const PointCloudShared& queries, const size_t k, KNNResult& result,
                                                const std::vector<sycl::event>& depends = std::vector<sycl::event>(),
                                                const TransformMatrix& transT = TransformMatrix::Identity(),
                                                bool sorted = false) const = 0;

    /// @brief async kNN search with explicit sort option
    /// @param queries query points
    /// @param k number of nearest neighbors to search
    /// @param result Search result
    /// @param sorted whether to sort neighbors by ascending distance
    /// @return knn search event
    sycl_utils::events knn_search_async(const PointCloudShared& queries, const size_t k, KNNResult& result,
                                        bool sorted) const {
        return knn_search_async(queries, k, result, std::vector<sycl::event>(), TransformMatrix::Identity(), sorted);
    }

    /// @brief kNN search (defaults to unsorted for k > 1)
    /// @param queries query points
    /// @param k number of nearest neighbors to search
    /// @param depends depends sycl events
    /// @param transT Transform matrix applied to query points
    /// @param sorted whether to sort neighbors by ascending distance (default: false)
    /// @return knn search result
    KNNResult knn_search(const PointCloudShared& queries, const size_t k,
                         const std::vector<sycl::event>& depends = std::vector<sycl::event>(),
                         const TransformMatrix& transT = TransformMatrix::Identity(),
                         bool sorted = false) const {
        KNNResult result;
        knn_search_async(queries, k, result, depends, transT, sorted).wait_and_throw();
        return result;
    }

    /// @brief kNN search with explicit sort option
    /// @param queries query points
    /// @param k number of nearest neighbors to search
    /// @param sorted whether to sort neighbors by ascending distance
    /// @return knn search result
    KNNResult knn_search(const PointCloudShared& queries, const size_t k, bool sorted) const {
        return knn_search(queries, k, std::vector<sycl::event>(), TransformMatrix::Identity(), sorted);
    }

    /// @brief async nearest neighbor search
    /// @param queries query points
    /// @param result Search result. Implementations that enforce `max_distance` (e.g. KDTree, Octree) set
    ///               `indices[i] = -1` and `distances[i] = std::numeric_limits<float>::max()` when no neighbor
    ///               is found within `max_distance`. The base fallback ignores `max_distance` and delegates to
    ///               `knn_search_async(queries, 1, result, depends, transT)`.
    /// @param depends depends sycl events
    /// @param transT Transform matrix applied to query points
    /// @param max_distance Optional maximum search distance (infinity/negative for unbounded search)
    /// @return knn search event
    virtual sycl_utils::events nearest_neighbor_search_async(
        const PointCloudShared& queries, KNNResult& result,
        const std::vector<sycl::event>& depends = std::vector<sycl::event>(),
        const TransformMatrix& transT = TransformMatrix::Identity(),
        float max_distance = std::numeric_limits<float>::infinity()) const {
        (void)max_distance;
        return knn_search_async(queries, 1, result, depends, transT);
    }

    /// @brief nearest neighbor search
    /// @param queries query points
    /// @param result Search result
    /// @param depends depends sycl events
    /// @param transT Transform matrix applied to query points
    /// @param max_distance Optional maximum search distance (infinity for unbounded search)
    void nearest_neighbor_search(const PointCloudShared& queries, KNNResult& result,
                                 const std::vector<sycl::event>& depends = std::vector<sycl::event>(),
                                 const TransformMatrix& transT = TransformMatrix::Identity(),
                                 float max_distance = std::numeric_limits<float>::infinity()) const {
        nearest_neighbor_search_async(queries, result, depends, transT, max_distance).wait_and_throw();
    }
};

}  // namespace knn

}  // namespace algorithms

}  // namespace sycl_points
