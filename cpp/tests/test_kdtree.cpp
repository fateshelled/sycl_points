#include <gtest/gtest.h>

#include <algorithm>
#include <limits>
#include <random>
#include <vector>

#include "sycl_points/algorithms/feature/covariance.hpp"
#include "sycl_points/algorithms/knn/bruteforce.hpp"
#include "sycl_points/algorithms/knn/kdtree.hpp"
#include "sycl_points/points/point_cloud.hpp"
#include "sycl_points/utils/sycl_utils.hpp"

class KDTreeTest : public ::testing::Test {
protected:
    sycl_points::sycl_utils::DeviceQueue::Ptr queue;
    sycl_points::PointCloudShared::Ptr target_cloud;
    sycl_points::PointCloudShared::Ptr query_cloud;
    std::shared_ptr<sycl_points::algorithms::knn::KDTree> kdtree;

    // Parameters for testing
    const size_t num_target_points = 1000;
    const size_t num_query_points = 100;
    const float point_range = 10.0f;
    const size_t random_seed = 1234;
    std::mt19937 gen;

    void SetUp() override {
        try {
            // set random seed
            gen.seed(random_seed);

            // Setup SYCL device
            sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
            queue = std::make_shared<sycl_points::sycl_utils::DeviceQueue>(device);
            std::cout << "Using device: " << device.get_info<sycl::info::device::name>() << std::endl;

            // Generate random point clouds
            target_cloud = std::make_shared<sycl_points::PointCloudShared>(*queue);
            query_cloud = std::make_shared<sycl_points::PointCloudShared>(*queue);

            // Generate target point cloud
            sycl_points::PointCloudCPU target_cpu;
            target_cpu.points->resize(num_target_points);
            generateRandomPoints(target_cpu.points, num_target_points, point_range);

            // Generate query point cloud
            sycl_points::PointCloudCPU query_cpu;
            query_cpu.points->resize(num_query_points);
            generateRandomPoints(query_cpu.points, num_query_points, point_range);

            // Create shared point clouds from CPU point clouds
            *target_cloud = sycl_points::PointCloudShared(*queue, target_cpu);
            *query_cloud = sycl_points::PointCloudShared(*queue, query_cpu);

            // Build KDTree
            kdtree = sycl_points::algorithms::knn::KDTree::build(*queue, *target_cloud);

        } catch (const sycl::exception& e) {
            std::cerr << "SYCL exception caught: " << e.what() << std::endl;
            FAIL() << "Failed to initialize SYCL device";
        }
    }

    void TearDown() override {
        // Cleanup
    }

    // Helper function to generate random point clouds
    void generateRandomPoints(std::shared_ptr<sycl_points::PointContainerCPU> points, size_t num_points, float range) {
        std::uniform_real_distribution<float> dist(-range, range);

        for (size_t i = 0; i < num_points; ++i) {
            (*points)[i] = sycl_points::PointType(dist(gen), dist(gen), dist(gen), 1.0f);
        }
    }

    // Helper function to compare radius search results
    void compareRadiusResults(const sycl_points::algorithms::knn::KNNResult& kdtree_result,
                              const sycl_points::algorithms::knn::KNNResult& bruteforce_result, size_t max_k,
                              float epsilon = 1e-4f) {
        ASSERT_EQ(kdtree_result.query_size, bruteforce_result.query_size);
        ASSERT_EQ(kdtree_result.k, bruteforce_result.k);

        for (size_t i = 0; i < kdtree_result.query_size; ++i) {
            std::vector<std::pair<float, int32_t>> sorted_kdtree;
            std::vector<std::pair<float, int32_t>> sorted_bruteforce;

            // Create pairs of indices and distances
            for (size_t j = 0; j < max_k; ++j) {
                sorted_kdtree.push_back(
                    {(*kdtree_result.distances)[i * max_k + j], (*kdtree_result.indices)[i * max_k + j]});
                sorted_bruteforce.push_back(
                    {(*bruteforce_result.distances)[i * max_k + j], (*bruteforce_result.indices)[i * max_k + j]});
            }

            // Sort by distance (and by index in case of equal distances)
            auto comparator = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
                if (a.first < b.first) {
                    return true;
                }
                if (a.first > b.first) {
                    return false;
                }
                return a.second < b.second;
            };

            std::sort(sorted_kdtree.begin(), sorted_kdtree.end(), comparator);
            std::sort(sorted_bruteforce.begin(), sorted_bruteforce.end(), comparator);

            // Compare results
            size_t j = 0;
            while (j < max_k) {
                if (sorted_bruteforce[j].second < 0) {
                    EXPECT_EQ(sorted_kdtree[j].second, -1) << "Missing invalid index at query " << i << ", slot " << j;
                    EXPECT_EQ(sorted_kdtree[j].first, std::numeric_limits<float>::max())
                        << "Missing invalid distance at query " << i << ", slot " << j;
                    ++j;
                    continue;
                }

                const float group_distance = sorted_bruteforce[j].first;
                size_t group_end = j;
                while (group_end < max_k && sorted_bruteforce[group_end].second >= 0 &&
                       std::abs(sorted_bruteforce[group_end].first - group_distance) <= epsilon) {
                    ++group_end;
                }

                size_t kdtree_group_end = j;
                while (kdtree_group_end < max_k && sorted_kdtree[kdtree_group_end].second >= 0 &&
                       std::abs(sorted_kdtree[kdtree_group_end].first - group_distance) <= epsilon) {
                    ++kdtree_group_end;
                }

                EXPECT_EQ(kdtree_group_end - j, group_end - j)
                    << "Group size mismatch at query " << i << ", distance " << group_distance;

                std::vector<int32_t> bruteforce_indices;
                bruteforce_indices.reserve(group_end - j);
                for (size_t idx = j; idx < group_end; ++idx) {
                    bruteforce_indices.push_back(sorted_bruteforce[idx].second);
                }

                for (size_t idx = j; idx < kdtree_group_end; ++idx) {
                    EXPECT_NEAR(sorted_kdtree[idx].first, group_distance, epsilon)
                        << "Distance mismatch at query " << i << ", neighbor " << idx;

                    auto it =
                        std::find(bruteforce_indices.begin(), bruteforce_indices.end(), sorted_kdtree[idx].second);
                    EXPECT_TRUE(it != bruteforce_indices.end())
                        << "Index mismatch at query " << i << ", neighbor " << idx << ": " << sorted_kdtree[idx].second
                        << " not in brute-force tie group (distance " << group_distance << ")";
                    if (it != bruteforce_indices.end()) {
                        bruteforce_indices.erase(it);
                    }
                }

                j = group_end;
            }
        }
    }

    // Helper function to compute radius search results on host
    sycl_points::algorithms::knn::KNNResult bruteForceRadiusSearch(const sycl_points::PointCloudShared& queries,
                                                                   const sycl_points::PointCloudShared& targets,
                                                                   size_t max_k, float radius) {
        sycl_points::algorithms::knn::KNNResult result;
        result.allocate(*queue, queries.size(), max_k);

        const float radius_sq = radius * radius;
        const auto& query_points = *queries.points;
        const auto& target_points = *targets.points;

        for (size_t i = 0; i < queries.size(); ++i) {
            std::vector<std::pair<float, int32_t>> neighbors;
            neighbors.reserve(targets.size());
            for (size_t j = 0; j < targets.size(); ++j) {
                const auto diff = query_points[i] - target_points[j];
                const float dist_sq = diff.squaredNorm();
                if (dist_sq <= radius_sq) {
                    neighbors.emplace_back(dist_sq, static_cast<int32_t>(j));
                }
            }

            std::sort(neighbors.begin(), neighbors.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });

            for (size_t k = 0; k < max_k; ++k) {
                const size_t out_idx = i * max_k + k;
                if (k < neighbors.size()) {
                    (*result.distances)[out_idx] = neighbors[k].first;
                    (*result.indices)[out_idx] = neighbors[k].second;
                } else {
                    (*result.distances)[out_idx] = std::numeric_limits<float>::max();
                    (*result.indices)[out_idx] = -1;
                }
            }
        }

        return result;
    }

    // Helper function to compare KNN search results
    void compareKNNResults(const sycl_points::algorithms::knn::KNNResult& kdtree_result,
                           const sycl_points::algorithms::knn::KNNResult& bruteforce_result, size_t k,
                           float epsilon = 1e-4f) {
        ASSERT_EQ(kdtree_result.query_size, bruteforce_result.query_size);
        ASSERT_EQ(kdtree_result.k, bruteforce_result.k);

        for (size_t i = 0; i < kdtree_result.query_size; ++i) {
            std::vector<std::pair<float, int32_t>> sorted_kdtree;
            std::vector<std::pair<float, int32_t>> sorted_bruteforce;

            // Create pairs of indices and distances
            for (size_t j = 0; j < k; ++j) {
                sorted_kdtree.push_back({(*kdtree_result.distances)[i * k + j], (*kdtree_result.indices)[i * k + j]});
                sorted_bruteforce.push_back(
                    {(*bruteforce_result.distances)[i * k + j], (*bruteforce_result.indices)[i * k + j]});
            }

            // Sort by distance (and by index in case of equal distances)
            auto comparator = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
                if (a.first < b.first) {
                    return true;
                }
                if (a.first > b.first) {
                    return false;
                }
                return a.second < b.second;
            };

            std::sort(sorted_kdtree.begin(), sorted_kdtree.end(), comparator);
            std::sort(sorted_bruteforce.begin(), sorted_bruteforce.end(), comparator);

            // Compare results
            size_t j = 0;
            while (j < k) {
                const float group_distance = sorted_bruteforce[j].first;
                size_t group_end = j;
                while (group_end < k && std::abs(sorted_bruteforce[group_end].first - group_distance) <= epsilon) {
                    ++group_end;
                }

                size_t kdtree_group_end = j;
                while (kdtree_group_end < k &&
                       std::abs(sorted_kdtree[kdtree_group_end].first - group_distance) <= epsilon) {
                    ++kdtree_group_end;
                }

                EXPECT_EQ(kdtree_group_end - j, group_end - j)
                    << "Group size mismatch at query " << i << ", distance " << group_distance;

                std::vector<int32_t> bruteforce_indices;
                bruteforce_indices.reserve(group_end - j);
                for (size_t idx = j; idx < group_end; ++idx) {
                    bruteforce_indices.push_back(sorted_bruteforce[idx].second);
                }

                for (size_t idx = j; idx < kdtree_group_end; ++idx) {
                    EXPECT_NEAR(sorted_kdtree[idx].first, group_distance, epsilon)
                        << "Distance mismatch at query " << i << ", neighbor " << idx;

                    auto it =
                        std::find(bruteforce_indices.begin(), bruteforce_indices.end(), sorted_kdtree[idx].second);
                    EXPECT_TRUE(it != bruteforce_indices.end())
                        << "Index mismatch at query " << i << ", neighbor " << idx << ": " << sorted_kdtree[idx].second
                        << " not in brute-force tie group (distance " << group_distance << ")";
                    if (it != bruteforce_indices.end()) {
                        bruteforce_indices.erase(it);
                    }
                }

                j = group_end;
            }
        }
    }
};

// Basic KDTree kNN search test
TEST_F(KDTreeTest, BasicKNNSearch) {
    const size_t k = 5;

    // Run kNN search with KDTree
    auto kdtree_result = kdtree->knn_search(*query_cloud, k);

    // Confirm that the search is successful
    EXPECT_EQ(kdtree_result.query_size, num_query_points);
    EXPECT_EQ(kdtree_result.k, k);

    // Verify that results exist for all query points
    for (size_t i = 0; i < num_query_points; ++i) {
        for (size_t j = 0; j < k; ++j) {
            const size_t index = i * k + j;
            EXPECT_GE((*kdtree_result.indices)[index], 0);
            EXPECT_LT((*kdtree_result.indices)[index], num_target_points);
            EXPECT_GE((*kdtree_result.distances)[index], 0.0f);
        }
    }
}

TEST_F(KDTreeTest, AsyncCovarianceOperationsKeepInternalNeighborsAlive) {
    auto covariance_events = sycl_points::algorithms::covariance::estimate_async(*kdtree, *target_cloud, 10);
    EXPECT_EQ(covariance_events.keep_alive.size(), 2U);
    EXPECT_NO_THROW(covariance_events.wait_and_throw());
    EXPECT_EQ(target_cloud->covs->size(), target_cloud->size());

    auto robust_events = sycl_points::algorithms::covariance::estimate_robust_async(*kdtree, *target_cloud, 10);
    EXPECT_EQ(robust_events.keep_alive.size(), 2U);
    EXPECT_NO_THROW(robust_events.wait_and_throw());

    auto normal_events = sycl_points::algorithms::covariance::estimate_normals_async(*kdtree, *target_cloud, 10);
    EXPECT_EQ(normal_events.keep_alive.size(), 2U);
    EXPECT_NO_THROW(normal_events.wait_and_throw());
    EXPECT_EQ(target_cloud->normals->size(), target_cloud->size());
}

// Test comparing KDTree and brute force results
TEST_F(KDTreeTest, CompareWithBruteForce) {
    const std::vector<size_t> k_values = {1, 5, 10};

    for (size_t k : k_values) {
        // Run kNN search with KDTree
        auto kdtree_result = kdtree->knn_search(*query_cloud, k);

        // Run kNN search with brute force
        auto bruteforce_result =
            sycl_points::algorithms::knn::knn_search_bruteforce(*queue, *query_cloud, *target_cloud, k);

        // Compare results
        compareKNNResults(kdtree_result, bruteforce_result, k);

        std::cout << "KDTree and BruteForce match for k=" << k << std::endl;
    }
}

// Test with point clouds of various sizes
TEST_F(KDTreeTest, VariousSizePointClouds) {
    const std::vector<size_t> target_sizes = {10, 100, 500};
    const std::vector<size_t> query_sizes = {5, 20};
    const size_t k = 3;

    for (size_t target_size : target_sizes) {
        for (size_t query_size : query_sizes) {
            // Generate new point clouds
            sycl_points::PointCloudCPU target_cpu;
            target_cpu.points->resize(target_size);
            generateRandomPoints(target_cpu.points, target_size, point_range);

            sycl_points::PointCloudCPU query_cpu;
            query_cpu.points->resize(query_size);
            generateRandomPoints(query_cpu.points, query_size, point_range);

            auto test_target = sycl_points::PointCloudShared(*queue, target_cpu);
            auto test_query = sycl_points::PointCloudShared(*queue, query_cpu);

            // Build KDTree
            auto test_kdtree = sycl_points::algorithms::knn::KDTree::build(*queue, test_target);

            // Run kNN search with KDTree
            auto kdtree_result = test_kdtree->knn_search(test_query, k);

            // Run kNN search with brute force
            auto bruteforce_result =
                sycl_points::algorithms::knn::knn_search_bruteforce(*queue, test_query, test_target, k);

            // Compare results
            compareKNNResults(kdtree_result, bruteforce_result, k);

            std::cout << "Match for target_size=" << target_size << ", query_size=" << query_size << std::endl;
        }
    }
}

// Edge case: Single point
TEST_F(KDTreeTest, SinglePoint) {
    const size_t k = 1;

    // Generate a point cloud with a single point
    sycl_points::PointCloudCPU target_cpu;
    target_cpu.points->resize(1);
    (*target_cpu.points)[0] = sycl_points::PointType(0.0f, 0.0f, 0.0f, 1.0f);

    sycl_points::PointCloudCPU query_cpu;
    query_cpu.points->resize(1);
    (*query_cpu.points)[0] = sycl_points::PointType(1.0f, 1.0f, 1.0f, 1.0f);

    auto single_target = sycl_points::PointCloudShared(*queue, target_cpu);
    auto single_query = sycl_points::PointCloudShared(*queue, query_cpu);

    // Build KDTree
    auto single_kdtree = sycl_points::algorithms::knn::KDTree::build(*queue, single_target);

    // Run kNN search with KDTree
    auto kdtree_result = single_kdtree->knn_search(single_query, k);

    // Run kNN search with brute force
    auto bruteforce_result =
        sycl_points::algorithms::knn::knn_search_bruteforce(*queue, single_query, single_target, k);

    // Compare results
    compareKNNResults(kdtree_result, bruteforce_result, k);

    // Also check specific values
    EXPECT_EQ((*kdtree_result.indices)[0], 0);
    EXPECT_NEAR((*kdtree_result.distances)[0], 3.0f, 1e-6f);  // Distance is (1-0)^2 + (1-0)^2 + (1-0)^2 = 3
}

// Test accuracy with different k values
TEST_F(KDTreeTest, AccuracyWithDifferentK) {
    const std::vector<size_t> k_values = {1, 3, 5, 10, 20};

    for (size_t k : k_values) {
        // Run kNN search with KDTree
        auto kdtree_result = kdtree->knn_search(*query_cloud, k);

        // Run kNN search with brute force
        auto bruteforce_result =
            sycl_points::algorithms::knn::knn_search_bruteforce(*queue, *query_cloud, *target_cloud, k);

        // Compare results
        compareKNNResults(kdtree_result, bruteforce_result, k);

        std::cout << "Accuracy test passed for k=" << k << std::endl;
    }
}

// Performance test (large dataset)
TEST_F(KDTreeTest, PerformanceLargeDataset) {
    // This test only measures time, without verifying accuracy for large datasets
    const size_t large_target_size = 100000;  // Adjust as needed
    const size_t large_query_size = 100000;
    const size_t k = 10;

    // Generate large point clouds
    sycl_points::PointCloudCPU target_cpu;
    target_cpu.points->resize(large_target_size);
    generateRandomPoints(target_cpu.points, large_target_size, point_range);

    sycl_points::PointCloudCPU query_cpu;
    query_cpu.points->resize(large_query_size);
    generateRandomPoints(query_cpu.points, large_query_size, point_range);

    auto large_target = sycl_points::PointCloudShared(*queue, target_cpu);
    auto large_query = sycl_points::PointCloudShared(*queue, query_cpu);

    // Time measurement - KDTree construction
    auto build_start = std::chrono::high_resolution_clock::now();
    auto large_kdtree = sycl_points::algorithms::knn::KDTree::build(*queue, large_target);
    auto build_end = std::chrono::high_resolution_clock::now();
    auto build_duration = std::chrono::duration_cast<std::chrono::milliseconds>(build_end - build_start);

    // Time measurement - KDTree search
    auto kdtree_start = std::chrono::high_resolution_clock::now();
    auto kdtree_result = large_kdtree->knn_search(large_query, k);
    auto kdtree_end = std::chrono::high_resolution_clock::now();
    auto kdtree_duration = std::chrono::duration_cast<std::chrono::milliseconds>(kdtree_end - kdtree_start);

    // Time measurement - Brute force search
    auto bf_start = std::chrono::high_resolution_clock::now();
    auto bf_result = sycl_points::algorithms::knn::knn_search_bruteforce(*queue, large_query, large_target, k);
    auto bf_end = std::chrono::high_resolution_clock::now();
    auto bf_duration = std::chrono::duration_cast<std::chrono::milliseconds>(bf_end - bf_start);

    // Output results
    std::cout << "Performance test with " << large_target_size << " target points, " << large_query_size
              << " query points, k=" << k << ":\n";
    std::cout << "  KDTree build time: " << build_duration.count() << " ms\n";
    std::cout << "  KDTree search time: " << kdtree_duration.count() << " ms\n";
    std::cout << "  BruteForce search time: " << bf_duration.count() << " ms\n";
    std::cout << "  Speedup: " << (double)bf_duration.count() / kdtree_duration.count() << "x\n";

    // Also verify the results are correct
    compareKNNResults(kdtree_result, bf_result, k);
}

TEST_F(KDTreeTest, Rebuild) {
    const size_t k = 10;
    const float radius = 5.0f;

    auto make_cloud = [&](size_t n) {
        if (n == 0) {
            return sycl_points::PointCloudShared(*queue);
        }
        sycl_points::PointCloudCPU cpu;
        cpu.points->resize(n);
        generateRandomPoints(cpu.points, n, point_range);
        return sycl_points::PointCloudShared(*queue, cpu);
    };

    const std::vector<size_t> sizes = {1000, 200, 1500};
    std::vector<sycl_points::PointCloudShared> clouds;
    clouds.reserve(sizes.size());
    for (size_t n : sizes) {
        clouds.push_back(make_cloud(n));
    }

    sycl_points::algorithms::knn::KDTree tree(*queue);
    const sycl_points::PointCloudShared* prev_cloud = query_cloud.get();

    auto verify_non_empty = [&](const sycl_points::PointCloudShared& current,
                                const sycl_points::PointCloudShared& cross_query) {
        // Self kNN (exercises SpatialOrder dispatch)
        const auto self_res = tree.knn_search(current, k);
        const auto self_bf = sycl_points::algorithms::knn::knn_search_bruteforce(*queue, current, current, k);
        compareKNNResults(self_res, self_bf, k);

        // Cross kNN (verifies source_points_addr_ updates when querying with previous target)
        const auto cross_res = tree.knn_search(cross_query, k);
        const auto cross_bf = sycl_points::algorithms::knn::knn_search_bruteforce(*queue, cross_query, current, k);
        compareKNNResults(cross_res, cross_bf, k);

        // Radius search
        sycl_points::algorithms::knn::KNNResult rad_res;
        tree.radius_search_async(cross_query, k, radius, rad_res).wait_and_throw();
        const auto rad_bf = bruteForceRadiusSearch(cross_query, current, k, radius);
        compareRadiusResults(rad_res, rad_bf, k);
    };

    for (const auto& cloud : clouds) {
        tree.rebuild(cloud);
        verify_non_empty(cloud, *prev_cloud);
        prev_cloud = &cloud;
    }

    // Rebuild with 0 points
    const auto empty_cloud = make_cloud(0);
    tree.rebuild(empty_cloud);

    const auto empty_knn = tree.knn_search(clouds.back(), k);
    ASSERT_EQ(empty_knn.query_size, clouds.back().size());
    ASSERT_EQ(empty_knn.k, k);
    for (size_t i = 0; i < empty_knn.query_size * k; ++i) {
        EXPECT_EQ((*empty_knn.indices)[i], -1);
    }

    sycl_points::algorithms::knn::KNNResult empty_rad;
    tree.radius_search_async(clouds.back(), k, radius, empty_rad).wait_and_throw();
    ASSERT_EQ(empty_rad.query_size, clouds.back().size());
    ASSERT_EQ(empty_rad.k, k);
    for (size_t i = 0; i < empty_rad.query_size * k; ++i) {
        EXPECT_EQ((*empty_rad.indices)[i], -1);
    }

    // Rebuild back to non-empty after 0-point rebuild
    const auto final_cloud = make_cloud(500);
    tree.rebuild(final_cloud);
    verify_non_empty(final_cloud, clouds.back());
}

TEST_F(KDTreeTest, RadiusSearchMatchesBruteForce) {
    const size_t max_k = 10;
    const float radius = 5.0f;

    sycl_points::algorithms::knn::KNNResult kdtree_result;
    kdtree->radius_search_async(*query_cloud, max_k, radius, kdtree_result).wait_and_throw();

    const auto bruteforce_result = bruteForceRadiusSearch(*query_cloud, *target_cloud, max_k, radius);

    compareRadiusResults(kdtree_result, bruteforce_result, max_k);
}

TEST_F(KDTreeTest, RadiusSearchFillsInvalidEntries) {
    const size_t max_k = 5;
    const float radius = 0.05f;

    sycl_points::PointCloudCPU target_cpu;
    target_cpu.points->resize(3);
    (*target_cpu.points)[0] = sycl_points::PointType(0.0f, 0.0f, 0.0f, 1.0f);
    (*target_cpu.points)[1] = sycl_points::PointType(10.0f, 0.0f, 0.0f, 1.0f);
    (*target_cpu.points)[2] = sycl_points::PointType(0.0f, 10.0f, 0.0f, 1.0f);

    sycl_points::PointCloudCPU query_cpu;
    query_cpu.points->resize(2);
    (*query_cpu.points)[0] = sycl_points::PointType(0.01f, 0.0f, 0.0f, 1.0f);
    (*query_cpu.points)[1] = sycl_points::PointType(20.0f, 20.0f, 0.0f, 1.0f);

    auto small_target = sycl_points::PointCloudShared(*queue, target_cpu);
    auto small_query = sycl_points::PointCloudShared(*queue, query_cpu);
    auto small_kdtree = sycl_points::algorithms::knn::KDTree::build(*queue, small_target);

    sycl_points::algorithms::knn::KNNResult kdtree_result;
    small_kdtree->radius_search_async(small_query, max_k, radius, kdtree_result).wait_and_throw();

    const auto bruteforce_result = bruteForceRadiusSearch(small_query, small_target, max_k, radius);
    compareRadiusResults(kdtree_result, bruteforce_result, max_k);
}

TEST_F(KDTreeTest, BuildWithCustomThreadCounts) {
    const size_t n = 5000;
    const size_t q_size = 200;
    const size_t k = 10;

    sycl_points::PointCloudCPU target_cpu;
    target_cpu.points->resize(n);
    generateRandomPoints(target_cpu.points, n, point_range);

    sycl_points::PointCloudCPU query_cpu;
    query_cpu.points->resize(q_size);
    generateRandomPoints(query_cpu.points, q_size, point_range);

    const sycl_points::PointCloudShared target(*queue, target_cpu);
    const sycl_points::PointCloudShared query(*queue, query_cpu);
    const auto bf_result = sycl_points::algorithms::knn::knn_search_bruteforce(*queue, query, target, k);

    sycl_points::algorithms::knn::KDTree reusable_tree(*queue);
    const std::vector<size_t> thread_counts = {0, 1, 2, 3, 4, 6, 8, 64};

    for (const size_t nt : thread_counts) {
        auto built_tree = sycl_points::algorithms::knn::KDTree::build(*queue, target, 16, nt);
        const auto built_res = built_tree->knn_search(query, k);
        compareKNNResults(built_res, bf_result, k);

        reusable_tree.rebuild(target, 16, nt);
        const auto rebuilt_res = reusable_tree.knn_search(query, k);
        compareKNNResults(rebuilt_res, bf_result, k);
    }
}

TEST_F(KDTreeTest, SortedOptionMatchesAscendingOrderAndUnsortedSet) {
    auto verify_sorted_order = [](const sycl_points::algorithms::knn::KNNResult& res, size_t k) {
        for (size_t i = 0; i < res.query_size; ++i) {
            bool seen_invalid = false;
            float prev_dist = -1.0f;
            for (size_t j = 0; j < k; ++j) {
                const int32_t idx = (*res.indices)[i * k + j];
                const float d = (*res.distances)[i * k + j];
                if (idx < 0) {
                    seen_invalid = true;
                    EXPECT_EQ(d, std::numeric_limits<float>::max());
                } else {
                    EXPECT_FALSE(seen_invalid) << "Valid entry after invalid slot at query " << i << ", slot " << j;
                    if (j > 0) {
                        EXPECT_LE(prev_dist, d) << "Distances not ascending at query " << i << ", slot " << j;
                    }
                    prev_dist = d;
                }
            }
        }
    };

    for (const size_t k : {size_t{10}, size_t{20}}) {
        const auto bf_cross = sycl_points::algorithms::knn::knn_search_bruteforce(*queue, *query_cloud, *target_cloud, k);
        const auto res_unsorted = kdtree->knn_search(*query_cloud, k);
        const auto res_sorted = kdtree->knn_search(*query_cloud, k, true);
        compareKNNResults(res_unsorted, bf_cross, k);
        compareKNNResults(res_sorted, bf_cross, k);
        verify_sorted_order(res_sorted, k);

        // Also test SpatialOrder + Sorted=true path
        const auto bf_self = sycl_points::algorithms::knn::knn_search_bruteforce(*queue, *target_cloud, *target_cloud, k);
        const auto self_sorted = kdtree->knn_search(*target_cloud, k, true);
        compareKNNResults(self_sorted, bf_self, k);
        verify_sorted_order(self_sorted, k);
    }

    // Test radius_search_async sorted=false (default) and sorted=true with partial fills
    const size_t max_k = 10;
    const float radius = 3.0f;
    const auto bf_rad = bruteForceRadiusSearch(*query_cloud, *target_cloud, max_k, radius);

    sycl_points::algorithms::knn::KNNResult rad_unsorted;
    kdtree->radius_search_async(*query_cloud, max_k, radius, rad_unsorted).wait_and_throw();
    compareRadiusResults(rad_unsorted, bf_rad, max_k);
    for (size_t i = 0; i < rad_unsorted.query_size; ++i) {
        bool seen_invalid = false;
        for (size_t j = 0; j < max_k; ++j) {
            if ((*rad_unsorted.indices)[i * max_k + j] < 0) {
                seen_invalid = true;
            } else {
                EXPECT_FALSE(seen_invalid) << "Unsorted radius result not packed at query " << i << ", slot " << j;
            }
        }
    }

    sycl_points::algorithms::knn::KNNResult rad_sorted;
    kdtree->radius_search_async(*query_cloud, max_k, radius, rad_sorted, true).wait_and_throw();
    compareRadiusResults(rad_sorted, bf_rad, max_k);
    verify_sorted_order(rad_sorted, max_k);
}

TEST_F(KDTreeTest, RadiusSearchRejectsNegativeAndNaNRadius) {
    sycl_points::PointCloudCPU target_cpu;
    target_cpu.points->push_back(sycl_points::PointType(0.0f, 0.0f, 0.0f, 1.0f));
    target_cpu.points->push_back(sycl_points::PointType(1.0f, 0.0f, 0.0f, 1.0f));
    sycl_points::PointCloudShared target_cloud(*queue, target_cpu);

    sycl_points::PointCloudCPU query_cpu;
    query_cpu.points->push_back(sycl_points::PointType(0.1f, 0.0f, 0.0f, 1.0f));
    sycl_points::PointCloudShared query_cloud(*queue, query_cpu);

    auto kdtree = sycl_points::algorithms::knn::KDTree::build(*queue, target_cloud);

    sycl_points::algorithms::knn::KNNResult res;
    EXPECT_THROW(kdtree->radius_search_async(query_cloud, 2, -1.0f, res), std::invalid_argument);
    EXPECT_THROW(kdtree->radius_search_async(query_cloud, 2, std::numeric_limits<float>::quiet_NaN(), res),
                 std::invalid_argument);
}

TEST_F(KDTreeTest, NearestNeighborSearchRespectsMaxDistance) {
    sycl_points::PointCloudCPU target_cpu;
    target_cpu.points->push_back(sycl_points::PointType(0.0f, 0.0f, 0.0f, 1.0f));
    target_cpu.points->push_back(sycl_points::PointType(5.0f, 0.0f, 0.0f, 1.0f));
    auto target = std::make_shared<sycl_points::PointCloudShared>(*queue, target_cpu);

    sycl_points::PointCloudCPU query_cpu;
    query_cpu.points->push_back(sycl_points::PointType(0.5f, 0.0f, 0.0f, 1.0f));   // dist = 0.5 -> hit
    query_cpu.points->push_back(sycl_points::PointType(2.0f, 0.0f, 0.0f, 1.0f));   // dist = 2.0 -> boundary hit
    query_cpu.points->push_back(sycl_points::PointType(2.5f, 0.0f, 0.0f, 1.0f));   // dist = 2.5 -> miss
    auto query = std::make_shared<sycl_points::PointCloudShared>(*queue, query_cpu);

    auto kdtree = sycl_points::algorithms::knn::KDTree::build(*queue, *target);
    sycl_points::algorithms::knn::KNNResult res;
    kdtree->nearest_neighbor_search(*query, res, {}, sycl_points::TransformMatrix::Identity(), 2.0f);

    ASSERT_EQ(res.indices->size(), 3U);
    EXPECT_EQ((*res.indices)[0], 0);
    EXPECT_NEAR((*res.distances)[0], 0.25f, 1e-5f);
    EXPECT_EQ((*res.indices)[1], 0);
    EXPECT_NEAR((*res.distances)[1], 4.0f, 1e-5f);
    EXPECT_EQ((*res.indices)[2], -1);
    EXPECT_EQ((*res.distances)[2], std::numeric_limits<float>::max());
}

