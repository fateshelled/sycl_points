#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "sycl_points/algorithms/filter/voxel_downsampling.hpp"
#include "sycl_points/algorithms/knn/bruteforce.hpp"
#include "sycl_points/algorithms/knn/kdtree.hpp"
#include "sycl_points/algorithms/knn/octree.hpp"
#include "sycl_points/algorithms/knn/result.hpp"
#include "sycl_points/io/point_cloud_reader.hpp"
#include "sycl_points/points/point_cloud.hpp"
#include "sycl_points/utils/sycl_utils.hpp"

namespace {

void generateRandomPoints(std::shared_ptr<sycl_points::PointContainerCPU> points, size_t num_points, float range,
                          std::mt19937& gen) {
    std::uniform_real_distribution<float> dist(-range, range);
    for (size_t i = 0; i < num_points; ++i) {
        (*points)[i] = sycl_points::PointType(dist(gen), dist(gen), dist(gen), 1.0f);
    }
}

void compareKNNResultsExact(const sycl_points::algorithms::knn::KNNResult& lhs,
                            const sycl_points::algorithms::knn::KNNResult& rhs, size_t k, float epsilon = 1e-4f) {
    ASSERT_EQ(lhs.query_size, rhs.query_size);
    ASSERT_EQ(lhs.k, rhs.k);

    for (size_t i = 0; i < lhs.query_size; ++i) {
        for (size_t j = 0; j < k; ++j) {
            const size_t offset = i * k + j;
            ASSERT_NEAR((*lhs.distances)[offset], (*rhs.distances)[offset], epsilon)
                << "Distance mismatch at query " << i << ", neighbor " << j;
            ASSERT_EQ((*lhs.indices)[offset], (*rhs.indices)[offset])
                << "Index mismatch at query " << i << ", neighbor " << j;
        }
    }
}

void compareKNNResults(const sycl_points::algorithms::knn::KNNResult& lhs,
                       const sycl_points::algorithms::knn::KNNResult& rhs, size_t k, float epsilon = 1e-4f) {
    ASSERT_EQ(lhs.query_size, rhs.query_size);
    ASSERT_EQ(lhs.k, rhs.k);

    std::vector<std::pair<float, int32_t>> lhs_entries(k);
    std::vector<std::pair<float, int32_t>> rhs_entries(k);
    auto entry_less = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        if (a.first != b.first) {
            return a.first < b.first;
        }
        return a.second < b.second;
    };

    for (size_t i = 0; i < lhs.query_size; ++i) {
        for (size_t j = 0; j < k; ++j) {
            const size_t offset = i * k + j;
            lhs_entries[j] = {(*lhs.distances)[offset], (*lhs.indices)[offset]};
            rhs_entries[j] = {(*rhs.distances)[offset], (*rhs.indices)[offset]};
        }
        std::sort(lhs_entries.begin(), lhs_entries.end(), entry_less);
        std::sort(rhs_entries.begin(), rhs_entries.end(), entry_less);

        for (size_t j = 0; j < k; ++j) {
            ASSERT_NEAR(lhs_entries[j].first, rhs_entries[j].first, epsilon)
                << "Distance mismatch at query " << i << ", sorted neighbor " << j;
            ASSERT_EQ(lhs_entries[j].second, rhs_entries[j].second)
                << "Index mismatch at query " << i << ", sorted neighbor " << j;
        }
    }
}

void verifyPackedValidSlots(const sycl_points::algorithms::knn::KNNResult& res, size_t k) {
    for (size_t i = 0; i < res.query_size; ++i) {
        bool seen_invalid = false;
        for (size_t j = 0; j < k; ++j) {
            const int32_t idx = (*res.indices)[i * k + j];
            const float d = (*res.distances)[i * k + j];
            if (idx < 0) {
                seen_invalid = true;
                EXPECT_EQ(idx, -1) << "Invalid index should be -1 at query " << i << ", slot " << j;
                EXPECT_EQ(d, std::numeric_limits<float>::max())
                    << "Invalid distance should be FLT_MAX at query " << i << ", slot " << j;
            } else {
                EXPECT_FALSE(seen_invalid) << "Valid entry after invalid slot at query " << i << ", slot " << j;
            }
        }
    }
}

void verifySortedOrder(const sycl_points::algorithms::knn::KNNResult& res, size_t k) {
    verifyPackedValidSlots(res, k);
    for (size_t i = 0; i < res.query_size; ++i) {
        float prev_dist = -1.0f;
        for (size_t j = 0; j < k; ++j) {
            const int32_t idx = (*res.indices)[i * k + j];
            const float d = (*res.distances)[i * k + j];
            if (idx >= 0) {
                if (j > 0) {
                    EXPECT_LE(prev_dist, d) << "Distances not ascending at query " << i << ", slot " << j;
                }
                prev_dist = d;
            }
        }
    }
}

std::filesystem::path locateDataFile(const std::string& relative_path) {
    const std::vector<std::filesystem::path> search_candidates = {
        std::filesystem::path(relative_path), std::filesystem::path("cpp") / relative_path,
        std::filesystem::path("..") / relative_path, std::filesystem::path("../..") / relative_path};
    for (const auto& candidate : search_candidates) {
        if (std::filesystem::exists(candidate)) {
            return std::filesystem::canonical(candidate);
        }
    }
    throw std::runtime_error("[locateDataFile] Unable to locate data file: " + relative_path);
}

}  // namespace

TEST(OctreeTest, CompareWithBruteForceInterfaceOnly) {
    try {
        const size_t num_target_points = 256;
        const size_t num_query_points = 64;
        const size_t k = 4;
        const float point_range = 10.0f;
        const float leaf_size = 0.1f;

        std::mt19937 gen(2024);

        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        sycl_points::PointCloudCPU target_cpu;
        target_cpu.points->resize(num_target_points);
        generateRandomPoints(target_cpu.points, num_target_points, point_range, gen);

        sycl_points::PointCloudCPU query_cpu;
        query_cpu.points->resize(num_query_points);
        generateRandomPoints(query_cpu.points, num_query_points, point_range, gen);

        sycl_points::PointCloudShared target_cloud(queue, target_cpu);
        sycl_points::PointCloudShared query_cloud(queue, query_cpu);

        auto octree = sycl_points::algorithms::knn::Octree::build(queue, target_cloud, leaf_size);
        auto octree_result = octree->knn_search(query_cloud, k);
        auto octree_sorted_result = octree->knn_search(query_cloud, k, true);
        auto bruteforce_result =
            sycl_points::algorithms::knn::knn_search_bruteforce(queue, query_cloud, target_cloud, k);

        compareKNNResults(octree_result, bruteforce_result, k);
        compareKNNResultsExact(octree_sorted_result, bruteforce_result, k);
        verifySortedOrder(octree_sorted_result, k);
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(OctreeTest, SortedOptionMatchesAscendingOrderAndUnsortedSet) {
    try {
        const size_t num_target_points = 256;
        const size_t num_query_points = 64;
        const float point_range = 10.0f;
        const float leaf_size = 0.1f;

        std::mt19937 gen(4242);

        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        sycl_points::PointCloudCPU target_cpu;
        target_cpu.points->resize(num_target_points);
        generateRandomPoints(target_cpu.points, num_target_points, point_range, gen);

        sycl_points::PointCloudCPU query_cpu;
        query_cpu.points->resize(num_query_points);
        generateRandomPoints(query_cpu.points, num_query_points, point_range, gen);

        sycl_points::PointCloudShared target_cloud(queue, target_cpu);
        sycl_points::PointCloudShared query_cloud(queue, query_cpu);

        auto octree = sycl_points::algorithms::knn::Octree::build(queue, target_cloud, leaf_size);

        for (const size_t k : {size_t{1}, size_t{10}, size_t{20}}) {
            const auto bf_result =
                sycl_points::algorithms::knn::knn_search_bruteforce(queue, query_cloud, target_cloud, k);
            const auto res_unsorted = octree->knn_search(query_cloud, k);
            const auto res_sorted = octree->knn_search(query_cloud, k, true);

            compareKNNResults(res_unsorted, bf_result, k);
            compareKNNResultsExact(res_sorted, bf_result, k);
            verifySortedOrder(res_sorted, k);
        }

        // Verify partial fills when target_size < k
        const size_t small_target_size = 5;
        const size_t partial_k = 10;
        sycl_points::PointCloudCPU small_target_cpu;
        small_target_cpu.points->resize(small_target_size);
        generateRandomPoints(small_target_cpu.points, small_target_size, point_range, gen);
        sycl_points::PointCloudShared small_target_cloud(queue, small_target_cpu);

        auto small_octree = sycl_points::algorithms::knn::Octree::build(queue, small_target_cloud, leaf_size);
        const auto partial_unsorted = small_octree->knn_search(query_cloud, partial_k);
        const auto partial_sorted = small_octree->knn_search(query_cloud, partial_k, true);

        verifyPackedValidSlots(partial_unsorted, partial_k);
        verifySortedOrder(partial_sorted, partial_k);
        compareKNNResults(partial_unsorted, partial_sorted, partial_k);

        for (size_t i = 0; i < num_query_points; ++i) {
            for (size_t j = 0; j < small_target_size; ++j) {
                EXPECT_GE((*partial_unsorted.indices)[i * partial_k + j], 0);
                EXPECT_GE((*partial_sorted.indices)[i * partial_k + j], 0);
            }
            for (size_t j = small_target_size; j < partial_k; ++j) {
                EXPECT_EQ((*partial_unsorted.indices)[i * partial_k + j], -1);
                EXPECT_EQ((*partial_unsorted.distances)[i * partial_k + j], std::numeric_limits<float>::max());
                EXPECT_EQ((*partial_sorted.indices)[i * partial_k + j], -1);
                EXPECT_EQ((*partial_sorted.distances)[i * partial_k + j], std::numeric_limits<float>::max());
            }
        }
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(OctreeTest, BenchmarkOctreeAgainstKDTree) {
    try {
        using Clock = std::chrono::high_resolution_clock;

        const float point_range = 50.0f;
        const float leaf_size = 0.1f;
        const size_t random_seed = 1337;
        const size_t benchmark_runs = 20;

        const std::vector<std::pair<size_t, size_t>> benchmark_cases = {
            {10000, 1000},
            {100000, 10000},
        };

        const std::vector<size_t> k_values = {1, 10};

        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        for (size_t case_index = 0; case_index < benchmark_cases.size(); ++case_index) {
            const auto [num_target_points, num_query_points] = benchmark_cases[case_index];
            std::mt19937 gen(random_seed + static_cast<unsigned int>(case_index));

            sycl_points::PointCloudCPU target_cpu;
            target_cpu.points->resize(num_target_points);
            generateRandomPoints(target_cpu.points, num_target_points, point_range, gen);

            sycl_points::PointCloudCPU query_cpu;
            query_cpu.points->resize(num_query_points);
            generateRandomPoints(query_cpu.points, num_query_points, point_range, gen);

            sycl_points::PointCloudShared target_cloud(queue, target_cpu);
            sycl_points::PointCloudShared query_cloud(queue, query_cpu);

            auto run_octree_iteration = [&](size_t knn_k) {
                const auto build_start = Clock::now();
                auto tree = sycl_points::algorithms::knn::Octree::build(queue, target_cloud, leaf_size);
                const auto build_end = Clock::now();
                const auto search_start = Clock::now();
                auto result = tree->knn_search(query_cloud, knn_k);
                const auto search_end = Clock::now();

                const double build_ms = std::chrono::duration<double, std::milli>(build_end - build_start).count();
                const double search_ms = std::chrono::duration<double, std::milli>(search_end - search_start).count();

                return std::make_tuple(build_ms, search_ms, result);
            };

            auto run_kdtree_iteration = [&](size_t knn_k) {
                const auto build_start = Clock::now();
                auto tree = sycl_points::algorithms::knn::KDTree::build(queue, target_cloud);
                const auto build_end = Clock::now();
                const auto search_start = Clock::now();
                auto result = tree->knn_search(query_cloud, knn_k);
                const auto search_end = Clock::now();

                const double build_ms = std::chrono::duration<double, std::milli>(build_end - build_start).count();
                const double search_ms = std::chrono::duration<double, std::milli>(search_end - search_start).count();

                return std::make_tuple(build_ms, search_ms, result);
            };

            for (const size_t k : k_values) {
                const auto warmup_octree = run_octree_iteration(k);
                const auto warmup_kdtree = run_kdtree_iteration(k);

                const auto& warmup_octree_result = std::get<2>(warmup_octree);
                const auto& warmup_kdtree_result = std::get<2>(warmup_kdtree);

                compareKNNResults(warmup_octree_result, warmup_kdtree_result, k);

                double total_octree_build_ms = 0.0;
                double total_octree_search_ms = 0.0;
                for (size_t run = 0; run < benchmark_runs; ++run) {
                    auto [build_ms, search_ms, result] = run_octree_iteration(k);
                    compareKNNResults(result, warmup_kdtree_result, k);
                    total_octree_build_ms += build_ms;
                    total_octree_search_ms += search_ms;
                }

                double total_kdtree_build_ms = 0.0;
                double total_kdtree_search_ms = 0.0;
                for (size_t run = 0; run < benchmark_runs; ++run) {
                    auto [build_ms, search_ms, result] = run_kdtree_iteration(k);
                    compareKNNResults(result, warmup_kdtree_result, k);
                    total_kdtree_build_ms += build_ms;
                    total_kdtree_search_ms += search_ms;
                }

                const double average_octree_build_ms = total_octree_build_ms / static_cast<double>(benchmark_runs);
                const double average_octree_search_ms = total_octree_search_ms / static_cast<double>(benchmark_runs);
                const double average_kdtree_build_ms = total_kdtree_build_ms / static_cast<double>(benchmark_runs);
                const double average_kdtree_search_ms = total_kdtree_search_ms / static_cast<double>(benchmark_runs);

                std::cout << "Benchmark case " << case_index + 1 << ": target_points=" << num_target_points
                          << ", query_points=" << num_query_points << ", k=" << k << std::endl;
                std::cout << "  Average Octree build time over " << benchmark_runs
                          << " runs: " << average_octree_build_ms << " ms" << std::endl;
                std::cout << "  Average Octree search time over " << benchmark_runs
                          << " runs: " << average_octree_search_ms << " ms" << std::endl;
                std::cout << "  Average KDTree build time over " << benchmark_runs
                          << " runs: " << average_kdtree_build_ms << " ms" << std::endl;
                std::cout << "  Average KDTree search time over " << benchmark_runs
                          << " runs: " << average_kdtree_search_ms << " ms" << std::endl;
            }
        }

        SUCCEED();
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(OctreeTest, BenchmarkOctreeWithDatasetTargets) {
    try {
        using Clock = std::chrono::high_resolution_clock;

        const std::vector<size_t> k_values = {1, 10, 20, 30};
        const size_t benchmark_runs = 50;
        const float leaf_size = 0.1f;

        sycl::device device = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        sycl_points::sycl_utils::DeviceQueue queue(device);

        const auto target_path = locateDataFile("data/target.ply");
        const auto query_path = locateDataFile("data/source.ply");
        const auto target_cpu = sycl_points::PointCloudReader::readFile(target_path.string());
        const auto query_cpu = sycl_points::PointCloudReader::readFile(query_path.string());

        ASSERT_FALSE(target_cpu.points->empty()) << "Target point cloud must not be empty";
        ASSERT_FALSE(query_cpu.points->empty()) << "Query point cloud must not be empty";

        ASSERT_GE(target_cpu.points->size(), k_values.back())
            << "Dataset contains fewer points than required for the largest k";

        sycl_points::algorithms::filter::VoxelGrid vg(queue, leaf_size);

        sycl_points::PointCloudShared target_cloud(queue, target_cpu);
        sycl_points::PointCloudShared downsampled_target_cloud(queue);
        sycl_points::PointCloudShared query_cloud(queue, query_cpu);
        sycl_points::PointCloudShared downsampled_query_cloud(queue);

        vg.downsampling(target_cloud, downsampled_target_cloud);
        vg.downsampling(query_cloud, downsampled_query_cloud);

        auto run_octree_iteration = [&](size_t knn_k, const sycl_points::PointCloudShared& target,
                                        const sycl_points::PointCloudShared& query) {
            const auto build_start = Clock::now();
            auto tree = sycl_points::algorithms::knn::Octree::build(queue, target, leaf_size);
            const auto build_end = Clock::now();
            const auto search_start = Clock::now();
            auto result = tree->knn_search(query, knn_k);
            const auto search_end = Clock::now();

            const double build_ms = std::chrono::duration<double, std::milli>(build_end - build_start).count();
            const double search_ms = std::chrono::duration<double, std::milli>(search_end - search_start).count();

            return std::make_tuple(build_ms, search_ms, result);
        };

        auto run_kdtree_iteration = [&](size_t knn_k, const sycl_points::PointCloudShared& target,
                                        const sycl_points::PointCloudShared& query) {
            const auto build_start = Clock::now();
            auto tree = sycl_points::algorithms::knn::KDTree::build(queue, target);
            const auto build_end = Clock::now();
            const auto search_start = Clock::now();
            auto result = tree->knn_search(query, knn_k);
            const auto search_end = Clock::now();

            const double build_ms = std::chrono::duration<double, std::milli>(build_end - build_start).count();
            const double search_ms = std::chrono::duration<double, std::milli>(search_end - search_start).count();

            return std::make_tuple(build_ms, search_ms, result);
        };

        size_t case_index = 0;
        for (const auto& [target, query] : {std::make_pair(downsampled_target_cloud, downsampled_query_cloud),  //
                                            std::make_pair(target_cloud, downsampled_query_cloud),              //
                                            std::make_pair(downsampled_target_cloud, query_cloud),              //
                                            std::make_pair(target_cloud, query_cloud)}) {
            std::cout << "Benchmark case " << ++case_index << std::endl;
            for (const size_t k : k_values) {
                const auto warmup_octree = run_octree_iteration(k, target, query);
                const auto warmup_kdtree = run_kdtree_iteration(k, target, query);

                ASSERT_EQ(std::get<2>(warmup_octree).query_size, query.size());
                ASSERT_EQ(std::get<2>(warmup_octree).k, k);
                ASSERT_EQ(std::get<2>(warmup_kdtree).query_size, query.size());
                ASSERT_EQ(std::get<2>(warmup_kdtree).k, k);

                double total_octree_build_ms = 0.0;
                double total_octree_search_ms = 0.0;
                for (size_t run = 0; run < benchmark_runs; ++run) {
                    auto [build_ms, search_ms, result] = run_octree_iteration(k, target, query);
                    ASSERT_EQ(result.query_size, query.size());
                    ASSERT_EQ(result.k, k);
                    total_octree_build_ms += build_ms;
                    total_octree_search_ms += search_ms;
                }

                double total_kdtree_build_ms = 0.0;
                double total_kdtree_search_ms = 0.0;
                for (size_t run = 0; run < benchmark_runs; ++run) {
                    auto [build_ms, search_ms, result] = run_kdtree_iteration(k, target, query);
                    ASSERT_EQ(result.query_size, query.size());
                    ASSERT_EQ(result.k, k);
                    total_kdtree_build_ms += build_ms;
                    total_kdtree_search_ms += search_ms;
                }

                const double average_octree_build_ms = total_octree_build_ms / static_cast<double>(benchmark_runs);
                const double average_octree_search_ms = total_octree_search_ms / static_cast<double>(benchmark_runs);
                const double average_kdtree_build_ms = total_kdtree_build_ms / static_cast<double>(benchmark_runs);
                const double average_kdtree_search_ms = total_kdtree_search_ms / static_cast<double>(benchmark_runs);

                std::cout << "  Dataset benchmark: target_points=" << target.size() << ", query_points=" << query.size()
                          << ", k=" << k << std::endl;
                std::cout << "    Average Octree build time over " << benchmark_runs
                          << " runs: " << average_octree_build_ms << " ms" << std::endl;
                std::cout << "    Average Octree search time over " << benchmark_runs
                          << " runs: " << average_octree_search_ms << " ms" << std::endl;
                std::cout << "    Average KDTree build time over " << benchmark_runs
                          << " runs: " << average_kdtree_build_ms << " ms" << std::endl;
                std::cout << "    Average KDTree search time over " << benchmark_runs
                          << " runs: " << average_kdtree_search_ms << " ms" << std::endl;
            }
        }

        SUCCEED();
    } catch (const sycl::exception& e) {
        FAIL() << "SYCL exception caught: " << e.what();
    }
}

TEST(OctreeTest, NearestNeighborSearchRespectsMaxDistance) {
    sycl::device device(sycl_points::sycl_utils::device_selector::default_selector_v);
    sycl_points::sycl_utils::DeviceQueue queue(device);

    sycl_points::PointCloudCPU target_cpu;
    target_cpu.points->push_back(sycl_points::PointType(0.0f, 0.0f, 0.0f, 1.0f));
    target_cpu.points->push_back(sycl_points::PointType(5.0f, 0.0f, 0.0f, 1.0f));
    sycl_points::PointCloudShared target(queue, target_cpu);

    sycl_points::PointCloudCPU query_cpu;
    query_cpu.points->push_back(sycl_points::PointType(0.5f, 0.0f, 0.0f, 1.0f));  // dist = 0.5 -> hit
    query_cpu.points->push_back(sycl_points::PointType(2.0f, 0.0f, 0.0f, 1.0f));  // dist = 2.0 -> boundary hit
    query_cpu.points->push_back(sycl_points::PointType(2.5f, 0.0f, 0.0f, 1.0f));  // dist = 2.5 -> miss
    sycl_points::PointCloudShared query(queue, query_cpu);

    auto octree = sycl_points::algorithms::knn::Octree::build(queue, target, 0.5f, 4);
    sycl_points::algorithms::knn::KNNResult res;
    octree->nearest_neighbor_search(query, res, {}, sycl_points::TransformMatrix::Identity(), 2.0f);

    ASSERT_EQ(res.indices->size(), 3U);
    EXPECT_EQ((*res.indices)[0], 0);
    EXPECT_NEAR((*res.distances)[0], 0.25f, 1e-5f);
    EXPECT_EQ((*res.indices)[1], 0);
    EXPECT_NEAR((*res.distances)[1], 4.0f, 1e-5f);
    EXPECT_EQ((*res.indices)[2], -1);
    EXPECT_EQ((*res.distances)[2], std::numeric_limits<float>::max());
}
