#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <vector>

#include "sycl_points/algorithms/filter/outlier_removal_filter.hpp"
#include "sycl_points/algorithms/knn/kdtree.hpp"
#include "sycl_points/points/point_cloud.hpp"
#include "sycl_points/utils/sycl_utils.hpp"

namespace sycl_points {
namespace {

class OutlierRemovalFilterTest : public ::testing::Test {
protected:
    void SetUp() override {
        device_ = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        queue_ = std::make_unique<sycl_points::sycl_utils::DeviceQueue>(device_);
    }

    sycl::device device_;
    std::unique_ptr<sycl_points::sycl_utils::DeviceQueue> queue_;
};

TEST_F(OutlierRemovalFilterTest, RadiusRemovalKeepsClusterAndRemovesOutliers) {
    PointCloudCPU cpu_cloud;
    // Dense cluster of 4 points within radius 0.5 + 2 isolated points
    cpu_cloud.points->push_back(PointType(0.0f, 0.0f, 0.0f, 1.0f));
    cpu_cloud.points->push_back(PointType(0.2f, 0.0f, 0.0f, 1.0f));
    cpu_cloud.points->push_back(PointType(0.0f, 0.2f, 0.0f, 1.0f));
    cpu_cloud.points->push_back(PointType(0.2f, 0.2f, 0.0f, 1.0f));
    cpu_cloud.points->push_back(PointType(5.0f, 0.0f, 0.0f, 1.0f));
    cpu_cloud.points->push_back(PointType(10.0f, 0.0f, 0.0f, 1.0f));

    cpu_cloud.intensities->assign({10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f});

    PointCloudShared cloud(*queue_, cpu_cloud);
    auto tree = algorithms::knn::KDTree::build(*queue_, cloud);
    algorithms::filter::OutlierRemoval filter(*queue_);

    filter.radius(cloud, *tree, 3, 0.5f, true);

    ASSERT_EQ(cloud.size(), 4U);
    ASSERT_TRUE(cloud.has_intensity());
    std::vector<float> intensities(cloud.intensities->begin(), cloud.intensities->end());
    std::sort(intensities.begin(), intensities.end());
    EXPECT_EQ(intensities, (std::vector<float>{10.0f, 20.0f, 30.0f, 40.0f}));

    // Verify tree was rebuilt and no longer finds the removed outlier at (10, 0, 0)
    PointCloudCPU query_cpu;
    query_cpu.points->push_back(PointType(10.0f, 0.0f, 0.0f, 1.0f));
    PointCloudShared query(*queue_, query_cpu);
    const auto res = tree->knn_search(query, 1);
    ASSERT_EQ(res.indices->size(), 1U);
    EXPECT_GT((*res.distances)[0], 90.0f);
}

TEST_F(OutlierRemovalFilterTest, RadiusRemovalUsesEuclideanRadiusNotSquaredMismatch) {
    PointCloudCPU cpu_cloud;
    // Triangle with edge length 1.8 (<= radius 2.0, though dist_sq = 3.24 > 2.0) + 1 far point at distance 2.2
    cpu_cloud.points->push_back(PointType(0.0f, 0.0f, 0.0f, 1.0f));
    cpu_cloud.points->push_back(PointType(1.8f, 0.0f, 0.0f, 1.0f));
    cpu_cloud.points->push_back(PointType(0.9f, 1.5588457f, 0.0f, 1.0f));
    cpu_cloud.points->push_back(PointType(-2.2f, 0.0f, 0.0f, 1.0f));

    cpu_cloud.intensities->assign({1.0f, 2.0f, 3.0f, 4.0f});

    PointCloudShared cloud(*queue_, cpu_cloud);
    auto tree = algorithms::knn::KDTree::build(*queue_, cloud);
    algorithms::filter::OutlierRemoval filter(*queue_);

    filter.radius(cloud, *tree, 2, 2.0f, false);

    ASSERT_EQ(cloud.size(), 3U);
    std::vector<float> intensities(cloud.intensities->begin(), cloud.intensities->end());
    std::sort(intensities.begin(), intensities.end());
    EXPECT_EQ(intensities, (std::vector<float>{1.0f, 2.0f, 3.0f}));
}

TEST_F(OutlierRemovalFilterTest, StatisticalRemovalRemovesOutliers) {
    PointCloudCPU cpu_cloud;
    for (int i = 0; i < 6; ++i) {
        cpu_cloud.points->push_back(PointType(0.1f * static_cast<float>(i), 0.0f, 0.0f, 1.0f));
    }
    cpu_cloud.points->push_back(PointType(50.0f, 0.0f, 0.0f, 1.0f));

    PointCloudShared cloud(*queue_, cpu_cloud);
    auto tree = algorithms::knn::KDTree::build(*queue_, cloud);
    algorithms::filter::OutlierRemoval filter(*queue_);

    filter.statistical(cloud, *tree, 3, 1.0f, true);

    ASSERT_EQ(cloud.size(), 6U);
    for (size_t i = 0; i < cloud.size(); ++i) {
        EXPECT_LT((*cloud.points)[i].x(), 1.0f);
    }
}

TEST_F(OutlierRemovalFilterTest, EmptyCloudAndZeroKDoNotThrow) {
    PointCloudCPU empty_cpu;
    PointCloudShared empty_cloud(*queue_, empty_cpu);
    auto empty_tree = algorithms::knn::KDTree::build(*queue_, empty_cloud);
    algorithms::filter::OutlierRemoval filter(*queue_);

    EXPECT_NO_THROW(filter.radius(empty_cloud, *empty_tree, 3, 0.5f, true));
    EXPECT_EQ(empty_cloud.size(), 0U);

    EXPECT_NO_THROW(filter.statistical(empty_cloud, *empty_tree, 3, 1.0f, true));
    EXPECT_EQ(empty_cloud.size(), 0U);

    EXPECT_NO_THROW(filter.statistical(empty_cloud, *empty_tree, 0, 1.0f, false));
    EXPECT_EQ(empty_cloud.size(), 0U);

    PointCloudCPU small_cpu;
    small_cpu.points->push_back(PointType(0.0f, 0.0f, 0.0f, 1.0f));
    small_cpu.points->push_back(PointType(1.0f, 0.0f, 0.0f, 1.0f));
    PointCloudShared small_cloud(*queue_, small_cpu);
    auto small_tree = algorithms::knn::KDTree::build(*queue_, small_cloud);

    EXPECT_NO_THROW(filter.statistical(small_cloud, *small_tree, 0, 1.0f, false));
    EXPECT_EQ(small_cloud.size(), 2U);
}

}  // namespace
}  // namespace sycl_points
