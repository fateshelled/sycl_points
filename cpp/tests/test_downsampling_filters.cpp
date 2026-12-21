#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "sycl_points/algorithms/filter/polar_downsampling.hpp"
#include "sycl_points/algorithms/filter/voxel_downsampling.hpp"
#include "sycl_points/points/point_cloud.hpp"
#include "sycl_points/utils/sycl_utils.hpp"

namespace sycl_points {
namespace {

class DownsamplingFilterTest : public ::testing::Test {
  protected:
    void SetUp() override {
        device_ = sycl::device(sycl_points::sycl_utils::device_selector::default_selector_v);
        queue_ = std::make_unique<sycl_points::sycl_utils::DeviceQueue>(device_);
    }

    sycl::device device_;
    std::unique_ptr<sycl_points::sycl_utils::DeviceQueue> queue_;
};

TEST_F(DownsamplingFilterTest, VoxelGridUsesMedianIntensityWithSortAggregation) {
    PointCloudCPU cpu_cloud;
    cpu_cloud.points->resize(5);
    cpu_cloud.rgb->resize(5);
    cpu_cloud.intensities->resize(5);
    cpu_cloud.timestamp_offsets->resize(5);

    (*cpu_cloud.points)[0] = PointType(0.10f, 0.00f, 0.00f, 1.0f);
    (*cpu_cloud.points)[1] = PointType(0.40f, 0.00f, 0.00f, 1.0f);
    (*cpu_cloud.points)[2] = PointType(1.10f, 0.00f, 0.00f, 1.0f);
    (*cpu_cloud.points)[3] = PointType(1.40f, 0.00f, 0.00f, 1.0f);
    (*cpu_cloud.points)[4] = PointType(0.20f, 0.00f, 0.00f, 1.0f);

    (*cpu_cloud.rgb)[0] = RGBType(10.0f, 20.0f, 30.0f, 1.0f);
    (*cpu_cloud.rgb)[1] = RGBType(20.0f, 40.0f, 60.0f, 1.0f);
    (*cpu_cloud.rgb)[2] = RGBType(30.0f, 60.0f, 90.0f, 1.0f);
    (*cpu_cloud.rgb)[3] = RGBType(50.0f, 70.0f, 90.0f, 1.0f);
    (*cpu_cloud.rgb)[4] = RGBType(70.0f, 80.0f, 90.0f, 1.0f);

    (*cpu_cloud.intensities)[0] = 1.0f;
    (*cpu_cloud.intensities)[1] = 3.0f;
    (*cpu_cloud.intensities)[2] = 5.0f;
    (*cpu_cloud.intensities)[3] = 7.0f;
    (*cpu_cloud.intensities)[4] = 100.0f;


    (*cpu_cloud.timestamp_offsets)[0] = 0.0f;
    (*cpu_cloud.timestamp_offsets)[1] = 2.0f;
    (*cpu_cloud.timestamp_offsets)[2] = 4.0f;
    (*cpu_cloud.timestamp_offsets)[3] = 6.0f;
    (*cpu_cloud.timestamp_offsets)[4] = 8.0f;

    PointCloudShared cloud(*queue_, cpu_cloud);
    PointCloudShared result(*queue_);
    algorithms::filter::VoxelGrid voxel_filter(*queue_, 1.0f);
    voxel_filter.set_min_voxel_count(2);

    voxel_filter.downsampling(cloud, result);

    ASSERT_EQ(result.size(), 2U);
    ASSERT_TRUE(result.has_rgb());
    ASSERT_TRUE(result.has_intensity());
    ASSERT_TRUE(result.has_timestamps());

    auto find_index_by_x = [&result](float expected_x) -> int {
        for (size_t i = 0; i < result.size(); ++i) {
            if (std::abs((*result.points)[i].x() - expected_x) < 1e-5f) {
                return static_cast<int>(i);
            }
        }
        return -1;
    };

    const int first = find_index_by_x(0.233333f);
    ASSERT_NE(first, -1);

    EXPECT_NEAR((*result.intensities)[first], 3.0f, 1e-5f);
    EXPECT_NEAR((*result.timestamp_offsets)[first], 3.333333f, 1e-5f);
    EXPECT_NEAR((*result.rgb)[first].x(), 33.333333f, 1e-5f);
    EXPECT_NEAR((*result.rgb)[first].y(), 46.666667f, 1e-5f);
    EXPECT_NEAR((*result.rgb)[first].z(), 60.0f, 1e-5f);
}

TEST_F(DownsamplingFilterTest, PolarGridUsesMedianIntensityWithSortAggregation) {
    PointCloudCPU cpu_cloud;
    cpu_cloud.points->resize(5);
    cpu_cloud.intensities->resize(5);

    // Two groups in distance bins [1,2) and [2,3).
    (*cpu_cloud.points)[0] = PointType(1.10f, 0.00f, 0.00f, 1.0f);
    (*cpu_cloud.points)[1] = PointType(1.40f, 0.00f, 0.00f, 1.0f);
    (*cpu_cloud.points)[2] = PointType(2.10f, 0.00f, 0.00f, 1.0f);
    (*cpu_cloud.points)[3] = PointType(2.30f, 0.00f, 0.00f, 1.0f);
    (*cpu_cloud.points)[4] = PointType(2.40f, 0.00f, 0.00f, 1.0f);

    (*cpu_cloud.intensities)[0] = 2.0f;
    (*cpu_cloud.intensities)[1] = 4.0f;
    (*cpu_cloud.intensities)[2] = 6.0f;
    (*cpu_cloud.intensities)[3] = 10.0f;
    (*cpu_cloud.intensities)[4] = 100.0f;


    PointCloudShared cloud(*queue_, cpu_cloud);
    PointCloudShared result(*queue_);

    algorithms::filter::PolarGrid polar_filter(*queue_, 1.0f, 3.14159265f, 3.14159265f,
                                               algorithms::CoordinateSystem::LIDAR);
    polar_filter.set_min_voxel_count(2);
    polar_filter.downsampling(cloud, result);

    ASSERT_EQ(result.size(), 2U);
    ASSERT_TRUE(result.has_intensity());

    std::vector<std::pair<float, float>> actual;
    actual.reserve(result.size());
    for (size_t i = 0; i < result.size(); ++i) {
        actual.emplace_back((*result.points)[i].x(), (*result.intensities)[i]);
    }

    auto approx_pair_found = [&actual](float expected_x, float expected_intensity) {
        return std::any_of(actual.begin(), actual.end(),
                           [expected_x, expected_intensity](const auto& value) {
                               return std::abs(value.first - expected_x) < 1e-5f &&
                                      std::abs(value.second - expected_intensity) < 1e-5f;
                           });
    };

    EXPECT_TRUE(approx_pair_found(1.25f, 3.0f));
    EXPECT_TRUE(approx_pair_found(2.2666667f, 10.0f));
}

TEST_F(DownsamplingFilterTest, VoxelCovariancesFollowPointsAndUseLogEuclideanMean) {
    PointCloudCPU cpu;
    for (float x : {0.1f, 0.2f, 1.1f}) cpu.points->emplace_back(x, 0.0f, 0.0f, 1.0f);
    for (float variance : {1.0f, 9.0f, 4.0f}) {
        Covariance cov = Covariance::Zero();
        cov.topLeftCorner<3, 3>() = variance * Eigen::Matrix3f::Identity();
        cpu.covs->push_back(cov);
    }
    PointCloudShared cloud(*queue_, cpu);
    algorithms::filter::VoxelGrid grid(*queue_, 1.0f);
    grid.downsampling(cloud, cloud);
    ASSERT_EQ(cloud.size(), 2U);
    ASSERT_TRUE(cloud.has_cov());
    for (size_t i = 0; i < cloud.size(); ++i) {
        const float expected = (*cloud.points)[i].x() < 1.0f ? 3.0f : 4.0f;
        EXPECT_NEAR((*cloud.covs)[i](0, 0), expected, 1e-4f);
        EXPECT_EQ((*cloud.covs)[i](3, 3), 0.0f);
    }
}

TEST_F(DownsamplingFilterTest, VoxelCovarianceClampsSingularAndRejectsNonFinite) {
    PointCloudCPU cpu;
    cpu.points->emplace_back(0.1f, 0.0f, 0.0f, 1.0f);
    cpu.covs->push_back(Covariance::Zero());
    PointCloudShared cloud(*queue_, cpu);
    PointCloudShared result(*queue_);
    algorithms::filter::VoxelGrid grid(*queue_, 1.0f);
    grid.set_covariance_eigenvalue_floor(0.02f);
    grid.downsampling(cloud, result);
    EXPECT_EQ(grid.covariance_clamp_count(), 3U);
    ASSERT_TRUE(result.has_cov());
    EXPECT_NEAR((*result.covs)[0](1, 1), 0.02f, 1e-5f);
    (*cloud.covs)[0](0, 0) = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(grid.downsampling(cloud, result), std::invalid_argument);
}

TEST_F(DownsamplingFilterTest, Morton3D21BitMappingAndBounds) {
    for (uint32_t b = 0; b < 21; ++b) {
        const uint64_t bit = 1ULL << b;
        EXPECT_EQ(algorithms::filter::kernel::morton3D_21bit(bit, 0, 0), 1ULL << (3 * b));
        EXPECT_EQ(algorithms::filter::kernel::morton3D_21bit(0, bit, 0), 1ULL << (3 * b + 1));
        EXPECT_EQ(algorithms::filter::kernel::morton3D_21bit(0, 0, bit), 1ULL << (3 * b + 2));
    }

    const uint64_t max_coord = static_cast<uint64_t>(algorithms::VoxelConstants::coord_bit_mask);
    const uint64_t max_key = algorithms::filter::kernel::morton3D_21bit(max_coord, max_coord, max_coord);
    EXPECT_LT(max_key, algorithms::VoxelConstants::deleted_coord);

    const float voxel_size_inv = 1.0f;
    EXPECT_EQ(algorithms::filter::kernel::compute_voxel_morton_bit(
                  PointType(std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f, 1.0f), voxel_size_inv),
              algorithms::VoxelConstants::invalid_coord);
    EXPECT_EQ(algorithms::filter::kernel::compute_voxel_morton_bit(
                  PointType(0.0f, std::numeric_limits<float>::infinity(), 0.0f, 1.0f), voxel_size_inv),
              algorithms::VoxelConstants::invalid_coord);
    EXPECT_EQ(algorithms::filter::kernel::compute_voxel_morton_bit(PointType(1.0e8f, 0.0f, 0.0f, 1.0f), voxel_size_inv),
              algorithms::VoxelConstants::invalid_coord);
    EXPECT_EQ(algorithms::filter::kernel::compute_voxel_morton_bit(PointType(-1.0e8f, 0.0f, 0.0f, 1.0f), voxel_size_inv),
              algorithms::VoxelConstants::invalid_coord);

    const uint64_t k1 =
        algorithms::filter::kernel::compute_voxel_morton_bit(PointType(0.1f, 0.2f, 0.3f, 1.0f), voxel_size_inv);
    const uint64_t k2 =
        algorithms::filter::kernel::compute_voxel_morton_bit(PointType(0.9f, 0.8f, 0.7f, 1.0f), voxel_size_inv);
    EXPECT_NE(k1, algorithms::VoxelConstants::invalid_coord);
    EXPECT_EQ(k1, k2);
}

TEST_F(DownsamplingFilterTest, VoxelGridOutputsInMortonOrder) {
    // Compare voxel (0,0,1) vs (2,0,0) with voxel_size = 1.0f:
    // Z-Y-X order: (2,0,0) < (0,0,1)
    // 3D Morton order (with coord_offset = 1<<20): (0,0,1) < (2,0,0)
    // because bit 0 of Z is interleaved at bit 2, whereas bit 1 of X is interleaved at bit 3.
    PointCloudCPU cpu;
    cpu.points->emplace_back(2.1f, 0.1f, 0.1f, 1.0f);  // voxel (2,0,0)
    cpu.points->emplace_back(0.1f, 0.1f, 1.1f, 1.0f);  // voxel (0,0,1)
    cpu.points->emplace_back(1.1f, 1.1f, 0.1f, 1.0f);  // voxel (1,1,0)
    cpu.points->emplace_back(0.2f, 0.2f, 0.2f, 1.0f);  // voxel (0,0,0)

    const float voxel_size = 1.0f;
    algorithms::filter::VoxelGrid grid(*queue_, voxel_size);

    // PointCloudShared overload
    PointCloudShared cloud(*queue_, cpu);
    PointCloudShared result_cloud(*queue_);
    grid.downsampling(cloud, result_cloud);
    ASSERT_EQ(result_cloud.size(), 4U);

    for (size_t i = 1; i < result_cloud.size(); ++i) {
        const uint64_t prev_key =
            algorithms::filter::kernel::compute_voxel_morton_bit((*result_cloud.points)[i - 1], 1.0f / voxel_size);
        const uint64_t curr_key =
            algorithms::filter::kernel::compute_voxel_morton_bit((*result_cloud.points)[i], 1.0f / voxel_size);
        EXPECT_LT(prev_key, curr_key);
    }

    auto find_idx = [](const PointContainerShared& pts, float x, float y, float z) -> int {
        for (size_t i = 0; i < pts.size(); ++i) {
            if (std::abs(pts[i].x() - x) < 1e-4f && std::abs(pts[i].y() - y) < 1e-4f &&
                std::abs(pts[i].z() - z) < 1e-4f) {
                return static_cast<int>(i);
            }
        }
        return -1;
    };

    const int idx_001 = find_idx(*result_cloud.points, 0.1f, 0.1f, 1.1f);
    const int idx_200 = find_idx(*result_cloud.points, 2.1f, 0.1f, 0.1f);
    ASSERT_NE(idx_001, -1);
    ASSERT_NE(idx_200, -1);
    EXPECT_LT(idx_001, idx_200);

    // PointContainerShared overload
    PointContainerShared result_points(*queue_->ptr);
    grid.downsampling(*cloud.points, result_points);
    ASSERT_EQ(result_points.size(), 4U);
    for (size_t i = 0; i < result_points.size(); ++i) {
        EXPECT_NEAR(result_points[i].x(), (*result_cloud.points)[i].x(), 1e-5f);
        EXPECT_NEAR(result_points[i].y(), (*result_cloud.points)[i].y(), 1e-5f);
        EXPECT_NEAR(result_points[i].z(), (*result_cloud.points)[i].z(), 1e-5f);
    }
}

}  // namespace
}  // namespace sycl_points
