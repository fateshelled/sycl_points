#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>

#include "sycl_points/ros2/convert.hpp"

namespace sycl_points::ros2 {
namespace {

constexpr int32_t kHeaderSec = 1713244637;
constexpr uint32_t kHeaderNanosec = 11526280;
constexpr double kStartTimeMs = kHeaderSec * 1e3 + kHeaderNanosec * 1e-6;
constexpr std::array<float, 5> kOffsetsMs{0.0f, 0.0f, 0.0f, 100.0f, 40.0f};

template <typename Timestamp>
void expect_scan_times(const sycl_utils::DeviceQueue& queue, const char* field_name, uint8_t datatype,
                       const std::array<Timestamp, kOffsetsMs.size()>& timestamps) {
    using sensor_msgs::msg::PointCloud2;
    using sensor_msgs::msg::PointField;
    SCOPED_TRACE(field_name);

    PointCloud2 msg;
    msg.header.stamp.sec = kHeaderSec;
    msg.header.stamp.nanosec = kHeaderNanosec;
    msg.height = 1;
    msg.width = timestamps.size();

    // Livox timestamps can be unaligned after the XYZ, intensity, tag and line fields.
    constexpr uint32_t timestamp_offset = 18;
    msg.point_step = timestamp_offset + sizeof(Timestamp);
    msg.row_step = msg.width * msg.point_step;
    msg.data.resize(msg.row_step);

    auto add_field = [&](const char* name, uint32_t offset, uint8_t field_datatype) {
        PointField field;
        field.name = name;
        field.offset = offset;
        field.datatype = field_datatype;
        field.count = 1;
        msg.fields.push_back(field);
    };
    add_field("x", 0, PointField::FLOAT32);
    add_field("y", 4, PointField::FLOAT32);
    add_field("z", 8, PointField::FLOAT32);
    add_field(field_name, timestamp_offset, datatype);

    for (size_t i = 0; i < timestamps.size(); ++i) {
        std::memcpy(msg.data.data() + i * msg.point_step + timestamp_offset, &timestamps[i], sizeof(Timestamp));
    }

    PointCloudShared::Ptr cloud;
    auto msg_buffer = std::make_shared<shared_vector<uint8_t>>(*queue.ptr);
    ASSERT_TRUE(fromROS2msg(queue, msg, cloud, msg_buffer));
    ASSERT_EQ(cloud->size(), kOffsetsMs.size());
    ASSERT_TRUE(cloud->has_timestamps());
    EXPECT_DOUBLE_EQ(cloud->start_time_ms, kStartTimeMs);
    EXPECT_NEAR(cloud->end_time_ms - cloud->start_time_ms, 100.0, 1e-3);
    for (size_t i = 0; i < kOffsetsMs.size(); ++i) {
        EXPECT_NEAR((*cloud->timestamp_offsets)[i], kOffsetsMs[i], 1e-3) << "point " << i;
    }
}

TEST(PointCloudTimestamps, Float64UnixNanoseconds) {
    const sycl_utils::DeviceQueue queue{sycl::device(sycl_utils::device_selector::default_selector_v)};
    constexpr double unix_ns = kHeaderSec * 1e9 + kHeaderNanosec;
    expect_scan_times(
        queue, "timestamp", sensor_msgs::msg::PointField::FLOAT64,
        std::array{0.0, std::numeric_limits<double>::quiet_NaN(), unix_ns, unix_ns + 100e6, unix_ns + 40e6});
}

TEST(PointCloudTimestamps, ExistingTimeFormats) {
    using sensor_msgs::msg::PointField;
    const sycl_utils::DeviceQueue queue{sycl::device(sycl_utils::device_selector::default_selector_v)};
    constexpr double unix_sec = kHeaderSec + kHeaderNanosec * 1e-9;
    expect_scan_times(queue, "timestamp", PointField::FLOAT64,
                      std::array{unix_sec, unix_sec, unix_sec, unix_sec + 0.1, unix_sec + 0.04});
    expect_scan_times(queue, "timestamp", PointField::FLOAT64, std::array{0.0, 0.0, 0.0, 0.1, 0.04});
    expect_scan_times(queue, "time", PointField::FLOAT32, std::array{0.0f, 0.0f, 0.0f, 0.1f, 0.04f});
    expect_scan_times(queue, "t", PointField::UINT32, std::array<uint32_t, 5>{0, 0, 0, 100000000, 40000000});
}

}  // namespace
}  // namespace sycl_points::ros2
