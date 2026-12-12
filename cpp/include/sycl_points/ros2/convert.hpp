#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <sensor_msgs/msg/point_cloud2.hpp>

#include "sycl_points/points/point_cloud.hpp"
#include "sycl_points/utils/sycl_utils.hpp"

namespace sycl_points {
namespace ros2 {

namespace detail {

// Load a value of type T from a byte buffer that may not be aligned to alignof(T).
// Safe under strict aliasing (reads occur only through uint8_t*) and avoids potential
// SIGBUS on strict-alignment platforms. For constant sizeof(T), compilers fold the
// bytewise copy into a single unaligned load on platforms that support it.
// Usable from both host code and SYCL kernels.
template <typename T>
SYCL_EXTERNAL inline T load_unaligned(const uint8_t* p) {
    T v;
    auto* dst = reinterpret_cast<uint8_t*>(&v);
    for (size_t i = 0; i < sizeof(T); ++i) {
        dst[i] = p[i];
    }
    return v;
}

}  // namespace detail

inline bool fromROS2msg(const sycl_points::sycl_utils::DeviceQueue& queue, const sensor_msgs::msg::PointCloud2& msg,
                        PointCloudShared::Ptr& cloud, sycl_points::shared_vector_ptr<uint8_t>& msg_buffer,
                        bool convert_rgb = true, bool convert_intensity = true,
                        bool use_reflectivity_as_intensity = true, bool convert_timestamps = true) {
    uint8_t x_type = 0;
    uint8_t y_type = 0;
    uint8_t z_type = 0;
    uint8_t rgb_type = 0;
    uint8_t intensity_type = 0;
    uint8_t reflectivity_type = 0;
    uint8_t timestamp_type = 0;

    int32_t x_offset = -1;
    int32_t y_offset = -1;
    int32_t z_offset = -1;
    int32_t rgb_offset = -1;
    int32_t intensity_offset = -1;
    int32_t reflectivity_offset = -1;
    int32_t timestamp_offset = -1;

    for (const auto& field : msg.fields) {
        if (field.name == "x") {
            x_type = field.datatype;
            x_offset = field.offset;
        } else if (field.name == "y") {
            y_type = field.datatype;
            y_offset = field.offset;
        } else if (field.name == "z") {
            z_type = field.datatype;
            z_offset = field.offset;
        } else if (field.name == "rgb" || field.name == "rgba") {
            rgb_type = field.datatype;
            rgb_offset = field.offset;
        } else if (field.name == "intensity") {
            intensity_type = field.datatype;
            intensity_offset = field.offset;
        } else if (field.name == "reflectivity") {
            reflectivity_type = field.datatype;
            reflectivity_offset = field.offset;
        } else if (convert_timestamps && (field.name == "t" || field.name == "time" || field.name == "timestamp" ||
                                          field.name == "offset_time")) {
            timestamp_type = field.datatype;
            timestamp_offset = field.offset;
        }
    }
    if (x_offset < 0 || y_offset < 0 || z_offset < 0) {
        std::cerr << "Not found point cloud field" << std::endl;
        return false;
    }
    if ((x_type != sensor_msgs::msg::PointField::FLOAT32 && x_type != sensor_msgs::msg::PointField::FLOAT64)) {
        std::cerr << "Not supported point field type" << std::endl;
        return false;
    }
    if (x_type != y_type || x_type != z_type) {
        std::cerr << "Not supported point field type" << std::endl;
        return false;
    }

    if (cloud == nullptr || *cloud->queue.ptr != *queue.ptr) {
        cloud = std::make_shared<PointCloudShared>(queue);
    }

    const size_t point_step = msg.point_step;
    const size_t point_size = msg.width * msg.height;

    if (point_size == 0) {
        cloud->clear();
        return true;
    }

    const bool has_rgb_field =
        convert_rgb && (rgb_offset >= 0) &&
        (rgb_type == sensor_msgs::msg::PointField::FLOAT32 || rgb_type == sensor_msgs::msg::PointField::UINT32);
    if (convert_rgb && rgb_offset >= 0 && !has_rgb_field) {
        std::cerr << "Not supported rgb field type" << std::endl;
    }

    // Prefer reflectivity over intensity for Ouster compatibility when requested.
    bool write_reflectivity = convert_intensity && use_reflectivity_as_intensity && reflectivity_offset >= 0;
    if (write_reflectivity) {
        if (reflectivity_type != sensor_msgs::msg::PointField::UINT16) {
            std::cerr << "Not supported reflectivity field type" << std::endl;
            write_reflectivity = false;
        } else {
            intensity_type = reflectivity_type;
            intensity_offset = reflectivity_offset;
        }
    }

    const bool has_intensity_field = convert_intensity && (intensity_offset >= 0) &&
                                     (intensity_type == sensor_msgs::msg::PointField::FLOAT32 ||
                                      intensity_type == sensor_msgs::msg::PointField::UINT16);
    if (convert_intensity && intensity_offset >= 0 && !has_intensity_field) {
        std::cerr << "Not supported intensity/reflectivity field type" << std::endl;
    }

    const bool has_timestamp_field =
        (timestamp_offset >= 0) && (timestamp_type == sensor_msgs::msg::PointField::FLOAT32 ||
                                    timestamp_type == sensor_msgs::msg::PointField::FLOAT64 ||
                                    timestamp_type == sensor_msgs::msg::PointField::UINT32);
    if (timestamp_offset >= 0 && !has_timestamp_field) {
        std::cerr << "Not supported timestamp field type" << std::endl;
    }

    // Convert per-point timestamp fields into millisecond offsets from the header stamp.
    // UINT32  : nanoseconds from scan start (Ouster "t", Livox "offset_time").
    // FLOAT32 : seconds from scan start (Velodyne "time"). FLOAT32 lacks precision for
    //           absolute Unix time, so it is always treated as a relative offset.
    // FLOAT64 : absolute Unix time in nanoseconds (> 1e17) or seconds (> 1e8);
    //           smaller values are relative offsets in seconds.
    auto assign_timestamp_offsets = [&]() {
        if (!has_timestamp_field) {
            return;
        }

        const double header_sec = static_cast<double>(msg.header.stamp.sec);
        const double header_nanosec = static_cast<double>(msg.header.stamp.nanosec);
        const double start_time_ms = header_sec * 1e3 + header_nanosec * 1e-6;
        cloud->start_time_ms = start_time_ms;

        auto* offsets = cloud->timestamp_offsets->data();
        const auto* msg_bytes = reinterpret_cast<const uint8_t*>(msg.data.data());
        double max_offset_ms = 0.0;

        auto convert_offsets = [&](auto timestamp_tag, auto to_offset_ms) {
            using Timestamp = decltype(timestamp_tag);
            for (size_t i = 0; i < point_size; ++i) {
                const auto* value = msg_bytes + point_step * i + timestamp_offset;
                const double offset_ms = to_offset_ms(detail::load_unaligned<Timestamp>(value));
                offsets[i] = static_cast<TimestampOffset>(offset_ms);
                max_offset_ms = std::max(max_offset_ms, offset_ms);
            }
        };

        if (timestamp_type == sensor_msgs::msg::PointField::UINT32) {
            convert_offsets(uint32_t{}, [](uint32_t raw) { return static_cast<float>(raw) * 1e-6f; });
        } else if (timestamp_type == sensor_msgs::msg::PointField::FLOAT32) {
            convert_offsets(float{}, [](float raw) { return std::isfinite(raw) && raw > 0.0f ? raw * 1e3 : 0.0; });
        } else {
            // A timestamp field uses one unit throughout a cloud. Skip missing values when inferring it.
            double sample = 0.0;
            for (size_t i = 0; i < point_size; ++i) {
                const auto* value = msg_bytes + point_step * i + timestamp_offset;
                const double raw = detail::load_unaligned<double>(value);
                if (std::isfinite(raw) && raw > 0.0) {
                    sample = raw;
                    break;
                }
            }

            // Subtract the two parts of the header in the input unit before scaling the offset.
            double header_whole = 0.0;
            double header_fraction = 0.0;
            double to_ms = 1e3;
            if (sample > 1e17) {
                header_whole = header_sec * 1e9;
                header_fraction = header_nanosec;
                to_ms = 1e-6;
            } else if (sample > 1e8) {
                header_whole = header_sec;
                header_fraction = header_nanosec * 1e-9;
            }
            convert_offsets(double{}, [&](double raw) {
                if (!std::isfinite(raw) || raw <= 0.0) return 0.0;
                const double offset_ms = ((raw - header_whole) - header_fraction) * to_ms;
                return std::max(0.0, offset_ms);
            });
        }

        cloud->end_time_ms = cloud->start_time_ms + max_offset_ms;
    };

    auto submit_device_conversion = [&](auto scalar_tag) {
        using ScalarT = decltype(scalar_tag);

        if (msg_buffer->size() < msg.data.size()) {
            msg_buffer->resize(msg.data.size());
        }
        uint8_t* msg_data = msg_buffer->data();
        auto copy_event = queue.ptr->memcpy(msg_data, msg.data.data(), sizeof(uint8_t) * msg.data.size());

        sycl_utils::events events;
        events += queue.ptr->submit([&](sycl::handler& h) {
            const size_t work_group_size = queue.get_work_group_size();
            const size_t global_size = queue.get_global_size(point_size);

            const uint8_t* msg_data_ptr = msg_data;
            PointType* points_ptr = cloud->points->data();
            RGBType* rgb_ptr = has_rgb_field ? cloud->rgb->data() : nullptr;
            float* intensity_ptr = has_intensity_field ? cloud->intensities->data() : nullptr;
            const bool write_rgb = has_rgb_field;
            const bool write_intensity = has_intensity_field;

            h.depends_on(copy_event);
            h.parallel_for(sycl::nd_range<1>(global_size, work_group_size), [=](sycl::nd_item<1> item) {
                const size_t i = item.get_global_id(0);
                if (i >= point_size) return;
                const size_t base = point_step * i;
                const float x = static_cast<float>(detail::load_unaligned<ScalarT>(&msg_data_ptr[base + x_offset]));
                const float y = static_cast<float>(detail::load_unaligned<ScalarT>(&msg_data_ptr[base + y_offset]));
                const float z = static_cast<float>(detail::load_unaligned<ScalarT>(&msg_data_ptr[base + z_offset]));
                points_ptr[i] = {x, y, z, 1.0f};

                if (write_rgb) {
                    const auto rgb = &msg_data_ptr[base + rgb_offset];
                    auto& dst = rgb_ptr[i];
                    dst.x() = static_cast<float>(rgb[0]) / 255.0f;
                    dst.y() = static_cast<float>(rgb[1]) / 255.0f;
                    dst.z() = static_cast<float>(rgb[2]) / 255.0f;
                    dst.w() = static_cast<float>(rgb[3]) / 255.0f;
                }

                if (write_intensity) {
                    float intensity = 0.0f;
                    switch (intensity_type) {
                        case sensor_msgs::msg::PointField::FLOAT32:
                            intensity = detail::load_unaligned<float>(&msg_data_ptr[base + intensity_offset]);
                            break;
                        case sensor_msgs::msg::PointField::UINT16:
                            intensity = static_cast<float>(
                                detail::load_unaligned<uint16_t>(&msg_data_ptr[base + intensity_offset]));
                            break;
                    }
                    intensity_ptr[i] = intensity;
                }
            });
        });
        events.wait_and_throw();
    };

    // prepare container
    {
        cloud->clear();
        cloud->resize_points(point_size);
        if (has_rgb_field) {
            cloud->resize_rgb(point_size);
        }
        if (has_intensity_field) {
            cloud->resize_intensities(point_size);
        }
        if (has_timestamp_field) {
            cloud->resize_timestamps(point_size);
        }
    };

    if (x_type == sensor_msgs::msg::PointField::FLOAT32) {
        submit_device_conversion(float{});
        assign_timestamp_offsets();
        return true;
    }

    if (x_type == sensor_msgs::msg::PointField::FLOAT64) {
        if (queue.is_supported_double()) {
            submit_device_conversion(double{});
            assign_timestamp_offsets();
            return true;
        }

        for (size_t i = 0; i < point_size; ++i) {
            const size_t base = point_step * i;

            {
                const auto x = static_cast<float>(detail::load_unaligned<double>(&msg.data[base + x_offset]));
                const auto y = static_cast<float>(detail::load_unaligned<double>(&msg.data[base + y_offset]));
                const auto z = static_cast<float>(detail::load_unaligned<double>(&msg.data[base + z_offset]));
                auto& dst = (*cloud->points)[i];
                dst.x() = x;
                dst.y() = y;
                dst.z() = z;
                dst.w() = 1.0f;
            }

            if (has_rgb_field) {
                const auto rgb = &msg.data[base + rgb_offset];
                auto& dst = (*cloud->rgb)[i];
                dst.x() = static_cast<float>(rgb[0]) / 255.0f;
                dst.y() = static_cast<float>(rgb[1]) / 255.0f;
                dst.z() = static_cast<float>(rgb[2]) / 255.0f;
                dst.w() = static_cast<float>(rgb[3]) / 255.0f;
            }

            if (has_intensity_field) {
                float intensity = 0.0f;
                switch (intensity_type) {
                    case sensor_msgs::msg::PointField::FLOAT32:
                        intensity = detail::load_unaligned<float>(&msg.data[base + intensity_offset]);
                        break;
                    case sensor_msgs::msg::PointField::UINT16:
                        intensity =
                            static_cast<float>(detail::load_unaligned<uint16_t>(&msg.data[base + intensity_offset]));
                        break;
                }
                (*cloud->intensities)[i] = intensity;
            }
        }
        assign_timestamp_offsets();
        return true;
    }

    return false;
}

inline PointCloudShared::Ptr fromROS2msg(const sycl_points::sycl_utils::DeviceQueue& queue,
                                         const sensor_msgs::msg::PointCloud2& msg,
                                         sycl_points::shared_vector_ptr<uint8_t>& msg_buffer, bool convert_rgb = true,
                                         bool convert_intensity = true, bool use_reflectivity_as_intensity = true) {
    PointCloudShared::Ptr ret = nullptr;
    fromROS2msg(queue, msg, ret, msg_buffer, convert_rgb, convert_intensity, use_reflectivity_as_intensity);
    return ret;
}

namespace detail {

template <typename PointCloudT>
inline sensor_msgs::msg::PointCloud2::SharedPtr toROS2msg_impl(const PointCloudT& cloud,
                                                               const std_msgs::msg::Header& header) {
    sensor_msgs::msg::PointCloud2::SharedPtr msg = std::make_shared<sensor_msgs::msg::PointCloud2>();
    msg->header = header;

    const bool has_rgb = cloud.size() > 0 && cloud.has_rgb();
    const bool has_intensity = cloud.size() > 0 && cloud.has_intensity();
    const bool has_timestamp = cloud.size() > 0 && cloud.has_timestamps();

    // add fields
    {
        sensor_msgs::msg::PointField field;
        field.count = 1;
        field.datatype = sensor_msgs::msg::PointField::FLOAT32;
        field.name = "x";
        field.offset = 0 * sizeof(float);  // 0;
        msg->fields.push_back(field);
        field.name = "y";
        field.offset = 1 * sizeof(float);  // 4
        msg->fields.push_back(field);
        field.name = "z";
        field.offset = 2 * sizeof(float);  // 8
        msg->fields.push_back(field);
        field.offset = 3 * sizeof(float);  // 12

        if (has_rgb) {
            field.name = "rgb";
            field.datatype = sensor_msgs::msg::PointField::UINT32;
            field.offset += sizeof(float);
            msg->fields.push_back(field);
        }
        if (has_intensity) {
            field.name = "intensity";
            field.datatype = sensor_msgs::msg::PointField::FLOAT32;
            field.offset += sizeof(float);
            msg->fields.push_back(field);
        }
        if (has_timestamp) {
            field.name = "timestamp";
            field.datatype = sensor_msgs::msg::PointField::FLOAT64;
            field.offset += sizeof(float);
            msg->fields.push_back(field);
        }
    }

    msg->width = cloud.size();
    msg->height = 1;
    msg->point_step = sizeof(PointType);
    if (has_rgb) {
        msg->point_step += sizeof(float);
    }
    if (has_intensity) {
        msg->point_step += sizeof(float);
    }
    if (has_timestamp) {
        msg->point_step += sizeof(double);
    }
    msg->row_step = msg->point_step * cloud.size();
    msg->is_bigendian = false;
    bool all_points_finite = true;

    msg->data.resize(cloud.size() * msg->point_step);

    if (has_rgb || has_intensity || has_timestamp) {
        // point + (rgb and/or intensity)
        for (size_t i = 0; i < cloud.size(); ++i) {
            const auto& pt = cloud.points->data()[i];
            const auto pt_u8 = reinterpret_cast<const uint8_t*>(pt.data());
            all_points_finite = all_points_finite && std::isfinite(pt.x()) && std::isfinite(pt.y()) &&
                                std::isfinite(pt.z());
            auto* dst = msg->data.data() + i * msg->point_step;
            std::memcpy(dst, pt_u8, sizeof(PointType));
            dst += sizeof(PointType);

            if (has_rgb) {
                const RGBType& color = cloud.rgb->data()[i];
                const Eigen::Vector<uint8_t, 4> rgb =
                    (color.array().min(1.0f).max(0.0f) * 255.0f).cast<uint8_t>();
                const auto rgb_ptr = reinterpret_cast<const uint8_t*>(rgb.data());
                std::memcpy(dst, rgb_ptr, 4);
                dst += 4;
            }
            if (has_intensity) {
                const float intensity = cloud.intensities->data()[i];
                const auto intensity_ptr = reinterpret_cast<const uint8_t*>(&intensity);
                std::memcpy(dst, intensity_ptr, sizeof(float));
                dst += sizeof(float);
            }
            if (has_timestamp) {
                const float offset = cloud.timestamp_offsets->data()[i];
                const double timestamp = (cloud.start_time_ms + static_cast<double>(offset)) * 1e-3;
                const auto timestamp_ptr = reinterpret_cast<const uint8_t*>(&timestamp);
                std::memcpy(dst, timestamp_ptr, sizeof(double));
            }
        }
    } else {
        // point only
        if (!msg->data.empty()) {
            std::memcpy(msg->data.data(), cloud.points->data(), msg->data.size());
        }
        for (size_t i = 0; i < cloud.size(); ++i) {
            const auto& pt = cloud.points->data()[i];
            all_points_finite = all_points_finite && std::isfinite(pt.x()) && std::isfinite(pt.y()) &&
                                std::isfinite(pt.z());
        }
    }

    msg->is_dense = all_points_finite;

    return msg;
}

}  // namespace detail

inline sensor_msgs::msg::PointCloud2::SharedPtr toROS2msg(const sycl_points::PointCloudShared& cloud,
                                                          const std_msgs::msg::Header& header) {
    return detail::toROS2msg_impl(cloud, header);
}

inline sensor_msgs::msg::PointCloud2::SharedPtr toROS2msg(const sycl_points::PointCloudCPU& cloud,
                                                          const std_msgs::msg::Header& header) {
    return detail::toROS2msg_impl(cloud, header);
}
}  // namespace ros2
}  // namespace sycl_points
