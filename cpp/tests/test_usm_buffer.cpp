#include <gtest/gtest.h>

#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include "sycl_points/utils/sycl_utils.hpp"
#include "sycl_points/utils/usm_buffer.hpp"

namespace {
using namespace sycl_points::sycl_utils;

class UsmBufferTest : public ::testing::Test {
protected:
    DeviceQueue queue{sycl::device(device_selector::default_selector_v)};
};

TEST_F(UsmBufferTest, ReportsUnifiedMemoryCapabilitiesConsistently) {
    const sycl::device dev = this->queue.get_device();
    const bool expected_unified = has_host_unified_memory(dev);
    const bool expected_zero_copy = supports_zero_copy_host_io(dev);
    EXPECT_EQ(this->queue.has_host_unified_memory(), expected_unified);
    EXPECT_EQ(this->queue.supports_zero_copy_host_io(), expected_zero_copy);
    if (dev.is_cpu()) {
        EXPECT_TRUE(this->queue.has_host_unified_memory());
    }
    if (this->queue.is_nvidia() && this->queue.is_gpu()) {
        EXPECT_FALSE(this->queue.has_host_unified_memory());
        EXPECT_FALSE(this->queue.supports_zero_copy_host_io());
    }
    if (this->queue.supports_zero_copy_host_io()) {
        EXPECT_TRUE(this->queue.has_host_unified_memory());
        EXPECT_TRUE(dev.has(sycl::aspect::usm_host_allocations));
    }
}

TEST_F(UsmBufferTest, DeviceBufferUploadKernelDownloadAndReuse) {
    constexpr size_t N = 256;
    std::vector<uint32_t> src(N);
    std::iota(src.begin(), src.end(), 1U);
    std::vector<uint32_t> dst(N, 0U);

    DeviceBuffer<uint32_t> buf(this->queue);
    buf.upload(src.data(), N);
    EXPECT_EQ(buf.size(), N);
    EXPECT_GE(buf.capacity(), N);
    uint32_t* ptr_before = buf.data();

    // Shrinking must reuse the existing allocation without reallocating.
    buf.resize(N / 2);
    EXPECT_EQ(buf.size(), N / 2);
    EXPECT_EQ(buf.data(), ptr_before);
    buf.resize(N);

    uint32_t* dev_ptr = buf.data();
    this->queue.ptr
        ->parallel_for(sycl::range<1>(N), [=](sycl::id<1> i) { dev_ptr[i[0]] *= 3U; })
        .wait_and_throw();

    buf.download(dst.data(), N);
    for (size_t i = 0; i < N; ++i) {
        EXPECT_EQ(dst[i], src[i] * 3U);
    }

    buf.fill_async(77U).wait_and_throw();
    buf.download(dst.data(), N);
    for (size_t i = 0; i < N; ++i) {
        EXPECT_EQ(dst[i], 77U);
    }

    buf.memset_async(0).wait_and_throw();
    buf.download(dst.data(), N);
    for (size_t i = 0; i < N; ++i) {
        EXPECT_EQ(dst[i], 0U);
    }
}

TEST_F(UsmBufferTest, DeviceBufferHandlesZeroSizeAndMove) {
    DeviceBuffer<float> buf(this->queue);
    buf.upload(nullptr, 0);
    EXPECT_TRUE(buf.empty());
    buf.download(nullptr, 0);
    buf.fill_async(1.0f).wait_and_throw();
    buf.memset_async(0).wait_and_throw();

    std::vector<float> src = {1.5f, 2.5f, 3.5f};
    buf.upload(src.data(), src.size());
    const size_t size_before = buf.size();
    const size_t cap_before = buf.capacity();
    EXPECT_THROW(buf.upload_async(nullptr, 100), std::invalid_argument);
    EXPECT_EQ(buf.size(), size_before);
    EXPECT_EQ(buf.capacity(), cap_before);

    DeviceBuffer<float> moved_ctor(std::move(buf));
    EXPECT_TRUE(buf.empty());
    EXPECT_EQ(moved_ctor.size(), src.size());

    DeviceBuffer<float> moved_assign;
    moved_assign = std::move(moved_ctor);
    EXPECT_TRUE(moved_ctor.empty());
    std::vector<float> dst(src.size(), 0.0f);
    moved_assign.download(dst.data(), dst.size());
    EXPECT_EQ(dst, src);
}

TEST_F(UsmBufferTest, TransferBufferRoundTripPartialSyncAndGrowth) {
    TransferBuffer<int32_t> input(this->queue);
    TransferBuffer<int32_t> output(this->queue);

    EXPECT_EQ(input.is_zero_copy(), this->queue.supports_zero_copy_host_io());

    constexpr size_t N1 = 64;
    input.resize(N1);
    output.resize(N1);
    if (input.is_zero_copy()) {
        EXPECT_EQ(input.host_ptr(), input.device_ptr());
        EXPECT_EQ(output.host_ptr(), output.device_ptr());
    } else {
        EXPECT_NE(input.host_ptr(), input.device_ptr());
        EXPECT_NE(output.host_ptr(), output.device_ptr());
    }

    for (size_t i = 0; i < N1; ++i) {
        input.host_ptr()[i] = static_cast<int32_t>(i);
    }

    auto run_add10 = [&](size_t count) {
        auto ev_in = input.sync_to_device_async(count);
        const int32_t* in_ptr = input.device_ptr();
        int32_t* out_ptr = output.device_ptr();
        sycl::event ev_k = this->queue.ptr->submit([&](sycl::handler& h) {
            h.depends_on(ev_in.evs);
            h.parallel_for(sycl::range<1>(count), [=](sycl::id<1> i) { out_ptr[i[0]] = in_ptr[i[0]] + 10; });
        });
        output.sync_to_host_async(count, {ev_k}).wait_and_throw();
    };

    run_add10(N1 / 2);
    for (size_t i = 0; i < N1 / 2; ++i) {
        EXPECT_EQ(output.host_ptr()[i], static_cast<int32_t>(i) + 10);
    }

    // Grow beyond initial capacity and verify round-trip still succeeds.
    constexpr size_t N2 = 1024;
    input.resize(N2);
    output.resize(N2);
    for (size_t i = 0; i < N2; ++i) {
        input.host_ptr()[i] = static_cast<int32_t>(i * 2);
    }
    run_add10(N2);
    for (size_t i = 0; i < N2; ++i) {
        EXPECT_EQ(output.host_ptr()[i], static_cast<int32_t>(i * 2) + 10);
    }

    EXPECT_THROW(input.sync_to_device(N2 + 1), std::out_of_range);
    EXPECT_THROW(output.sync_to_host(N2 + 1), std::out_of_range);
}

TEST_F(UsmBufferTest, TransferBufferHandlesZeroSizeAndMove) {
    TransferBuffer<uint32_t> buf(this->queue);
    buf.sync_to_device_async().wait_and_throw();
    buf.sync_to_host_async().wait_and_throw();

    buf.resize(16);
    for (size_t i = 0; i < 16; ++i) {
        buf.host_ptr()[i] = static_cast<uint32_t>(i + 5);
    }
    buf.sync_to_device();

    TransferBuffer<uint32_t> moved(std::move(buf));
    EXPECT_TRUE(buf.empty());
    EXPECT_EQ(moved.size(), 16U);
    moved.sync_to_host();
    for (size_t i = 0; i < 16; ++i) {
        EXPECT_EQ(moved.host_ptr()[i], static_cast<uint32_t>(i + 5));
    }
}

}  // namespace
