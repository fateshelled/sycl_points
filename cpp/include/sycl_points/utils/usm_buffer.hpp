#pragma once

#include <algorithm>
#include <cstddef>
#include <memory>
#include <new>
#include <stdexcept>
#include <sycl/sycl.hpp>
#include <type_traits>
#include <utility>
#include <vector>

#include "sycl_points/utils/sycl_utils.hpp"

namespace sycl_points {
namespace sycl_utils {

/// @brief RAII device USM buffer (`sycl::malloc_device`) with reusable capacity.
/// @details Intended for device-resident read-only data (e.g., occupancy maps, target clouds, KDTree nodes)
///          and GPU-only scratch buffers on both integrated and discrete GPUs.
template <typename T>
class DeviceBuffer {
    static_assert(std::is_trivially_copyable_v<T>, "DeviceBuffer<T> requires a trivially copyable type");

public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(const DeviceQueue& queue) : queue_(queue.ptr) {}
    explicit DeviceBuffer(std::shared_ptr<sycl::queue> queue) : queue_(std::move(queue)) {}
    ~DeviceBuffer() { this->release(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : queue_(std::move(other.queue_)), ptr_(other.ptr_), size_(other.size_), capacity_(other.capacity_) {
        other.ptr_ = nullptr;
        other.size_ = 0;
        other.capacity_ = 0;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            this->release();
            this->queue_ = std::move(other.queue_);
            this->ptr_ = other.ptr_;
            this->size_ = other.size_;
            this->capacity_ = other.capacity_;
            other.ptr_ = nullptr;
            other.size_ = 0;
            other.capacity_ = 0;
        }
        return *this;
    }

    void reset_queue(const DeviceQueue& queue) { this->reset_queue(queue.ptr); }

    void reset_queue(std::shared_ptr<sycl::queue> queue) {
        if (this->queue_.get() != queue.get()) {
            this->release();
            this->queue_ = std::move(queue);
        }
    }

    /// @brief Ensure allocated capacity is at least @p new_capacity elements without changing logical size.
    void reserve(size_t new_capacity) {
        if (new_capacity <= this->capacity_) {
            return;
        }
        if (!this->queue_) {
            throw std::runtime_error("[DeviceBuffer] queue is not set");
        }
        T* new_ptr = sycl::malloc_device<T>(new_capacity, *this->queue_);
        if (new_ptr == nullptr) {
            throw std::bad_alloc();
        }
        if (this->ptr_ != nullptr && this->size_ > 0) {
            try {
                this->queue_->memcpy(new_ptr, this->ptr_, this->size_ * sizeof(T)).wait_and_throw();
            } catch (...) {
                sycl::free(new_ptr, *this->queue_);
                throw;
            }
        }
        if (this->ptr_ != nullptr) {
            sycl::free(this->ptr_, *this->queue_);
        }
        this->ptr_ = new_ptr;
        this->capacity_ = new_capacity;
    }

    /// @brief Resize logical element count. Reuses existing allocation when shrinking or fitting in capacity.
    void resize(size_t new_size) {
        if (new_size > this->capacity_) {
            if (!this->queue_) {
                throw std::runtime_error("[DeviceBuffer] queue is not set");
            }
            const size_t next_cap = std::max(new_size, std::max<size_t>(16, this->capacity_ * 2));
            T* new_ptr = sycl::malloc_device<T>(next_cap, *this->queue_);
            if (new_ptr == nullptr) {
                throw std::bad_alloc();
            }
            if (this->ptr_ != nullptr) {
                sycl::free(this->ptr_, *this->queue_);
            }
            this->ptr_ = new_ptr;
            this->capacity_ = next_cap;
        }
        this->size_ = new_size;
    }

    void clear() noexcept { this->size_ = 0; }

    void release() noexcept {
        if (this->ptr_ != nullptr && this->queue_) {
            sycl::free(this->ptr_, *this->queue_);
        }
        this->ptr_ = nullptr;
        this->size_ = 0;
        this->capacity_ = 0;
    }

    T* data() noexcept { return this->ptr_; }
    const T* data() const noexcept { return this->ptr_; }
    size_t size() const noexcept { return this->size_; }
    size_t capacity() const noexcept { return this->capacity_; }
    bool empty() const noexcept { return this->size_ == 0; }
    size_t bytes() const noexcept { return this->size_ * sizeof(T); }

    /// @brief Asynchronously upload @p count elements from @p host_src (resizing if needed).
    events upload_async(const T* host_src, size_t count, const std::vector<sycl::event>& deps = {}) {
        if (count > 0 && host_src == nullptr) {
            throw std::invalid_argument("[DeviceBuffer::upload_async] host_src is null");
        }
        this->resize(count);
        events out;
        if (count == 0) {
            out.evs = deps;
            return out;
        }
        out += this->queue_->memcpy(this->ptr_, host_src, count * sizeof(T), deps);
        return out;
    }

    void upload(const T* host_src, size_t count) { this->upload_async(host_src, count).wait_and_throw(); }

    /// @brief Asynchronously download @p count elements into @p host_dst.
    events download_async(T* host_dst, size_t count, const std::vector<sycl::event>& deps = {}) const {
        if (count > this->size_) {
            throw std::out_of_range("[DeviceBuffer::download_async] count exceeds buffer size");
        }
        events out;
        if (count == 0) {
            out.evs = deps;
            return out;
        }
        if (host_dst == nullptr) {
            throw std::invalid_argument("[DeviceBuffer::download_async] host_dst is null");
        }
        out += this->queue_->memcpy(host_dst, this->ptr_, count * sizeof(T), deps);
        return out;
    }

    void download(T* host_dst, size_t count) const { this->download_async(host_dst, count).wait_and_throw(); }

    /// @brief Asynchronously fill all @ref size() elements with @p value.
    events fill_async(const T& value, const std::vector<sycl::event>& deps = {}) {
        events out;
        if (this->size_ == 0) {
            out.evs = deps;
            return out;
        }
        out += this->queue_->fill(this->ptr_, value, this->size_, deps);
        return out;
    }

    /// @brief Asynchronously memset all @ref bytes() bytes to @p value.
    events memset_async(int value, const std::vector<sycl::event>& deps = {}) {
        events out;
        if (this->size_ == 0) {
            out.evs = deps;
            return out;
        }
        out += this->queue_->memset(this->ptr_, value, this->bytes(), deps);
        return out;
    }

private:
    std::shared_ptr<sycl::queue> queue_;
    T* ptr_ = nullptr;
    size_t size_ = 0;
    size_t capacity_ = 0;
};

/// @brief Portable CPU<->GPU batch I/O buffer.
/// @details On unified-memory devices with USM host allocations (e.g., CPU, Intel iGPU), uses a single
///          `sycl::malloc_host` allocation so `host_ptr() == device_ptr()` and sync calls become zero-copy
///          pass-throughs preserving event dependencies.
///          On discrete GPUs (e.g., NVIDIA CUDA, Intel Arc), pairs a host buffer (`sycl::malloc_host` when
///          supported, falling back to `std::vector`) with a `sycl::malloc_device` buffer and performs explicit
///          DMA copies without Unified Memory page migrations.
template <typename T>
class TransferBuffer {
    static_assert(std::is_trivially_copyable_v<T>, "TransferBuffer<T> requires a trivially copyable type");

public:
    TransferBuffer() = default;
    explicit TransferBuffer(const DeviceQueue& queue) { this->reset_queue(queue); }
    ~TransferBuffer() { this->release(); }

    TransferBuffer(const TransferBuffer&) = delete;
    TransferBuffer& operator=(const TransferBuffer&) = delete;

    TransferBuffer(TransferBuffer&& other) noexcept
        : queue_(std::move(other.queue_)),
          host_usm_ptr_(other.host_usm_ptr_),
          host_vec_(std::move(other.host_vec_)),
          device_ptr_(other.device_ptr_),
          size_(other.size_),
          capacity_(other.capacity_),
          zero_copy_(other.zero_copy_),
          use_pinned_host_(other.use_pinned_host_) {
        other.host_usm_ptr_ = nullptr;
        other.device_ptr_ = nullptr;
        other.size_ = 0;
        other.capacity_ = 0;
    }

    TransferBuffer& operator=(TransferBuffer&& other) noexcept {
        if (this != &other) {
            this->release();
            this->queue_ = std::move(other.queue_);
            this->host_usm_ptr_ = other.host_usm_ptr_;
            this->host_vec_ = std::move(other.host_vec_);
            this->device_ptr_ = other.device_ptr_;
            this->size_ = other.size_;
            this->capacity_ = other.capacity_;
            this->zero_copy_ = other.zero_copy_;
            this->use_pinned_host_ = other.use_pinned_host_;
            other.host_usm_ptr_ = nullptr;
            other.device_ptr_ = nullptr;
            other.size_ = 0;
            other.capacity_ = 0;
        }
        return *this;
    }

    void reset_queue(const DeviceQueue& queue) {
        if (this->queue_.get() != queue.ptr.get()) {
            this->release();
            this->queue_ = queue.ptr;
            this->zero_copy_ = queue.supports_zero_copy_host_io();
            this->use_pinned_host_ = queue.get_device().has(sycl::aspect::usm_host_allocations);
        }
    }

    /// @brief Ensure capacity is at least @p new_capacity elements while preserving existing host contents.
    void reserve(size_t new_capacity) {
        if (new_capacity <= this->capacity_) {
            return;
        }
        this->reallocate(new_capacity, true);
    }

    /// @brief Resize logical element count. Reuses existing allocations when shrinking or fitting in capacity.
    void resize(size_t new_size) {
        if (new_size > this->capacity_) {
            const size_t next_cap = std::max(new_size, std::max<size_t>(16, this->capacity_ * 2));
            this->reallocate(next_cap, false);
        }
        this->size_ = new_size;
    }

    void clear() noexcept { this->size_ = 0; }

    void release() noexcept {
        if (this->queue_) {
            if (this->device_ptr_ != nullptr && !this->zero_copy_) {
                sycl::free(this->device_ptr_, *this->queue_);
            }
            if (this->host_usm_ptr_ != nullptr) {
                sycl::free(this->host_usm_ptr_, *this->queue_);
            }
        }
        this->host_vec_.clear();
        this->host_vec_.shrink_to_fit();
        this->host_usm_ptr_ = nullptr;
        this->device_ptr_ = nullptr;
        this->size_ = 0;
        this->capacity_ = 0;
    }

    T* host_ptr() noexcept { return this->use_pinned_host_ ? this->host_usm_ptr_ : this->host_vec_.data(); }
    const T* host_ptr() const noexcept { return this->use_pinned_host_ ? this->host_usm_ptr_ : this->host_vec_.data(); }

    T* device_ptr() noexcept { return this->zero_copy_ ? this->host_usm_ptr_ : this->device_ptr_; }
    const T* device_ptr() const noexcept { return this->zero_copy_ ? this->host_usm_ptr_ : this->device_ptr_; }

    size_t size() const noexcept { return this->size_; }
    size_t capacity() const noexcept { return this->capacity_; }
    bool empty() const noexcept { return this->size_ == 0; }
    size_t bytes() const noexcept { return this->size_ * sizeof(T); }
    bool is_zero_copy() const noexcept { return this->zero_copy_; }

    /// @brief Sync host -> device for the first @p count elements.
    /// @details On zero-copy devices, returns @p deps unchanged with no memcpy submitted.
    events sync_to_device_async(size_t count, const std::vector<sycl::event>& deps = {}) {
        if (count > this->size_) {
            throw std::out_of_range("[TransferBuffer::sync_to_device_async] count exceeds buffer size");
        }
        events out;
        if (this->zero_copy_ || count == 0) {
            out.evs = deps;
            return out;
        }
        out += this->queue_->memcpy(this->device_ptr_, this->host_ptr(), count * sizeof(T), deps);
        return out;
    }

    events sync_to_device_async(const std::vector<sycl::event>& deps = {}) {
        return this->sync_to_device_async(this->size_, deps);
    }

    void sync_to_device(size_t count) { this->sync_to_device_async(count).wait_and_throw(); }
    void sync_to_device() { this->sync_to_device_async(this->size_).wait_and_throw(); }

    /// @brief Sync device -> host for the first @p count elements.
    /// @details On zero-copy devices, returns @p deps unchanged with no memcpy submitted so waiting on the returned
    ///          events still guarantees kernel completion before host reads.
    events sync_to_host_async(size_t count, const std::vector<sycl::event>& deps = {}) {
        if (count > this->size_) {
            throw std::out_of_range("[TransferBuffer::sync_to_host_async] count exceeds buffer size");
        }
        events out;
        if (this->zero_copy_ || count == 0) {
            out.evs = deps;
            return out;
        }
        out += this->queue_->memcpy(this->host_ptr(), this->device_ptr_, count * sizeof(T), deps);
        return out;
    }

    events sync_to_host_async(const std::vector<sycl::event>& deps = {}) {
        return this->sync_to_host_async(this->size_, deps);
    }

    void sync_to_host(size_t count) { this->sync_to_host_async(count).wait_and_throw(); }
    void sync_to_host() { this->sync_to_host_async(this->size_).wait_and_throw(); }

private:
    void reallocate(size_t new_capacity, bool preserve_host_data) {
        if (!this->queue_) {
            throw std::runtime_error("[TransferBuffer] queue is not set");
        }
        T* new_host_usm = nullptr;
        T* new_dev = nullptr;

        try {
            if (this->use_pinned_host_) {
                new_host_usm = sycl::malloc_host<T>(new_capacity, *this->queue_);
                if (new_host_usm == nullptr) {
                    throw std::bad_alloc();
                }
                if (preserve_host_data && this->host_usm_ptr_ != nullptr && this->size_ > 0) {
                    std::copy_n(this->host_usm_ptr_, this->size_, new_host_usm);
                }
            }

            if (!this->zero_copy_) {
                new_dev = sycl::malloc_device<T>(new_capacity, *this->queue_);
                if (new_dev == nullptr) {
                    throw std::bad_alloc();
                }
            }

            if (!this->use_pinned_host_) {
                this->host_vec_.resize(new_capacity);
            }
        } catch (...) {
            if (new_dev != nullptr) {
                sycl::free(new_dev, *this->queue_);
            }
            if (new_host_usm != nullptr) {
                sycl::free(new_host_usm, *this->queue_);
            }
            throw;
        }

        if (this->device_ptr_ != nullptr && !this->zero_copy_) {
            sycl::free(this->device_ptr_, *this->queue_);
        }
        if (this->host_usm_ptr_ != nullptr) {
            sycl::free(this->host_usm_ptr_, *this->queue_);
        }

        this->host_usm_ptr_ = new_host_usm;
        this->device_ptr_ = this->zero_copy_ ? new_host_usm : new_dev;
        this->capacity_ = new_capacity;
    }

    std::shared_ptr<sycl::queue> queue_;
    T* host_usm_ptr_ = nullptr;
    std::vector<T> host_vec_;
    T* device_ptr_ = nullptr;
    size_t size_ = 0;
    size_t capacity_ = 0;
    bool zero_copy_ = false;
    bool use_pinned_host_ = false;
};

}  // namespace sycl_utils
}  // namespace sycl_points
