#pragma once

#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <optional>

#include "sycl_points/io/point_cloud_writer.hpp"

namespace sycl_points {

class SubmapWriter {
public:
    struct Job {
        std::filesystem::path base;
        PointCloudCPU cloud;
        std::string metadata;
    };

    ~SubmapWriter() { this->finish(); }

    void enqueue(Job job) {
        std::lock_guard<std::mutex> lock(this->mutex_);
        this->jobs_.push_back(std::move(job));
    }

    bool has_pending() const {
        std::lock_guard<std::mutex> lock(this->mutex_);
        return !this->jobs_.empty();
    }

    bool process_next() {
        std::lock_guard<std::mutex> write_lock(this->write_mutex_);
        std::optional<Job> job;
        {
            std::lock_guard<std::mutex> lock(this->mutex_);
            if (this->jobs_.empty()) {
                return false;
            }
            job.emplace(std::move(this->jobs_.front()));
            this->jobs_.pop_front();
        }

        const auto pcd = job->base.string() + ".pcd";
        const auto temporary = job->base.string() + ".tmp.pcd";
        try {
            PointCloudWriter::writePCD(temporary, job->cloud, true);
            std::filesystem::rename(temporary, pcd);
            std::ofstream(job->base.string() + ".json") << job->metadata;
        } catch (const std::exception&) {
            std::error_code ec;
            std::filesystem::remove(temporary, ec);
        }
        return true;
    }

    void finish() {
        while (this->process_next()) {
        }
    }

private:
    mutable std::mutex mutex_;
    std::mutex write_mutex_;
    std::deque<Job> jobs_;
};

}  // namespace sycl_points
