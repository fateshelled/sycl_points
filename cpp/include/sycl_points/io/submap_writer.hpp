#pragma once

#include <condition_variable>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <optional>
#include <thread>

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
        {
            std::unique_lock<std::mutex> lock(this->mutex_);
            this->space_.wait(lock, [this] { return this->jobs_.size() < 2; });
            if (!this->worker_.joinable()) {
                this->worker_ = std::thread([this] { this->run(); });
            }
            this->jobs_.push_back(std::move(job));
        }
        this->ready_.notify_one();
    }

    void finish() {
        if (this->worker_.joinable()) {
            {
                std::lock_guard<std::mutex> lock(this->mutex_);
                this->finished_ = true;
            }
            this->ready_.notify_one();
            this->worker_.join();
            this->finished_ = false;
        }
    }

private:
    void run() {
        for (;;) {
            std::optional<Job> job;
            {
                std::unique_lock<std::mutex> lock(this->mutex_);
                this->ready_.wait(lock, [this] { return this->finished_ || !this->jobs_.empty(); });
                if (this->jobs_.empty()) {
                    return;
                }
                job.emplace(std::move(this->jobs_.front()));
                this->jobs_.pop_front();
            }
            this->space_.notify_one();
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
        }
    }

    std::mutex mutex_;
    std::condition_variable ready_;
    std::condition_variable space_;
    std::deque<Job> jobs_;
    bool finished_ = false;
    std::thread worker_;
};

}  // namespace sycl_points
