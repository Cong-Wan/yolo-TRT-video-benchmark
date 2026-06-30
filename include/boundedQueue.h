/*
Author: wilbur
Version: 1.0
Date: 2026-06-27
Description: 有界阻塞队列模板。线程安全，支持 EOF(close) 与异常关闭。
    - 队列满时 push 阻塞，队列空时 pop 阻塞。
    - close() 后唤醒所有等待线程；pop 在队列耗尽后返回 false；close 后 push 抛异常。
    - debug 模式下输出 push/pop/close 日志（仅前 5 次与每 1000 次），用 name 区分队列。
*/

#pragma once

#include "logger.h"

#include <condition_variable>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>
#include <typeinfo>

template <typename T>
class BoundedQueue {
public:
    BoundedQueue(size_t capacity, std::string name, bool debug)
        : capacity_(capacity), name_(std::move(name)), debug_(debug) {
        if (capacity_ == 0) {
            throw std::runtime_error("BoundedQueue capacity must be > 0: " + name_);
        }
    }

    void push(T value) {
        std::unique_lock<std::mutex> lock(mutex_);
        notFull_.wait(lock, [this] { return queue_.size() < capacity_ || closed_; });
        if (closed_) {
            throw std::runtime_error("push to closed queue: " + name_);
        }
        queue_.push_back(std::move(value));
        logOp("push");
        notEmpty_.notify_one();
    }

    bool pop(T& value) {
        std::unique_lock<std::mutex> lock(mutex_);
        notEmpty_.wait(lock, [this] { return !queue_.empty() || closed_; });
        if (queue_.empty()) {
            return false; // 已关闭且耗尽
        }
        value = std::move(queue_.front());
        queue_.pop_front();
        logOp("pop");
        notFull_.notify_one();
        return true;
    }

    void close() {
        std::lock_guard<std::mutex> lock(mutex_);
        closed_ = true;
        logOp("close");
        notEmpty_.notify_all();
        notFull_.notify_all();
    }

    bool isClosed() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return closed_;
    }

    size_t size() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return queue_.size();
    }

private:
    void logOp(const std::string& op) {
        if (!debug_) {
            return;
        }
        size_t n = ++opCount_;
        if (n <= 5 || n % 1000 == 0) {
            logDebug("queue " + name_ + " " + op + " type=" + std::string(typeid(T).name()) +
                     " size=" + std::to_string(queue_.size()) +
                     " closed=" + (closed_ ? "true" : "false") +
                     " opCount=" + std::to_string(n));
        }
    }

    mutable std::mutex mutex_;
    std::condition_variable notFull_;
    std::condition_variable notEmpty_;
    std::deque<T> queue_;
    size_t capacity_;
    std::string name_;
    bool debug_;
    bool closed_ = false;
    size_t opCount_ = 0;
};
