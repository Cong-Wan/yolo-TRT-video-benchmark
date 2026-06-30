/*
Author: wilbur
Version: 1.0
Date: 2026-06-27
Description: TensorRT INT8 EntropyCalibrator2 实现。
*/

#include "int8Calibrator.h"

#include "cudaUtils.h"
#include "logger.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace {

bool hasImageExtension(const std::string& path) {
    auto pos = path.find_last_of('.');
    if (pos == std::string::npos) {
        return false;
    }
    std::string ext = path.substr(pos);
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp";
}

} // namespace

Int8Calibrator::Int8Calibrator(std::string calibDir, std::string cachePath, int batchSize,
                               int inputWidth, int inputHeight, bool debugEnabled)
    : calibDir_(std::move(calibDir)),
      cachePath_(std::move(cachePath)),
      batchSize_(batchSize),
      inputWidth_(inputWidth),
      inputHeight_(inputHeight),
      debug_(debugEnabled) {
    if (batchSize_ < 1) {
        throw std::runtime_error("Int8Calibrator batch size must be >= 1");
    }
    scanImages();
    if (imagePaths_.empty()) {
        throw std::runtime_error("No calibration images found in: " + calibDir_);
    }
    size_t bytes = static_cast<size_t>(batchSize_) * 3 * inputWidth_ * inputHeight_ * sizeof(float);
    deviceBuffer_.allocate(bytes);
    ensureHostBuffer();
    loadCacheIfPresent();
}

void Int8Calibrator::scanImages() {
    namespace fs = std::filesystem;
    if (!fs::exists(calibDir_) || !fs::is_directory(calibDir_)) {
        throw std::runtime_error("Calibration dir not found: " + calibDir_);
    }
    for (const auto& entry : fs::directory_iterator(calibDir_)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        std::string p = entry.path().string();
        if (hasImageExtension(p)) {
            imagePaths_.push_back(p);
        }
    }
    std::sort(imagePaths_.begin(), imagePaths_.end());
}

void Int8Calibrator::ensureHostBuffer() {
    size_t count = static_cast<size_t>(batchSize_) * 3 * inputWidth_ * inputHeight_;
    if (hostBuffer_.size() != count) {
        hostBuffer_.assign(count, 0.0f);
    }
}

Int8Calibrator::Letterbox Int8Calibrator::preprocessImage(const std::string& path, float* dst) {
    cv::Mat bgr = cv::imread(path, cv::IMREAD_COLOR);
    if (bgr.empty()) {
        throw std::runtime_error("Failed to read calibration image: " + path);
    }
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);

    int originalWidth = bgr.cols;
    int originalHeight = bgr.rows;
    float scale = std::min(static_cast<float>(inputWidth_) / originalWidth,
                           static_cast<float>(inputHeight_) / originalHeight);
    int resizedWidth = static_cast<int>(std::round(originalWidth * scale));
    int resizedHeight = static_cast<int>(std::round(originalHeight * scale));
    int padX = (inputWidth_ - resizedWidth) / 2;
    int padY = (inputHeight_ - resizedHeight) / 2;

    cv::Mat resized;
    cv::resize(rgb, resized, cv::Size(resizedWidth, resizedHeight), 0, 0, cv::INTER_LINEAR);

    cv::Mat padded(inputHeight_, inputWidth_, CV_8UC3, cv::Scalar(114, 114, 114));
    cv::Mat region = padded(cv::Rect(padX, padY, resizedWidth, resizedHeight));
    resized.copyTo(region);

    const int area = inputWidth_ * inputHeight_;
    for (int y = 0; y < inputHeight_; ++y) {
        for (int x = 0; x < inputWidth_; ++x) {
            const cv::Vec3b& pixel = padded.at<cv::Vec3b>(y, x); // RGB
            int idx = y * inputWidth_ + x;
            dst[0 * area + idx] = pixel[0] / 255.0f; // R
            dst[1 * area + idx] = pixel[1] / 255.0f; // G
            dst[2 * area + idx] = pixel[2] / 255.0f; // B
        }
    }

    return Letterbox{scale, resizedWidth, resizedHeight, padX, padY};
}

int Int8Calibrator::getBatchSize() const noexcept {
    return batchSize_;
}

bool Int8Calibrator::getBatch(void* bindings[], const char* /*names*/[], int nbBindings) noexcept {
    if (nbBindings != 1) {
        logError("Int8Calibrator::getBatch expects 1 binding, got " + std::to_string(nbBindings));
        return false;
    }
    if (cursor_ + batchSize_ > imagePaths_.size()) {
        return false;
    }
    ensureHostBuffer();
    size_t perImage = static_cast<size_t>(3) * inputWidth_ * inputHeight_;
    for (int i = 0; i < batchSize_; ++i) {
        float* dst = hostBuffer_.data() + i * perImage;
        try {
            preprocessImage(imagePaths_[cursor_ + i], dst);
        } catch (const std::exception& e) {
            logError(std::string("Calibration preprocess failed: ") + e.what());
            return false;
        }
    }
    size_t bytes = hostBuffer_.size() * sizeof(float);
    try {
        checkCuda(cudaMemcpy(deviceBuffer_.data(), hostBuffer_.data(), bytes, cudaMemcpyHostToDevice),
                  "Int8Calibrator getBatch H2D");
    } catch (const std::exception& e) {
        logError(std::string("Calibration H2D copy failed: ") + e.what());
        return false;
    }
    bindings[0] = deviceBuffer_.data();
    cursor_ += batchSize_;
    if (debug_) {
        logDebug("calibrator getBatch cursor=" + std::to_string(cursor_) +
                 " batchSize=" + std::to_string(batchSize_));
    }
    return true;
}

void Int8Calibrator::loadCacheIfPresent() {
    if (cacheLoaded_) {
        return;
    }
    cacheLoaded_ = true;
    std::ifstream in(cachePath_, std::ios::binary | std::ios::ate);
    if (!in) {
        return;
    }
    std::streamsize size = in.tellg();
    if (size <= 0) {
        return;
    }
    in.seekg(0, std::ios::beg);
    cacheBuffer_.resize(static_cast<size_t>(size));
    if (!in.read(cacheBuffer_.data(), size)) {
        cacheBuffer_.clear();
        return;
    }
}

const void* Int8Calibrator::readCalibrationCache(std::size_t& length) noexcept {
    loadCacheIfPresent();
    if (cacheBuffer_.empty()) {
        length = 0;
        return nullptr;
    }
    length = cacheBuffer_.size();
    return cacheBuffer_.data();
}

void Int8Calibrator::writeCalibrationCache(const void* ptr, std::size_t length) noexcept {
    namespace fs = std::filesystem;
    try {
        fs::path p(cachePath_);
        if (p.has_parent_path()) {
            fs::create_directories(p.parent_path());
        }
        std::ofstream out(cachePath_, std::ios::binary | std::ios::trunc);
        if (!out) {
            logError("Failed to open calibration cache for writing: " + cachePath_);
            return;
        }
        out.write(static_cast<const char*>(ptr), static_cast<std::streamsize>(length));
        logDebug("calibration cache written to " + cachePath_ + " (" + std::to_string(length) + " bytes)");
    } catch (const std::exception& e) {
        logError(std::string("Failed to write calibration cache: ") + e.what());
    }
}

size_t Int8Calibrator::imageCount() const {
    return imagePaths_.size();
}

void Int8Calibrator::selfCheck() {
    logDebug("calibDir=" + calibDir_);
    logDebug("batchSize=" + std::to_string(batchSize_));
    logInfo("calibration images count=" + std::to_string(imagePaths_.size()));

    int previewCount = static_cast<int>(std::min<size_t>(5, imagePaths_.size()));
    for (int i = 0; i < previewCount; ++i) {
        cv::Mat m = cv::imread(imagePaths_[i], cv::IMREAD_COLOR);
        std::string sizeStr = m.empty() ? "unreadable" : (std::to_string(m.cols) + "x" + std::to_string(m.rows));
        logDebug("image[" + std::to_string(i) + "]=" + imagePaths_[i] + " size=" + sizeStr);
    }

    if (!imagePaths_.empty()) {
        ensureHostBuffer();
        Letterbox lb = preprocessImage(imagePaths_[0], hostBuffer_.data());
        logDebug("first batch scale=" + std::to_string(lb.scale) +
                 " padX=" + std::to_string(lb.padX) +
                 " padY=" + std::to_string(lb.padY) +
                 " resizedWidth=" + std::to_string(lb.resizedWidth) +
                 " resizedHeight=" + std::to_string(lb.resizedHeight));
    }

    namespace fs = std::filesystem;
    bool cacheExists = fs::exists(cachePath_);
    if (cacheExists) {
        logDebug("calibration cache=" + cachePath_ + " exists=true (hit)");
    } else {
        logDebug("calibration cache=" + cachePath_ + " exists=false (will be created during build)");
    }

    logInfo("calibrator self check passed");
}
