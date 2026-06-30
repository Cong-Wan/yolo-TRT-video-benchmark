/*
Author: wilbur
Version: 1.0
Date: 2026-06-27
Description: FFmpeg CUDA/NVDEC 视频解码接口。打开视频，输出 AV_PIX_FMT_CUDA 的 NV12 GPU 帧，
    校验 sw_format / color range / color space，并维护 AVFrame 引用直到下游处理完成。
*/

#pragma once

#include "frameTypes.h"

#include <memory>
#include <string>

struct AVFormatContext;
struct AVCodecContext;
struct AVBufferRef;
struct AVFrame;
struct AVPacket;

class VideoDecoder {
public:
    // sharedHwDeviceCtx 非空时复用该 CUDA hw device context（保证与 GPU 预处理/TRT 同一 context）；
    // 为空时自行创建。
    VideoDecoder(std::string videoPath, int maxFrames, bool debug, AVBufferRef* sharedHwDeviceCtx = nullptr);
    ~VideoDecoder();

    VideoDecoder(const VideoDecoder&) = delete;
    VideoDecoder& operator=(const VideoDecoder&) = delete;

    void open();
    bool readFrame(GpuFrame& frame);

    int width() const;
    int height() const;
    double fps() const;
    const std::string& currentCudaContextInfo() const;
    AVBufferRef* hwDeviceCtx() const { return hwDeviceCtx_; }

private:
    std::string videoPath_;
    int maxFrames_;
    bool debug_;
    AVBufferRef* sharedHwDeviceCtx_ = nullptr;

    AVFormatContext* formatCtx_ = nullptr;
    AVCodecContext* codecCtx_ = nullptr;
    AVBufferRef* hwDeviceCtx_ = nullptr;
    int streamIndex_ = -1;

    int64_t nextFrameId_ = 0;
    bool flushing_ = false;
    std::string cudaContextInfo_;
};
