#include "utils_gpu.h"

#include <cub/cub.cuh>
#include <math_constants.h>
#include <thrust/scan.h>
#include <thrust/transform.h>
#include <thrust/gather.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/reduce.h>
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>

namespace cg = cooperative_groups;
#include <thrust/system/cuda/execution_policy.h>
#include <thrust/execution_policy.h>
#include <thrust/tabulate.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

CublasCapsule::CublasCapsule() {
    checkCublasStatus(cublasCreate(&m_handle));
}
CublasCapsule::~CublasCapsule() {
    cublasDestroy(m_handle);
}
cublasHandle_t CublasCapsule::getHandle() const {
    return m_handle;
}

cublasHandle_t getCublasHandle() {
    static thread_local CublasCapsule capsule;
    return capsule.getHandle();
}

// Used to synchronize timestamps
static std::shared_ptr<std::remove_pointer_t<cudaEvent_t>> g_earliestEvent;

void StreamCapsule::sync() const {
    checkGpuStatus(cudaStreamSynchronize(get()));
}

StreamCapsule::StreamCapsule() {
    cudaStream_t stream = nullptr;
    checkGpuStatus(cudaStreamCreate(&stream));
    m_stream.reset(stream, [](cudaStream_t s) { cudaStreamDestroy(s); });
}

// Funnels a number of promises into a single Gpu stream.
StreamCapsule funnelStreams(const std::vector<const PromiseData*>& promises) {
    if (promises.empty()) {
        return StreamCapsule();
    }
    StreamCapsule extendedStream = promises.front()->getStream();
    for (int i = 1 ; i < promises.size() ; i++) {
        promises[i]->makeStreamWait(extendedStream);
    }
    return extendedStream;
}
PromiseData::PromiseData(size_t size, StreamCapsule stream)
    : m_size(size), m_stream(std::move(stream)) {
    cudaEvent_t event = nullptr;
    checkGpuStatus(cudaEventCreate(&event));
    m_startEvent.reset(event, [](cudaEvent_t e) { cudaEventDestroy(e); });

    checkGpuStatus(cudaEventRecord(event, m_stream.get()));

    if (g_earliestEvent.get() == nullptr) {
        g_earliestEvent = m_startEvent;
        checkGpuStatus(cudaEventSynchronize(g_earliestEvent.get()));
    }
}

PromiseData::~PromiseData() = default;

ReadbackPromiseData::ReadbackPromiseData(size_t size, StreamCapsule stream)
    : PromiseData(size, std::move(stream)) {
    if (m_size != 0) {
        checkGpuStatus(cudaMallocHost(&m_data, roundUpToAlignment(m_size)));
    }
}

ReadbackPromiseData::~ReadbackPromiseData() {
    if (m_data) {
        cudaFreeHost(m_data);
    }
}

void ReadbackPromiseData::uploadGpuDataAsync(const void* d_data, size_t size, size_t offset) {
    if (size != 0) {
        void* h_destination = static_cast<uint8_t*>(m_data) + offset;
        checkGpuStatus(cudaMemcpyAsync(h_destination, d_data, size,
                                       cudaMemcpyDeviceToHost, m_stream.get()));
    }
}

GpuPromiseData::GpuPromiseData(size_t size, StreamCapsule stream)
    : PromiseData(size, std::move(stream)) {
    if (m_size != 0) {
        checkGpuStatus(cudaMallocAsync(&m_data, roundUpToAlignment(m_size), m_stream.get()));
    }

}
GpuPromiseData::~GpuPromiseData() {
    if (m_data) {
        cudaFreeAsync(m_data, m_stream.get());
    }
}
void PromiseData::finalizePromise() {
    if (m_endEvent) {
        throw std::runtime_error("Promise can't be finalized multiple times");
    }

    cudaEvent_t event = nullptr;
    checkGpuStatus(cudaEventCreate(&event));
    m_endEvent.reset(event, [](cudaEvent_t e) { cudaEventDestroy(e); });
    checkGpuStatus(cudaEventRecord(event, m_stream.get()));
}
const void* PromiseData::getData() const {
    return m_data;
}
void* PromiseData::getData() {
    return m_data;
}
StreamCapsule PromiseData::getStream() const {
    return m_stream;
}
TimeStampData PromiseData::getStartTimeStamp() const {
    return TimeStampData(m_startEvent);
}
TimeStampData PromiseData::getEndTimeStamp() const {
    if (!m_endEvent) {
        throw std::runtime_error("Promise must be finalized before reading its end time stamp");
    }
    return TimeStampData(m_endEvent);
}
size_t PromiseData::getSize() const {
    return m_size;
}
void GpuPromiseData::uploadValueAsync(int value, size_t size, size_t offset) {
    if (size != 0) {
        void* d_destination = static_cast<uint8_t*>(m_data) + offset;
        checkGpuStatus(cudaMemsetAsync(d_destination, value, size, m_stream.get()));
    }
}
void GpuPromiseData::uploadCpuDataAsync(const void* h_data, size_t size, size_t offset) {
    if (size != 0) {
        void* d_destination = static_cast<uint8_t*>(m_data) + offset;
        checkGpuStatus(cudaMemcpyAsync(d_destination, h_data, size,
                                       cudaMemcpyHostToDevice, m_stream.get()));
    }
}

void PromiseData::sync() const {
    if (m_endEvent) {
        checkGpuStatus(cudaEventSynchronize(m_endEvent.get()));
    } else {
        checkGpuStatus(cudaStreamSynchronize(m_stream.get()));
    }
}

void PromiseData::makeStreamWait(StreamCapsule stream) const {
    if (!m_endEvent) {
        throw std::runtime_error("Promise must be finalized before another stream can wait on it");
    }
    checkGpuStatus(cudaStreamWaitEvent(
        stream.get(), m_endEvent.get(), 0));
}
void PromiseData::makeStreamWait(int64_t stream) const {
    if (!m_endEvent) {
        throw std::runtime_error("Promise must be finalized before another stream can wait on it");
    }
    checkGpuStatus(cudaStreamWaitEvent(
        reinterpret_cast<cudaStream_t>(stream), m_endEvent.get(), 0));
}

std::shared_ptr<const ReadbackPromiseData> GpuPromiseData::collectRawCpuCopy() const {
    std::shared_ptr<ReadbackPromiseData> result = std::make_shared<ReadbackPromiseData>(m_size, m_stream);
    result->uploadGpuDataAsync(m_data, m_size, 0);
    result->finalizePromise();
    return result;
}


std::shared_ptr<const ReadbackPromiseData> GpuPromiseData::copyToCpu(const void* d_gpuData, size_t size) const {
    std::shared_ptr<ReadbackPromiseData> result = std::make_shared<ReadbackPromiseData>(size, m_stream);
    result->uploadGpuDataAsync(d_gpuData, size, 0);
    result->finalizePromise();
    return result;
}

    // std::shared_ptr<std::remove_pointer_t<cudaEvent_t>> m_event;

TimeStampData::TimeStampData(std::shared_ptr<std::remove_pointer_t<cudaEvent_t>> event)
    : m_event(std::move(event)) {}

void TimeStampData::sync() const {
    checkGpuStatus(cudaEventSynchronize(m_event.get()));
}

TimeStampData recordTimeStamp(int64_t stream) {
    cudaEvent_t event = nullptr;
    checkGpuStatus(cudaEventCreate(&event));
    std::shared_ptr<std::remove_pointer_t<cudaEvent_t>> ownedEvent(
        event, [](cudaEvent_t e) { cudaEventDestroy(e); });
    checkGpuStatus(cudaEventRecord(event, reinterpret_cast<cudaStream_t>(stream)));

    // Time stamps are measured from the earliest event, so this may have to be it
    if (g_earliestEvent.get() == nullptr) {
        g_earliestEvent = ownedEvent;
        checkGpuStatus(cudaEventSynchronize(g_earliestEvent.get()));
    }
    return TimeStampData(std::move(ownedEvent));
}

float TimeStampData::getTimeStamp() const {
    checkGpuStatus(cudaEventSynchronize(m_event.get()));
    float ms;
    checkGpuStatus(cudaEventElapsedTime(&ms, g_earliestEvent.get(), m_event.get()));
    return ms;
}
