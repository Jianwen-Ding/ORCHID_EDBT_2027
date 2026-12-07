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

static void finishGpuOperation(
    PromiseData& result, const std::vector<const PromiseData*>& inputs) {
    result.finalizePromise();
    // A caller can drop its inputs as soon as this function returns.
    // Order frees on the input streams after the last consumer read.
    for (const auto* input : inputs) {
        if (!(input->getStream() == result.getStream())) {
            result.makeStreamWait(input->getStream());
        }
    }
}

// Assigns each thread a chunk of one posting list.
__global__ void postingListKernel (
    const uint32_t* d_postingLists,
    const int64_t* d_postingThreads,
    const int64_t* d_postingSizes,
    const int32_t* d_postingQueries,
    uint8_t* d_outMask,
    int32_t bytesPerQuery,
    int32_t threadWidth,
    int32_t postingCount) {
    extern __shared__ int64_t d_sharedMem[];
    
    // Sets up shared memory
    auto block = cg::this_thread_block();
    int64_t* d_postingSizesShared = d_sharedMem;
    int64_t* d_postingThreadsShared = d_postingSizesShared + postingCount;
    cg::memcpy_async(block, d_postingThreadsShared, d_postingThreads, postingCount * sizeof(int64_t));
    cg::memcpy_async(block, d_postingSizesShared, d_postingSizes, postingCount * sizeof(int64_t));

    // Gets the query the thread will be operating in
    const int64_t threadGlobalIdx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    cg::wait_prior<1>(block);
    const int32_t queryIdx = cub::UpperBound(d_postingThreadsShared, postingCount, threadGlobalIdx);

    // Finish the collective before idle threads exit.
    cg::wait(block);
    if (postingCount == queryIdx) {
        return;
    }

    // Gets the posting list bounds of the thread
    const int64_t prevPostingSizes = queryIdx == 0 ? 0 : d_postingSizesShared[queryIdx - 1];
    const int64_t prevPostingThreads = queryIdx == 0 ? 0 : d_postingThreadsShared[queryIdx - 1];
    const int64_t queryStartIdx = prevPostingSizes + (threadGlobalIdx - prevPostingThreads) * threadWidth;
    const int64_t queryEndIdx = cuda::std::min(queryStartIdx + threadWidth, d_postingSizesShared[queryIdx]);

    const int64_t maskBegin = static_cast<int64_t>(bytesPerQuery) * d_postingQueries[queryIdx];

    // Sets the bits for this thread's posting range.
    for (int64_t i = queryStartIdx ; i < queryEndIdx; i++) {
        const uint32_t id = d_postingLists[i];
        const int64_t byteIdx = maskBegin + (id / 8);
        const unsigned int bitIdx = static_cast<unsigned int>((byteIdx & 3) * 8 + (id & 7));
        atomicOr(reinterpret_cast<unsigned int*>(d_outMask) + (byteIdx / sizeof(unsigned int)), 1u << bitIdx);
    }
}

__device__ static inline uint32_t popcount_bytes(const uint8_t* data, int32_t len) {
  uint64_t total = 0;
  int32_t i = 0;
  for (; i + 8 <= len; i += 8) {
    uint64_t v;
    cuda::std::memcpy(&v, data + i, sizeof(uint64_t));
    total += static_cast<uint64_t>(__popcll(v));
  }
  for (; i < len; ++i) {
    total += static_cast<uint64_t>(__popcll(data[i]));
  }
  return static_cast<uint32_t>(total);
}

// Does nothing for now
__global__ void setupIterationMasks (
        int32_t* out,
        int32_t nQueries,
        int32_t bytesPerEntry,
        const int32_t* d_clusterOffsets,
        const int32_t* d_clusterCounts,
        int32_t nList,
        int32_t blockCount
    ) {
    
}

// Block holds a sections
__global__ void clusterLegalsKernel (
    float* out,
    // const int32_t* d_blockSizes,
    // const int32_t* d_iterationData,
    const uint8_t* d_maskPackedBuffer,
    int32_t nQueries,
    int32_t bytesPerEntry,
    const int32_t* d_clusterOffsets,
    const int32_t* d_clusterCounts,
    int32_t nList,
    int32_t blocksPerQuery) {
    // TODO: In progress
    // Sets up shared memory
    // auto block = cg::this_thread_block();
    // extern __shared__ uint8_t d_sharedMem[];

    // // Begins loading iteration data into shared memory
    // cg::memcpy_async(block,
    //                  reinterpret_cast<int32_t*>(d_sharedMem + (sharedBlockSize * 2)),
    //                  d_iterationData, 
    //                  nList * sizeof(int32_t) * 3);

    // // Splits up shared memory into different sections
    // uint8_t* d_sharedBlock = d_sharedMem;
    // uint8_t* d_sharedBlock2 = d_sharedBlock + sharedBlockSize;
    // const int32_t* d_startMasks = reinterpret_cast<int32_t*>(d_sharedBlock2 + sharedBlockSize);
    // const int32_t* d_endMasks = d_startMasks + nList;
    // const int32_t* d_iterationSizes = d_endMasks + nList;
    
    // Positions block 
    // const int32_t blockQuery = cub::UpperBound(d_blockSizes, nQueries, blockIdx.x);
    // const int32_t blockStart = (blockQuery * );
    // const int32_t blockEnd = cuda::std::min(blockStart + blockQueries, nList);

    // Begins loading relevant data into shared memory
;
    // const 
        
    const int32_t blockQuery = blockIdx.x / blocksPerQuery;
    const int32_t blockInQuery = blockIdx.x - (blockQuery * blocksPerQuery);

    const int32_t queryThreadSize = (blocksPerQuery * blockDim.x);
    const int32_t threadWidth = 
        (nList + queryThreadSize - 1) / queryThreadSize;
    const int32_t threadStart = (
        (blockInQuery * blockDim.x) + threadIdx.x) 
        * threadWidth;
    const int32_t threadEnd = cuda::std::min(threadStart + threadWidth, nList);

    const uint8_t* row =
        d_maskPackedBuffer + static_cast<int64_t>(blockQuery) * bytesPerEntry;
    float* out_row = out + static_cast<int64_t>(blockQuery) * nList;
    for (int32_t c = threadStart; c < threadEnd ; ++c) {
        int32_t start = d_clusterOffsets[c];
        int32_t end = d_clusterOffsets[c + 1];
        if (start >= end) {
            out_row[c] = 0.0f;
            continue;
        }

        int32_t s_byte = start >> 3;
        int32_t e_byte = end >> 3;
        int32_t s_bit = start & 7;
        int32_t e_bit = end & 7;

        uint32_t sum = 0;
        if (s_byte == e_byte) {
            uint8_t mask =
                static_cast<uint8_t>(((1u << (e_bit - s_bit)) - 1u) << s_bit);
            sum += static_cast<uint32_t>(__popc(row[s_byte] & mask));
        } else {
            if (s_bit != 0) {
                uint8_t mask = static_cast<uint8_t>(0xFFu << s_bit);
                sum += static_cast<uint32_t>(__popc(row[s_byte] & mask));
                s_byte += 1;
            }

            if (s_byte < e_byte) {
                sum += popcount_bytes(row + s_byte, e_byte - s_byte);
            }

            if (e_bit != 0) {
                uint8_t mask = static_cast<uint8_t>((1u << e_bit) - 1u);
                sum += static_cast<uint32_t>(__popc(row[e_byte] & mask));
            }
        }

        int32_t cnt = d_clusterCounts[c];
        out_row[c] = cnt > 0 ? static_cast<float>(sum) / static_cast<float>(cnt)
                            : 0.0f;
    }
}

// __global__ void 

struct ThreadWidthDivision {
    int32_t threadWidth{1};

    ThreadWidthDivision(int32_t width) : threadWidth(width) {}

    __host__ __device__
    int64_t operator()(const int32_t& x) const {
        return x / threadWidth + (x % threadWidth != 0);
    }
};

std::shared_ptr<GpuPromiseData> predicate_results_to_bitmap_gpu_impl(
    std::vector<const PromiseData*> blockingPromises,
    const uint32_t* d_postingLists,
    const int32_t* d_postingSizes,
    const int32_t* d_postingQueries,
    const uint8_t* d_denseMasks,
    const int64_t* h_denseMaskQueries,
    int32_t nQueries,
    int32_t nDocs,
    int32_t postingCount,
    int32_t denseMaskCount,
    int64_t postingEntries) {
    const int32_t bytesPerQuery = nDocs / 8 + (nDocs % 8 != 0);
    const size_t totalSize = static_cast<size_t>(nQueries) * bytesPerQuery;
    auto extendedPromise = funnelStreams(blockingPromises);
    auto ret = std::make_shared<GpuPromiseData>(totalSize, extendedPromise);
    const cudaStream_t stream = extendedPromise.get();
    
    if (ret->getData()) {
        ret->uploadValueAsync(0, ret->getSize(), 0);
    }

    // Streams posting lists into logic
    int64_t* d_postingMetadata = nullptr;
    if (postingCount) {
        const size_t metadataBytes = static_cast<size_t>(postingCount) * 2 * sizeof(int64_t);
        checkGpuStatus(cudaMallocAsync(
            reinterpret_cast<void**>(&d_postingMetadata), metadataBytes, stream));
        int64_t* d_threadCounts = d_postingMetadata;
        int64_t* d_postingOffsets = d_postingMetadata + postingCount;
        const int32_t threadWidth = 128;
        const auto policy = thrust::cuda::par_nosync.on(stream);
        thrust::transform_inclusive_scan(policy,
            d_postingSizes, d_postingSizes + postingCount,
            d_threadCounts, ThreadWidthDivision{threadWidth}, thrust::plus<>{});

        thrust::transform_inclusive_scan(policy,
            d_postingSizes, d_postingSizes + postingCount,
            d_postingOffsets, ThreadWidthDivision{1}, thrust::plus<>{});

        // Sum ceil(size / threadWidth) <= postingCount + floor(entries / threadWidth).
        // The uploaded span provides this bound without copying a scan result to the CPU.
        const int64_t totalThreads = postingCount + postingEntries / threadWidth;
        const int blocks = static_cast<int>((totalThreads + 255) / 256);

        postingListKernel<<<blocks, 256, metadataBytes, stream>>>(
            d_postingLists, d_threadCounts, d_postingOffsets, d_postingQueries,
            static_cast<uint8_t*>(ret->getData()), bytesPerQuery,
            threadWidth, postingCount);

        checkGpuStatus(cudaGetLastError());
        checkGpuStatus(cudaFreeAsync(d_postingMetadata, stream));
        d_postingMetadata = nullptr;
    }

    // Run after posting atomics: adjacent rows may share an atomic word.
    for (int32_t i = 0; i < denseMaskCount; ++i) {
        checkGpuStatus(cudaMemcpyAsync(
            static_cast<uint8_t*>(ret->getData()) + h_denseMaskQueries[i] * bytesPerQuery,
            d_denseMasks + static_cast<int64_t>(i) * bytesPerQuery,
            bytesPerQuery, cudaMemcpyDeviceToDevice, stream));
    }
    finishGpuOperation(*ret, blockingPromises);
    return ret;
}


std::shared_ptr<GpuPromiseData> cluster_legals_preordered_packed_gpu_impl (
    std::vector<const PromiseData*> blockingPromises,
    const uint8_t* d_maskPackedBuffer,
    int32_t nQueries,
    int32_t nDocs,
    const int32_t* d_clusterOffsets,
    const int32_t* d_clusterCounts,
    int32_t nList) {
    // Matches the row stride of predicate_results_to_bitmap_gpu_impl.
    const int32_t bytesPerEntry = nDocs / 8 + (nDocs % 8 != 0);
    const size_t totalSize = static_cast<size_t>(nQueries) * nList * sizeof(float);
    auto extendedPromise = funnelStreams(blockingPromises);
    auto ret = std::make_shared<GpuPromiseData>(totalSize, extendedPromise);
    const cudaStream_t stream = extendedPromise.get();

    // Gets best fitting number of blocks
    static int32_t numBlocks = -1;

    // TODO: May want to move out of hot loop
    if (numBlocks == -1) {
        // Fetches blocks to use 
        int device, numSMs, blocksPerSM;
        int threadsPerBlock = 256;
        checkGpuStatus(cudaGetDevice(&device));
        checkGpuStatus(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, device));
        checkGpuStatus(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocksPerSM, clusterLegalsKernel, threadsPerBlock, 0));
        numBlocks = numSMs * blocksPerSM; 
    }

    const int32_t blocksPerQuery = std::max(1,(nList + numBlocks - 1) / numBlocks);
    const int32_t totalBlocks = blocksPerQuery * nQueries;
    // One block per query, with the block's threads splitting the clusters.
    clusterLegalsKernel<<<totalBlocks, 256, 0, stream>>>(
        static_cast<float*>(ret->getData()), d_maskPackedBuffer, nQueries, bytesPerEntry,
        d_clusterOffsets, d_clusterCounts, nList, blocksPerQuery);
    checkGpuStatus(cudaGetLastError());
    finishGpuOperation(*ret, blockingPromises);
    return ret;
}

struct RowOffset {
    int32_t cols;
    __host__ __device__ int operator()(int row) const { return row * cols; }
};

struct ColIdx {
    int32_t cols;
    __host__ __device__ int operator()(int i) const { return i % cols; }
};

struct TopKMap {
    int nList, k;
    __host__ __device__ int operator()(int i) const {
        return (i / k) * nList + (i % k);
    }
};

struct ClusterScore {
    const float* legals;
    const float* distances;
    bool alphaZeroed;
    float beta, eps;

    __device__ float operator()(int i) const {
        const float distance = distances[i];
        // Alpha is already applied during clustering. Even alpha=0 retains
        // the vector distance; plain IVF does not apply predicate routing.
        if (alphaZeroed && beta == 0.0f) return distance;
        const float legal = legals[i];
        if (legal <= 0.0f) return -CUDART_INF_F;
        return distance + (beta == 0.0f ? 0.0f : beta * logf(legal + eps));
    }
};

std::shared_ptr<const ReadbackPromiseData> get_top_rankings_gpu_impl (
    std::vector<const PromiseData*> blockingPromises,
    const float* d_clusteredLegals,
    const float* d_clusterDist,
    int32_t nQueries,
    int32_t nList,
    int32_t nProbe,
    bool alphaZeroed,
    float beta,
    float eps) {
    const int64_t resultSize = static_cast<int64_t>(nQueries) * nProbe;
    const int64_t bufferSize = static_cast<int64_t>(nQueries) * nList;
    // CUB's segmented-sort interface and its offsets use signed int counts.
    if (bufferSize > std::numeric_limits<int>::max()) {
        throw std::overflow_error("GPU ranking matrix exceeds the CUB item limit");
    }
    const size_t totalSize = static_cast<size_t>(resultSize) * sizeof(int64_t);
    auto extendedPromise = funnelStreams(blockingPromises);
    auto ret = std::make_shared<GpuPromiseData>(totalSize, extendedPromise);
    const cudaStream_t stream = extendedPromise.get();

    if (resultSize > 0) {
        // Pointer offsets below count elements, while allocation sizes count bytes.
        // Promise-owned scratch is released on this stream, including on errors.
        const size_t scratchBytes = static_cast<size_t>(bufferSize) *
                                    (2 * sizeof(float) + 2 * sizeof(int32_t));
        GpuPromiseData scratch(scratchBytes, extendedPromise);
        float* scores = static_cast<float*>(scratch.getData());
        float* scoreScratch = scores + bufferSize;
        int32_t* indices = reinterpret_cast<int32_t*>(scoreScratch + bufferSize);
        int32_t* indexScratch = indices + bufferSize;

        const auto policy = thrust::cuda::par_nosync.on(stream);
        const auto first = thrust::counting_iterator<int>(0);
        thrust::transform(policy, first, first + bufferSize, scores,
                          ClusterScore{d_clusteredLegals, d_clusterDist,
                                       alphaZeroed, beta, eps});
        thrust::tabulate(policy, indices, indices + bufferSize, ColIdx{nList});
        auto offsets = thrust::make_transform_iterator(first, RowOffset{nList});
        cub::DoubleBuffer<float> keys(scores, scoreScratch);
        cub::DoubleBuffer<int32_t> vals(indices, indexScratch);
        size_t sortBytes = 0;
        checkGpuStatus(cub::DeviceSegmentedRadixSort::SortPairsDescending(
            nullptr, sortBytes, keys, vals, static_cast<int>(bufferSize),
            nQueries, offsets, offsets + 1, 0, 32, stream));
        GpuPromiseData sortScratch(std::max(size_t{1}, sortBytes), extendedPromise);
        checkGpuStatus(cub::DeviceSegmentedRadixSort::SortPairsDescending(
            sortScratch.getData(), sortBytes, keys, vals, static_cast<int>(bufferSize),
            nQueries, offsets, offsets + 1, 0, 32, stream));

        // CUB may leave the sorted IDs in either side of the double buffer.
        // Gather also widens the column IDs to the public int64 result dtype.
        auto map = thrust::make_transform_iterator(first, TopKMap{nList, nProbe});
        thrust::gather(policy, map, map + resultSize, vals.Current(),
                       static_cast<int64_t*>(ret->getData()));
        checkGpuStatus(cudaGetLastError());
    }

    finishGpuOperation(*ret, blockingPromises);
    return ret->collectRawCpuCopy();
}
