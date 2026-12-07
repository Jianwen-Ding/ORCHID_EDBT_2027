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

// Reads the 64 bits that start at a long offset from the start of a query's row.
// Rows aren't 8 byte aligned, so this stitches together the two longs it straddles.
__device__ inline uint64_t loadRowLong(
        const uint64_t* d_alignedMaskPackedBuffer,
        int32_t queryByteOffset,
        int32_t bytesPerEntry,
        int64_t rowLongIdx) {
    const int64_t byteIdx = queryByteOffset + (rowLongIdx << 3);
    const int32_t shift = (byteIdx & 7) << 3;
    const uint64_t low = d_alignedMaskPackedBuffer[byteIdx >> 3];
    // The upper long is skipped when it holds none of this row's bytes
    if (shift == 0 || ((byteIdx >> 3) + 1) << 3 >= queryByteOffset + bytesPerEntry) {
        return low >> shift;
    }
    return (low >> shift) | (d_alignedMaskPackedBuffer[(byteIdx >> 3) + 1] << (64 - shift));
}

// Each thread handles a different cluster
// Preemptively counts the very edges of clusters into output
__global__ void getEdgeCounts (
        int* d_output,
        int* d_threadCounts,
        uint32_t* d_finishedBlocks,
        int32_t bytesPerEntry,
        const uint8_t* d_maskPackedBuffer,
        const uint64_t* d_alignedMaskPackedBuffer,
        int32_t maskAlignmentByteOffset,
        const int32_t* d_clusterOffsets,
        int32_t nQueries,
        int32_t nList) {
    constexpr uint32_t flippedMask = 0xffffffff;

    // Fetches index of thread and exits out if too big
    // Threads past the end still read valid offsets and help the scan, so they exit after it
    const int32_t clusterIdx = blockDim.x * blockIdx.x + threadIdx.x;

    // Sets up edges of program
    // The last cluster of a query can't borrow its end from the next lane
    const int32_t listIdx = clusterIdx % nList;
    const int32_t startBitIdx = d_clusterOffsets[listIdx];
    int32_t endBitIdx = __shfl_down_sync(flippedMask, startBitIdx, 1);;
    if (threadIdx.x % 32 == 31 || listIdx == nList - 1) {
        endBitIdx = d_clusterOffsets[listIdx + 1];
    }

    // Ensures that mask buffer is converted to 64_byte offset
    const int32_t queryIdx = clusterIdx / nList;
    const int32_t queryByteOffset = 
        queryIdx * bytesPerEntry + maskAlignmentByteOffset;

    // Finds long aligned ranges of start and end
    // Longs are counted from the start of the query's row, so every query shares them
    const uint32_t sLongIdx = startBitIdx >> 6;
    const uint32_t eLongIdx = endBitIdx >> 6;

    // Uses cluster long size to determine cluster sizing
    // Long counts are the same for every query, so only the first query's get scanned
    DeviceInclusiveScan(sLongIdx == eLongIdx ? 0 : eLongIdx - sLongIdx - 1,
                        d_threadCounts, nList, d_finishedBlocks);
    
    if (clusterIdx >= nQueries * nList) {
        return;
    }
    
    // Stores the start buffer as its used in both branches
    // Empty clusters can sit at the very end of the buffer, so they skip the read
    const uint64_t startResult = startBitIdx < endBitIdx ?
        loadRowLong(d_alignedMaskPackedBuffer, queryByteOffset, bytesPerEntry, sLongIdx) : 0;

    // Matches equivalent offsets to reduce reads 
    // A bit broken and of questionable use, plug in later to experiment with
    // uint32_t startMask = __match_any_sync(flippedMask, sLongIdx);
    // const uint32_t sFirstIdx = __ffs(startMask) - 1;
    // if (sFirstIdx == threadIdx.x % 32) {
    //     startResult = d_alignedQueryMaskBuffer[sLongIdx];
    // }
    // startResult = __shfl_sync(flippedMask, startResult, sFirstIdx);
    // uint64_t endResult = __shfl_down_sync(flippedMask, startResult, 1);
    // if (sLongIdx != eLongIdx && threadIdx.x % 32 == 31) {
    //     endResult = d_alignedQueryMaskBuffer[eLongIdx];
    // }
    
    // Gets the edges of cluster space and adds preemptively to final output
    const int32_t sBitOffset = startBitIdx & 63;
    const int32_t eBitOffset = endBitIdx & 63;

    if (sLongIdx == eLongIdx) {
        uint64_t mask =
            static_cast<uint64_t>(((1ull << (eBitOffset - sBitOffset)) - 1ull) << sBitOffset);
        d_output[clusterIdx] = static_cast<uint32_t>(__popcll(startResult & mask));
    }
    else {
        // Start and end occupy distinct aligned 64 bits and need to be calculated differently
        constexpr uint64_t flippedLongMask = (0ull - 1ull);

        const uint64_t sFullMask = -(uint64_t)(sBitOffset < 64); // Protects against wrap around
        const uint64_t sMask = (flippedLongMask << sBitOffset) & sFullMask;

        const int32_t startLegals = __popcll(sMask & startResult);

        const uint64_t eFullMask = -(uint64_t)(eBitOffset < 64);
        const uint64_t eMask = ((1ull << eBitOffset) - 1ull) & eFullMask;

        // An end on a 64 bit boundary has no bits in the end long, so it isn't read
        d_output[clusterIdx] = startLegals +
            (eBitOffset == 0 ? 0 : __popcll(eMask &
                loadRowLong(d_alignedMaskPackedBuffer, queryByteOffset, bytesPerEntry, eLongIdx)));
    }
}

// Each thread deals with a single 64 bit space a cluster
__global__ void clusterLegalsKernel (
    int* d_out,
    const int32_t* d_threadCounts,
    const uint8_t* d_maskPackedBuffer,
    const uint64_t* d_alignedMaskPackedBuffer,
    int32_t maskAlignmentByteOffset,
    int32_t nQueries,
    const int32_t* d_clusterOffsets,
    int32_t nList,
    int32_t bytesPerEntry) {
    
    // Given that each thread handles a single space on the cluster, 
    // at max the kernel handles  
    __shared__ int32_t d_clusterAccumScratchspace[DefaultThreadCount];
    d_clusterAccumScratchspace[threadIdx.x] = 0;
    __shared__ int32_t sharedStartingCluster;

    // Gets the query the thread will be operating in
    // Every query shares the same long counts, so threads are laid out query by query
    const int64_t threadGlobalIdx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t queryLongCount = d_threadCounts[nList - 1];
    // Clusters with no full longs were entirely counted by their edges
    if (queryLongCount == 0) {
        return;
    }
    const int32_t threadQueryIdx = threadGlobalIdx / queryLongCount;
    const int32_t queryThreadIdx = threadGlobalIdx % queryLongCount;
    const int32_t clusterIdx = threadQueryIdx >= nQueries ? nQueries * nList :
        threadQueryIdx * nList + cub::UpperBound(d_threadCounts, nList, queryThreadIdx);
    if (threadIdx.x == 0 ) {
        sharedStartingCluster = clusterIdx;
    }

    // In this case, all threads must be out of bounds and 
    // thus it is rather pointless to continue with kernel.
    __syncthreads();
    if (sharedStartingCluster >= nQueries * nList) {
        return;
    }

    int32_t startingCluster = sharedStartingCluster;
    if (clusterIdx < nQueries * nList) {

        const int32_t queryIdx = clusterIdx / nList;
        const int32_t queryByteOffset = 
            queryIdx * bytesPerEntry + maskAlignmentByteOffset;

        const int32_t listIdx = clusterIdx % nList;
        const uint32_t clusterStartLongIdx = d_clusterOffsets[listIdx] >> 6;

        // Thread counts are inclusive, so the cluster starts at the previous entry
        const int32_t relativeThreadIdx = queryThreadIdx - (listIdx == 0 ? 0 : d_threadCounts[listIdx - 1]);
        const int32_t result = __popcll(loadRowLong(
            d_alignedMaskPackedBuffer, queryByteOffset, bytesPerEntry, clusterStartLongIdx + 1 + relativeThreadIdx));

        auto clusterWarpGroup = cg::labeled_partition(cg::coalesced_threads(), clusterIdx);
        int32_t warpClusterSum = cg::reduce(clusterWarpGroup, result, cg::plus<int32_t>());

        // Clusters with no full longs are skipped, so a block can span more clusters than threads
        if (clusterWarpGroup.thread_rank() == 0) {
            if (clusterIdx - startingCluster < DefaultThreadCount) {
                atomicAdd(&d_clusterAccumScratchspace[clusterIdx - startingCluster], warpClusterSum);
            } else {
                atomicAdd(&d_out[clusterIdx], warpClusterSum);
            }
        }
    }
    __syncthreads();

    if (startingCluster + threadIdx.x < nQueries * nList) {
        atomicAdd(&d_out[startingCluster + threadIdx.x],
            d_clusterAccumScratchspace[threadIdx.x]);
    }
}

// Converts counts of inputs into percentages of total
union LegalOutputs { int32_t count; float percentage; };
struct LegalsPercentage {
    LegalOutputs* d_clusterCounts;
    const int32_t* d_clusterOffsets;
    int32_t nList;

    __device__ float operator()(int i) const {
        float countF = static_cast<float>(d_clusterCounts[i].count);
        float clusterSizeF = static_cast<float>(
            d_clusterOffsets[i % nList + 1] - d_clusterOffsets[i % nList]);
        return clusterSizeF > 0 ? countF / clusterSizeF : 0.0f;
    }
};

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
    if (nQueries == 0) {
        finishGpuOperation(*ret, blockingPromises);
        return ret;
    }

    //Gets data on mask alignment
    const uint64_t* d_alignedMaskPackedBuffer = reinterpret_cast<uint64_t*>
        (roundDown(reinterpret_cast<size_t>(d_maskPackedBuffer), sizeof(uint64_t)));
    const int32_t maskAlignmentByteOffset = 
        reinterpret_cast<size_t>(d_maskPackedBuffer) - 
        reinterpret_cast<size_t>(d_alignedMaskPackedBuffer);

    // Prepares for edge counts
    int32_t* d_counts = static_cast<int32_t*>(ret->getData());
    int32_t* d_threadCounts;
    checkGpuStatus(cudaMallocAsync(
        reinterpret_cast<void**>(&d_threadCounts), (nList + 1) * sizeof(int32_t), stream));
    // The scan's finished block counter sits after the thread counts
    uint32_t* d_finishedBlocks = reinterpret_cast<uint32_t*>(d_threadCounts + nList);
    checkGpuStatus(cudaMemsetAsync(d_finishedBlocks, 0, sizeof(uint32_t), stream));
    
    const int32_t edgeCountBlocks = (nQueries * nList + DefaultThreadCount - 1) / DefaultThreadCount;
    getEdgeCounts<<<edgeCountBlocks, DefaultThreadCount, 0, stream>>>(
        d_counts, d_threadCounts, d_finishedBlocks,
        bytesPerEntry, d_maskPackedBuffer, 
        d_alignedMaskPackedBuffer,
        maskAlignmentByteOffset, d_clusterOffsets,
        nQueries, nList);
    
    // For now each thread simply handles an inner 64 bit block
    const int32_t clusterLegalsThreads = ((bytesPerEntry * nQueries) + 7) / 8;
    const int32_t clusterLegalsBlocks = (clusterLegalsThreads + DefaultThreadCount - 1) / DefaultThreadCount;
    clusterLegalsKernel<<<clusterLegalsBlocks, DefaultThreadCount, 0, stream>>>(
        d_counts, d_threadCounts,
        d_maskPackedBuffer, d_alignedMaskPackedBuffer,
        maskAlignmentByteOffset, nQueries, 
        d_clusterOffsets, nList, bytesPerEntry
    );
    
    // Turn accumulated counts into percentages
    const auto first = thrust::counting_iterator<int>(0);
    thrust::transform(thrust::cuda::par_nosync.on(stream), first, first + nList * nQueries,
                    static_cast<float*>(ret->getData()),
                    LegalsPercentage{static_cast<LegalOutputs*>(ret->getData()), d_clusterOffsets, nList});

    checkGpuStatus(cudaGetLastError());
    checkGpuStatus(cudaFreeAsync(d_threadCounts, stream));
    finishGpuOperation(*ret, blockingPromises);
    return ret;
}

std::shared_ptr<GpuPromiseData>  mat_mul_gpu_impl (
    std::vector<const PromiseData*> blockingPromises,
    const float* d_lhsMat,
    const float* d_rhsMat,
    int32_t lhsRows,
    int32_t rhsCols,
    int32_t innerDim) {
    auto extendedPromise = funnelStreams(blockingPromises);
    auto ret = std::make_shared<GpuPromiseData>(
        static_cast<size_t>(lhsRows) *
        static_cast<size_t>(rhsCols) *
        sizeof(float), extendedPromise);

    const cublasHandle_t cublasHandle = getCublasHandle();
    checkCublasStatus(cublasSetStream(cublasHandle, extendedPromise.get()));

    // The alpha and beta are set to facilitate based basic mat mul
    const float alpha = 1;
    const float beta = 0; 

    float* d_output = static_cast<float*>(ret->getData());
    checkCublasStatus(cublasSgemm(cublasHandle,
            CUBLAS_OP_N, CUBLAS_OP_N,
            rhsCols, lhsRows, innerDim,
            &alpha,
            d_rhsMat, rhsCols,
            d_lhsMat, innerDim,
            &beta,
            d_output, rhsCols));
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
