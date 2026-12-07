#pragma once

#include <cstdint>
#include <cub/cub.cuh>
#include <math_constants.h>

constexpr static inline int32_t DefaultThreadCount = 256;

// Inclusive scan of one value per thread into d_output[0, count).
// Requires a 1D grid with blockDim.x == DefaultThreadCount, where thread i holds value i.
// Every thread of the first ceil(count / DefaultThreadCount) blocks must call this,
// and none of them may have exited before it.
// Instead of syncing the grid, the last of those blocks to finish scans every value,
// so no block ever waits on another. d_finishedBlocks must be zero before the launch.
__device__ inline void DeviceInclusiveScan(
        int32_t val, int32_t* d_output, int32_t count, uint32_t* d_finishedBlocks) {
    using BlockScan = cub::BlockScan<int32_t, DefaultThreadCount>;
    __shared__ typename BlockScan::TempStorage temp;
    __shared__ bool isLastBlock;

    // Blocks past the scanned range don't take part
    const uint32_t scanBlocks = (count + DefaultThreadCount - 1) / DefaultThreadCount;
    if (blockIdx.x >= scanBlocks) {
        return;
    }

    // Publishes this block's values before counting it as finished
    const int32_t valueIdx = blockIdx.x * DefaultThreadCount + threadIdx.x;
    if (valueIdx < count) {
        d_output[valueIdx] = val;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        isLastBlock = atomicAdd(d_finishedBlocks, 1) == scanBlocks - 1;
    }
    __syncthreads();
    if (!isLastBlock) {
        return;
    }

    // The last block sees every value, so it scans them a block at a time with a running carry
    __threadfence();
    int32_t carry = 0;
    for (int32_t base = 0; base < count; base += DefaultThreadCount) {
        const int32_t scanIdx = base + threadIdx.x;
        // Reads from L2, since other blocks' writes may not be in this SM's L1
        int32_t scanned = scanIdx < count ? __ldcg(d_output + scanIdx) : 0;
        int32_t chunkSum;
        BlockScan(temp).InclusiveSum(scanned, scanned, chunkSum);
        if (scanIdx < count) {
            d_output[scanIdx] = scanned + carry;
        }
        carry += chunkSum;
        // temp is reused next iteration
        __syncthreads();
    }
}

// Sorts one padded row and leaves the keys and IDs striped across the block.
template <int32_t SizeBound>
struct PaddedBlockTopKRadix {
    static constexpr int ThreadWidth = (SizeBound + DefaultThreadCount - 1) / DefaultThreadCount;

    using BlockLoad = cub::BlockLoad<float, DefaultThreadCount, ThreadWidth, cub::BLOCK_LOAD_TRANSPOSE>;
    using BlockSort = cub::BlockRadixSort<float, DefaultThreadCount, ThreadWidth, int>;

    union TempStorage {
        typename BlockLoad::TempStorage load;
        typename BlockSort::TempStorage sort;
    };

    static __device__ void sort(
        const float* d_keysInput, int size, TempStorage& temp,
        float (&keys)[ThreadWidth], int32_t (&indexKeys)[ThreadWidth]) {
        #pragma unroll
        for (int i = 0; i < ThreadWidth; ++i)
            indexKeys[i] = threadIdx.x * ThreadWidth + i;

        BlockLoad(temp.load).Load(d_keysInput, keys, size, -CUDART_INF_F);
        __syncthreads();

        BlockSort(temp.sort).SortDescendingBlockedToStriped(keys, indexKeys);
    }
};
