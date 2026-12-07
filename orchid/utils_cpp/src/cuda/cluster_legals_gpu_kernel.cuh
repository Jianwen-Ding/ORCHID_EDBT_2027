#pragma once

#include "utils_gpu_interface.cuh"

#ifdef __CUDACC__
#include "gpu_helpers.cuh"

#include <thrust/scan.h>
#include <thrust/transform.h>
#include <thrust/iterator/counting_iterator.h>
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>

namespace cg = cooperative_groups;
#include <thrust/system/cuda/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/transform_scan.h>

#include <algorithm>
#include <limits>

// This implements basic predicate kernels 

#endif

std::shared_ptr<GpuPromiseData> predicate_results_to_bitmap_gpu_impl (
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
    int64_t postingEntries);


std::shared_ptr<GpuPromiseData> cluster_legals_preordered_packed_gpu_impl (
    std::vector<const PromiseData*> blockingPromises,
    const uint8_t* d_maskPackedBuffer,
    int32_t nQueries,
    int32_t nDocs,
    const int32_t* d_clusterOffsets,
    const int32_t* d_clusterCounts,
    int32_t nList);



// Runs matrix multiplication
std::shared_ptr<GpuPromiseData>  mat_mul_gpu_impl (
    std::vector<const PromiseData*> blockingPromises,
    const float* d_lhsMat,
    const float* d_rhsMat,
    int32_t lhsRows,
    int32_t rhsCols,
    int32_t innerDim);

std::shared_ptr<const ReadbackPromiseData> get_top_rankings_gpu_impl (
    std::vector<const PromiseData*> blockingPromises,
    const float* d_clusteredLegals,
    const float* d_clusterDist,
    int32_t nQueries,
    int32_t nList,
    int32_t nProbe,
    bool alphaZeroed,
    float beta,
    float eps);
