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

namespace detail {
    // Each block owns a single query row of precomputed scores.
    // nList needs to be smaller than the given size bound
    template <int32_t ListSizeBound>
    __global__ void topScoresKernel(
        const float* d_inputScores,
        const float* d_inputDistances,
        int64_t* d_outIndices,
        float* d_outDistances,
        int32_t nList,
        int32_t nProbe,
        bool excludeInvalid) {
        using BlockRank = PaddedBlockTopKRadix<ListSizeBound>;
        extern __shared__ __align__(16) unsigned char scratch[];
        auto& temp = *reinterpret_cast<typename BlockRank::TempStorage*>(scratch);
        const size_t queryIdx = blockIdx.x;
        // Isolates relevant parts of query
        const float* d_queryInputScores = d_inputScores + queryIdx * nList;
        const float* d_queryInputDistances = d_inputDistances + queryIdx * nList;
        int64_t* d_queryOutIndices = d_outIndices + queryIdx * nProbe;
        float* d_queryOutDistances = d_outDistances + queryIdx * nProbe;

        // Actually sorts
        float sortedScores[BlockRank::ThreadWidth];
        int32_t sortedIds[BlockRank::ThreadWidth];
        BlockRank::sort(d_queryInputScores, nList, temp, sortedScores, sortedIds);

        // Sets the index of any invalid scores to have -1 
        #pragma unroll
        for (int i = 0; i < BlockRank::ThreadWidth; ++i) {
            const int rank = i * DefaultThreadCount + threadIdx.x;
            if (rank < nProbe) {
                const int32_t id = sortedIds[i];
                d_queryOutDistances[rank] = d_queryInputDistances[id];
                d_queryOutIndices[rank] =
                    excludeInvalid && sortedScores[i] == -CUDART_INF_F ? -1 : id;
            }
        }
    }
}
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

// Scores combine centroid distance and beta*log(legality + eps). Empty clusters
// score -inf except for plain IVF (alphaZeroed and beta == 0).
std::shared_ptr<GpuPromiseData> predicate_log_scores_gpu_impl (
    std::vector<const PromiseData*> blockingPromises,
    const float* d_clusteredLegals,
    const float* d_clusterDist,
    int32_t nQueries,
    int32_t nList,
    bool alphaZeroed,
    float beta,
    float eps);

// Writes nProbe int64 cluster ids per query, followed by the matching
// float centroid distances gathered from d_clusterDist.
inline constexpr int MaxGpuRankingLists = 12288;

std::shared_ptr<GpuPromiseData> get_top_scores_gpu_impl (
    std::vector<const PromiseData*> blockingPromises,
    const float* d_clusterScores,
    const float* d_clusterDist,
    int32_t nQueries,
    int32_t nList,
    int32_t nProbe,
    bool exclude_invalid);
