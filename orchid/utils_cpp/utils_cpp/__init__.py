"""Python bindings for cluster legals kernels."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import numpy as np

from . import _cluster_legals as _impl

if TYPE_CHECKING:
    import torch

prepare_cluster_order = _impl.prepare_cluster_order
reorder_mask = _impl.reorder_mask
gpu = _impl.gpu
prep = gpu.prep
upload = gpu.upload


def topk_small(
    scores: np.ndarray,
    k: int,
    out: np.ndarray | None = None,
    threads: int = 0,
) -> np.ndarray:
    """Return descending top-k column IDs for each contiguous float32 row."""
    scores = np.asarray(scores)
    if scores.dtype != np.float32 or not scores.flags.c_contiguous:
        raise ValueError("scores must be a C-contiguous float32 array")
    if scores.ndim != 2:
        raise ValueError("scores must be two-dimensional")
    k = int(k)
    if k <= 0 or k > scores.shape[1]:
        raise ValueError("k must be in [1, scores.shape[1]]")
    if out is None:
        out = np.empty((scores.shape[0], k), dtype=np.int64)
    elif (
        out.dtype != np.int64
        or not out.flags.c_contiguous
        or out.shape != (scores.shape[0], k)
    ):
        raise ValueError("out must be a C-contiguous int64 array of shape (rows, k)")
    return _impl.topk_small_out(scores, k, out, int(threads))


def ids_to_bitmap(
    offsets: np.ndarray,
    ids: np.ndarray,
    n_docs: int,
    out: np.ndarray | None = None,
    clear: bool = True,
    threads: int = 0,
    validate: bool = True,
) -> np.ndarray:
    """Materialize batched CSR document-ID lists as packed bitmaps.

    Each query owns one output row, so the C++ kernel can parallelize across
    queries without atomics. Bit order matches ``np.packbits(...,
    bitorder="little")``. Inputs are range-checked here rather than in the
    per-ID C++ loop. Trusted hot paths can pass ``validate=False`` after
    validating the result set during preparation.
    """
    offsets = np.ascontiguousarray(offsets, dtype=np.int64)
    ids = np.ascontiguousarray(ids, dtype=np.uint32)
    n_docs = int(n_docs)
    if n_docs <= 0:
        raise ValueError("n_docs must be positive")
    if validate and ids.size and int(ids.max()) >= n_docs:
        raise ValueError("ids contains a document ID outside [0, n_docs)")
    if out is None:
        out = np.empty((offsets.size - 1, (n_docs + 7) // 8), dtype=np.uint8)
    return _impl.ids_to_bitmap_out(offsets, ids, n_docs, out, clear, threads)


predicate_results_to_bitmap = _impl.predicate_results_to_bitmap_out


def predicate_results_to_mask(
    posting_lists: list[np.ndarray | None],
    dense_masks: list[np.ndarray | None],
    n_docs: int,
    out: np.ndarray | None = None,
    threads: int = 0,
) -> np.ndarray:
    """Materialize predicate results as one byte per document.

    Dense inputs are already byte masks and are copied into ``out`` by the C++
    kernel. Sparse inputs are scattered into the same output layout. The
    returned array has shape ``(n_queries, n_docs)`` and contains only zero and
    one.
    """
    n_queries = len(posting_lists)
    if len(dense_masks) != n_queries:
        raise ValueError("dense_masks must have one entry per query")
    n_docs = int(n_docs)
    if n_docs <= 0:
        raise ValueError("n_docs must be positive")
    if out is None:
        out = np.empty((n_queries, n_docs), dtype=np.uint8)
    elif out.dtype != np.uint8 or not out.flags.c_contiguous:
        raise ValueError("out must be a C-contiguous uint8 array")
    return _impl.predicate_results_to_mask_out(
        posting_lists, dense_masks, n_docs, out, int(threads)
    )

def cluster_legals_gpu(
    mask_packed: gpu.byte_gpu_span,
    cluster_offsets: np.ndarray,
    cluster_counts: np.ndarray,
    n_queries: int,
    n_docs: int,
) -> tuple[gpu.float_gpu_span,  asyncio.Future]:
    """Gets the percentage of active predicates in each cluster"""
    if cluster_offsets is None or cluster_counts is None:
        raise ValueError("cluster_offsets and cluster_counts are required")
    n_list = int(cluster_counts.shape[0])

    gpu.upload(
        cluster_offsets_gpu := gpu.prep(cluster_offsets),
        cluster_counts_gpu := gpu.prep(cluster_counts))

    percentage_span = gpu.cluster_legals_preordered_packed(
        mask_packed, n_queries, n_docs, cluster_offsets_gpu, cluster_counts_gpu, n_list)
    
    end_stamp = percentage_span.promise.get_end_time_stamp()
    return (percentage_span, end_stamp)


def upload_matrix_gpu(mat: torch.Tensor) -> gpu.float_gpu_span:
    """Upload a 2D float32 CPU tensor to the GPU once, for reuse across mat_mul_gpu calls."""
    import torch

    if mat.device.type != "cpu":
        raise ValueError("upload_matrix_gpu tensor must be on CPU")
    if mat.dtype != torch.float32:
        raise TypeError("upload_matrix_gpu tensor must be float32")
    if mat.ndim != 2:
        raise ValueError("upload_matrix_gpu tensor must be two-dimensional")
    gpu.upload(span := gpu.prep(mat.detach().contiguous().numpy()))
    return span


def mat_mul_gpu (
    mat_lhs: torch.Tensor,
    mat_rhs: torch.Tensor | gpu.float_gpu_span,
    rhs_shape: tuple[int, int] | None = None,
) -> tuple[gpu.float_gpu_span, asyncio.Future, asyncio.Future]:
    """
    Does a matmul of a cpu tensor with a cpu tensor or an already uploaded gpu span.

    Pass a span from upload_matrix_gpu as mat_rhs (with rhs_shape) to avoid
    re-uploading a matrix that is reused across calls.

    Returns resulting gpu tensor and the start and end time stamps of process.
    """

    import torch

    rhs_uploaded = isinstance(mat_rhs, gpu.GpuBuffer)
    if rhs_uploaded:
        if rhs_shape is None:
            raise ValueError("rhs_shape is required when mat_rhs is a gpu span")
        rhs_rows, rhs_cols = (int(v) for v in rhs_shape)
    else:
        if mat_rhs.device.type != "cpu":
            raise ValueError("mat_mul_gpu tensors must be on CPU")
        if mat_rhs.dtype != torch.float32:
            raise TypeError("mat_mul_gpu tensors must be float32")
        if mat_rhs.ndim != 2:
            raise ValueError("mat_mul_gpu tensors don't match dimensionally")
        rhs_rows, rhs_cols = mat_rhs.shape

    # Ensures tensor correctness
    if mat_lhs.device.type != "cpu":
        raise ValueError("mat_mul_gpu tensors must be on CPU")
    if mat_lhs.dtype != torch.float32:
        raise TypeError("mat_mul_gpu tensors must be float32")
    if mat_lhs.ndim != 2 or mat_lhs.size(1) != rhs_rows:
        raise ValueError("mat_mul_gpu tensors don't match dimensionally")

    # Uploads matrices to the gpu
    numpy_mat_lhs = mat_lhs.detach().contiguous().numpy()
    if rhs_uploaded:
        start_promise = gpu.upload(gpu_mat_lhs := gpu.prep(numpy_mat_lhs))
        gpu_mat_rhs = mat_rhs
    else:
        numpy_mat_rhs = mat_rhs.detach().contiguous().numpy()
        start_promise = gpu.upload(
            gpu_mat_lhs := gpu.prep(numpy_mat_lhs),
            gpu_mat_rhs := gpu.prep(numpy_mat_rhs))

    # Get matrix dimensions and send actually do mat mul
    lhs_rows = mat_lhs.size(0)
    inner_dim = mat_lhs.size(1)
    result_span = gpu.mat_mul(
        gpu_mat_lhs, gpu_mat_rhs, lhs_rows, rhs_cols, inner_dim)

    # Gets start and end of stamp
    start_stamp = start_promise.get_start_time_stamp()
    end_stamp = result_span.promise.get_end_time_stamp()

    return (result_span, start_stamp, end_stamp)

def predicate_log_scores_gpu(
    clustered_legals: gpu.float_gpu_span,
    cluster_dist: gpu.float_gpu_span,
    n_queries: int,
    n_list: int,
    alpha_zeroed: bool,
    beta: float,
    eps: float = 1e-9,
) -> tuple[gpu.float_gpu_span, asyncio.Future]:
    """Return a GPU span of routing scores and its completion timestamp.

    Scores combine vector distance and beta*log(legality + eps). Empty
    clusters score -inf except for plain IVF (alpha_zeroed and beta=0).
    """
    score_span = gpu.predicate_log_scores(
        clustered_legals, cluster_dist, int(n_queries), int(n_list),
        bool(alpha_zeroed), float(beta), float(eps),
    )
    end_stamp = score_span.promise.get_end_time_stamp()
    return (score_span, end_stamp)


def record_time_stamp(stream: int) -> asyncio.Future:
    """Return a future for the GPU time stamp at the current end of an external Cuda stream.

    stream is an integer handle, e.g. from faiss.cast_cudastream_t_to_integer.
    The stamp is taken once all work already queued on that stream has finished.
    """
    return gpu.record_time_stamp(int(stream))


def get_top_scores(
    cluster_scores: gpu.float_gpu_span,
    cluster_dist: gpu.float_gpu_span,
    n_queries: int,
    n_list: int,
    n_probe: int,
    *,
    exclude_invalid: bool = False,
) -> tuple[gpu.i64_gpu_span, gpu.float_gpu_span, asyncio.Future]:
    """
    Return GPU spans of top-n_probe cluster IDs and their distances, and a timestamp.

    IDs are int64 and ordered by descending score. Distances are gathered from
    cluster_dist. Set exclude_invalid to mark probes with a score of -inf as -1.
    Both spans stay on the GPU and can be passed to a GPU index's
    search_preassigned as Iq and Dq once its stream waits on their promise.
    """

    return gpu.get_top_scores(
        cluster_scores, cluster_dist, int(n_queries), int(n_list), int(n_probe),
        bool(exclude_invalid),
    )


def cluster_legals(
    mask_packed: np.ndarray,
    cluster_offsets: np.ndarray,
    cluster_counts: np.ndarray,
    out: np.ndarray | None = None,
    threads: int = 0,
) -> np.ndarray:
    if cluster_offsets is None or cluster_counts is None:
        raise ValueError("cluster_offsets and cluster_counts are required")
    if out is None:
        n_queries = int(mask_packed.shape[0])
        n_list = int(cluster_counts.shape[0])
        out = np.empty((n_queries, n_list), dtype=np.float32)
    return _impl.cluster_legals_preordered_packed_out(
        mask_packed, cluster_offsets, cluster_counts, out, threads
    )


def log_scale(
    in_arr: np.ndarray,
    beta: float,
    out: np.ndarray | None = None,
    eps: float = 1e-9,
    threads: int = 0,
) -> np.ndarray:
    if out is None:
        out = np.empty_like(in_arr, dtype=np.float32)
    return _impl.log_scale_out(in_arr, float(beta), out, float(eps), threads)


def evaluate_predicate_conjunctions(
    keys: np.ndarray,
    counts: np.ndarray,
    sparse_offsets: np.ndarray,
    postings: np.ndarray,
    dense_rows: np.ndarray,
    dense_masks: np.ndarray,
    n_docs: int,
    query_offsets: np.ndarray,
    query_terms: np.ndarray,
    packed: bool = True,
    threads: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a batch of same-field categorical conjunctions.

    Returns per-query kinds, sparse CSR results, dense-row mappings, and the
    representation-native dense result matrix. Sparse results remain
    document-ID lists; this kernel does not perform final materialization.
    """
    return _impl.evaluate_predicate_conjunctions(
        np.ascontiguousarray(keys, dtype=np.int64),
        np.ascontiguousarray(counts, dtype=np.int64),
        np.ascontiguousarray(sparse_offsets, dtype=np.int64),
        np.ascontiguousarray(postings, dtype=np.uint32),
        np.ascontiguousarray(dense_rows, dtype=np.int32),
        np.ascontiguousarray(dense_masks, dtype=np.uint8),
        int(n_docs),
        np.ascontiguousarray(query_offsets, dtype=np.int64),
        np.ascontiguousarray(query_terms, dtype=np.int64),
        bool(packed),
        int(threads),
    )


__all__ = [
    "gpu",
    "prep",
    "upload",
    "topk_small",
    "cluster_legals",
    "cluster_legals_gpu",
    "evaluate_predicate_conjunctions",
    "ids_to_bitmap",
    "log_scale",
    "mat_mul_gpu",
    "upload_matrix_gpu",
    "get_top_scores",
    "record_time_stamp",
    "predicate_log_scores_gpu",
    "predicate_results_to_bitmap",
    "predicate_results_to_mask",
    "prepare_cluster_order",
    "reorder_mask",
]
