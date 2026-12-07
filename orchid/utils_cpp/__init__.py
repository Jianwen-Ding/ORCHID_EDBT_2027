"""Convenience imports for the utils_cpp package.

This makes `import utils_cpp` work when running from the repo root, where the
project directory itself is on `sys.path`.
"""

from .utils_cpp import (
    gpu,
    prep,
    upload,
    cluster_legals,
    cluster_legals_gpu,
    evaluate_predicate_conjunctions,
    ids_to_bitmap,
    log_scale,
    mat_mul_gpu,
    upload_matrix_gpu,
    get_top_scores,
    record_time_stamp,
    predicate_log_scores_gpu,
    predicate_results_to_bitmap,
    predicate_results_to_mask,
    prepare_cluster_order,
    reorder_mask,
    topk_small,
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
