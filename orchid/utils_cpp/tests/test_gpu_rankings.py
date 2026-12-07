"""Check GPU scoring, rankings and gathered distances against the CPU routing contract."""

import unittest

import numpy as np

from utils_cpp import (
    cluster_legals,
    cluster_legals_gpu,
    get_top_scores,
    gpu,
    mat_mul_gpu,
    predicate_log_scores_gpu,
    upload_matrix_gpu,
)


class GpuRankingsTest(unittest.IsolatedAsyncioTestCase):
    def upload(self, values):
        try:
            span = gpu.prep(np.ascontiguousarray(values, dtype=np.float32))
            gpu.upload(span)
            return span
        except RuntimeError as error:
            if "GPU backend not compiled" in str(error):
                self.skipTest("GPU backend not compiled")
            raise

    async def check_rankings(self, legals, distances, k, alpha_zeroed, beta, eps=0.0):
        rows, cols = distances.shape
        # Separate uploads exercise synchronization between the input streams.
        legal_span, distance_span = self.upload(legals), self.upload(distances)
        scores = distances.copy()
        if not (alpha_zeroed and beta == 0):
            if beta != 0:
                with np.errstate(divide="ignore", invalid="ignore"):
                    scores += np.float32(beta) * np.log(legals + np.float32(eps))
            scores[legals <= 0] = -np.inf
        expected = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        for _ in range(2):
            score_span, score_timestamp = predicate_log_scores_gpu(
                legal_span, distance_span, rows, cols, alpha_zeroed, beta, eps=eps)
            actual_scores = np.asarray(await score_span.collect_to_cpu())
            self.assertEqual(actual_scores.size, rows * cols)
            np.testing.assert_allclose(
                actual_scores.reshape(rows, cols), scores, rtol=1e-5, atol=1e-5)
            self.assertGreaterEqual(await score_timestamp, 0.0)

            result, distance_result, timestamp = get_top_scores(
                score_span, distance_span, rows, cols, k)
            actual = np.asarray(await result.collect_to_cpu())
            self.assertEqual(actual.dtype, np.dtype(np.int64))
            self.assertEqual(actual.size, rows * k)
            np.testing.assert_array_equal(actual.reshape(rows, k), expected)
            actual_distances = np.asarray(await distance_result.collect_to_cpu())
            self.assertEqual(actual_distances.dtype, np.dtype(np.float32))
            self.assertEqual(actual_distances.size, rows * k)
            np.testing.assert_array_equal(
                actual_distances.reshape(rows, k),
                np.take_along_axis(distances, expected, axis=1),
            )
            self.assertGreaterEqual(await timestamp, 0.0)

    async def test_rectangular_batches_and_full_topk(self):
        rng = np.random.default_rng(42)
        for rows, cols, k in [(1, 1, 1), (2, 7, 3), (9, 3, 3),
                              (3, 129, 65), (2, 256, 256), (5, 257, 257)]:
            legals = rng.uniform(0.01, 1, (rows, cols)).astype(np.float32)
            legals[:, ::3] = 0
            distances = rng.standard_normal((rows, cols), dtype=np.float32)
            for alpha_zeroed, beta in [(False, 0.0), (False, 2.0),
                                       (True, 2.0), (True, -1.0), (True, 0.0)]:
                with self.subTest(rows=rows, cols=cols, k=k,
                                  alpha_zeroed=alpha_zeroed, beta=beta):
                    await self.check_rankings(legals, distances, k, alpha_zeroed, beta)

    async def test_block_sort_boundaries(self):
        rng = np.random.default_rng(43)
        for cols, k in ((4096, 4096), (4097, 23), (12288, 12288)):
            # Spaced scores avoid ambiguous ordering from CPU/GPU log rounding.
            distances = np.stack([
                rng.permutation(cols).astype(np.float32) * 16 + 0.25,
                rng.permutation(cols).astype(np.float32) * 16 + 0.75,
            ])
            legals = np.full((2, cols), 0.5, np.float32)
            legals[:, ::3] = 0
            for alpha_zeroed, beta in ((False, 0.0), (False, 2.0),
                                       (True, -1.0), (True, 0.0)):
                with self.subTest(cols=cols, k=k, alpha_zeroed=alpha_zeroed, beta=beta):
                    await self.check_rankings(legals, distances, k, alpha_zeroed, beta)

    async def test_rejects_more_than_12288_clusters(self):
        scores = self.upload(np.zeros((1, 12289), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "at most 12288 clusters"):
            get_top_scores(scores, scores, 1, 12289, 1)

    async def test_ties_keep_ascending_cluster_ids(self):
        for cols in (7, 257, 4097):
            with self.subTest(cols=cols):
                await self.check_rankings(np.ones((3, cols), np.float32),
                                          np.zeros((3, cols), np.float32),
                                          cols, False, 1.0)

    async def test_zero_legality_cannot_displace_eligible_probes(self):
        await self.check_rankings(np.array([[0, 1e-12, 1]], np.float32),
                                  np.array([[1000, 10, -100]], np.float32),
                                  2, True, 0.1)

    async def test_empty_batch(self):
        await self.check_rankings(np.empty((0, 7), np.float32),
                                  np.empty((0, 7), np.float32), 3, False, 1.0)

    async def test_all_ineligible_clusters_keep_valid_ids(self):
        # Padded -inf entries must sort after real -inf entries, even for full top-k.
        for cols in (7, 257, 4097):
            with self.subTest(cols=cols):
                await self.check_rankings(np.zeros((2, cols), np.float32),
                                          np.ones((2, cols), np.float32),
                                          cols, False, 0.0)

    async def test_epsilon_does_not_make_empty_clusters_eligible(self):
        for beta in (0.0, 0.5, -1.0):
            with self.subTest(beta=beta):
                await self.check_rankings(
                    np.array([[0, 0.25, 1]], np.float32),
                    np.array([[1000.125, 1.875, -0.625]], np.float32),
                    2, False, beta, eps=1e-9,
                )

    async def test_rectangular_matmul_with_transposed_input(self):
        self.upload(np.zeros(1, dtype=np.float32))
        import torch

        left = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        right = torch.arange(12, dtype=torch.float32).reshape(4, 3).T
        span, start, end = mat_mul_gpu(left, right)
        actual = np.asarray(await span.collect_to_cpu()).reshape(2, 4)
        np.testing.assert_array_equal(actual, (left @ right).numpy())
        self.assertGreaterEqual(await end, await start)

        # A right-hand matrix uploaded once can be reused across calls.
        right_span = upload_matrix_gpu(right)
        for _ in range(2):
            span, start, end = mat_mul_gpu(left, right_span, tuple(right.shape))
            actual = np.asarray(await span.collect_to_cpu()).reshape(2, 4)
            np.testing.assert_array_equal(actual, (left @ right).numpy())
            self.assertGreaterEqual(await end, await start)
        with self.assertRaisesRegex(ValueError, "rhs_shape"):
            mat_mul_gpu(left, right_span)
        with self.assertRaisesRegex(ValueError, "dimensionally"):
            mat_mul_gpu(left, right_span, (4, 3))

    async def test_cluster_legality_multiple_bitmap_rows(self):
        self.upload(np.zeros(1, dtype=np.float32))
        rng = np.random.default_rng(42)
        for sizes in ([3, 5, 0, 56, 64, 451, 40985, 103],
                      [192, *([0] * 510), 192],
                      [192, *([0] * 8191), 192]):
            with self.subTest(n_clusters=len(sizes)):
                counts = np.array(sizes, dtype=np.int32)
                offsets = np.array([0, *np.cumsum(counts)], dtype=np.int32)
                n_docs = int(offsets[-1])
                masks = rng.integers(0, 256, (3, (n_docs + 7) // 8), dtype=np.uint8)
                bitmap = gpu.prep(masks)
                gpu.upload(bitmap)
                span, _ = cluster_legals_gpu(bitmap, offsets, counts, masks.shape[0], n_docs)
                expected = cluster_legals(masks, offsets, counts)
                actual = np.asarray(await span.collect_to_cpu()).reshape(expected.shape)
                np.testing.assert_allclose(actual, expected)

    async def test_benchmark_ranking_marks_ineligible_probes(self):
        scores = self.upload([[2.0, -np.inf, 1.0]])
        distances = self.upload([[12.0, 13.0, 14.0]])
        ids, ranked_distances, _ = get_top_scores(
            scores, distances, 1, 3, 3, exclude_invalid=True
        )
        np.testing.assert_array_equal(await ids.collect_to_cpu(), [0, 2, -1])
        np.testing.assert_array_equal(await ranked_distances.collect_to_cpu(), [12.0, 14.0, 13.0])


if __name__ == "__main__":
    unittest.main()
