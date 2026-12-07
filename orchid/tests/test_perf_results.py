import asyncio
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

from perf_results import (
    BASELINE_TIMING_STAGES,
    CLUSTER_TIMING_STAGES,
    IVF_TIMING_STAGES,
    ORCHID_TIMING_STAGES,
    Measurement,
    SweepResult,
    format_sweep_summary,
    recall_at_k,
    require_iteration_agreement,
    require_measurement_convergence,
    run_measured_iterations,
    run_measured_iterations_async,
    summarize_timings,
    write_timing_results,
    write_sweep_results,
)


class AsyncMeasurementTest(unittest.IsolatedAsyncioTestCase):
    async def test_waits_for_iterations_and_preserves_measurements(self):
        for adaptive in (False, True):
            options = dict(warmup=1, iterations=5, num_queries=10)
            if adaptive:
                options.update(min_iterations=3, qps_relative_ci_half_width=0.05)
            expected_calls = []
            with patch("perf_results.perf_counter", side_effect=range(10)):
                expected = run_measured_iterations(expected_calls.append, **options)
            actual_calls = []

            async def execute(record):
                await asyncio.sleep(0)
                actual_calls.append(record)

            with patch("perf_results.perf_counter", side_effect=range(10)):
                actual = await run_measured_iterations_async(execute, **options)
            self.assertEqual(actual, expected)
            self.assertEqual(actual_calls, expected_calls)


class PerfResultsTest(unittest.TestCase):
    def test_summary_devices_follow_gpu_routing_and_ivf_fallback(self) -> None:
        result = SweepResult(
            parameter=16, recall=0.75, qps=1000.0, timing_samples=2,
            timing_summary={
                f"{stage}_{stat}_ms": 1.0
                for stage in CLUSTER_TIMING_STAGES for stat in ("median", "p95")
            },
        )
        for gpu, gpu_ranking in ((False, False), (True, True), (True, False)):
            with self.subTest(gpu=gpu, gpu_ranking=gpu_ranking):
                summary = format_sweep_summary(
                    result, method="orchid" if gpu_ranking else "ivf", dataset="sift12",
                    gpu=gpu, gpu_build=False, num_queries=17, batch_size=16,
                    measured_passes=1, warmup=0, k=10,
                    gpu_cluster_ranking=gpu_ranking,
                )
                rows = {line.split("  ")[0]: line for line in summary.splitlines()}
                self.assertIn("GPU+H2D" if gpu else "CPU", rows["Mask materialization"])
                if gpu_ranking:
                    self.assertIn("GPU+H2D", rows["Cluster score preparation"])
                    self.assertEqual(rows["Cluster scoring / ranking"].split()[4], "GPU")
                    self.assertIn("stay on GPU and are passed to FAISS directly", summary)
                    self.assertNotIn("GPU+D2H", summary)
                    self.assertNotIn("copying cluster IDs back to CPU", summary)
                else:
                    self.assertIn("CPU", rows["Cluster scoring"])
                    self.assertIn("CPU", rows["Cluster ranking"])
                    self.assertNotIn("GPU+D2H", summary)
                self.assertIn("GPU" if gpu else "CPU", rows["Vector search"])
                self.assertNotIn("copying the mask back to CPU", summary)
                if gpu:
                    self.assertIn("the mask stays on GPU", summary)
                else:
                    self.assertNotIn("H2D", summary)

    def test_public_timing_stage_vocabularies(self) -> None:
        self.assertEqual(
            BASELINE_TIMING_STAGES,
            (
                "predicate_eval",
                "mask_materialize",
                "vector_search",
                "other",
                "total",
            ),
        )
        self.assertEqual(
            CLUSTER_TIMING_STAGES,
            (
                "predicate_eval",
                "mask_materialize",
                "cluster_scoring",
                "cluster_rank",
                "search_prep",
                "vector_search",
                "other",
                "total",
            ),
        )
        self.assertIs(ORCHID_TIMING_STAGES, CLUSTER_TIMING_STAGES)
        self.assertIs(IVF_TIMING_STAGES, CLUSTER_TIMING_STAGES)

    def test_measured_iterations_handle_warmup_and_qps(self) -> None:
        calls: list[bool] = []
        resets: list[bool] = []

        with patch(
            "perf_results.perf_counter", side_effect=[10.0, 11.0, 12.0, 13.0]
        ):
            measurement = run_measured_iterations(
                calls.append,
                warmup=2,
                iterations=3,
                num_queries=100,
                before_measure=lambda: resets.append(True),
            )

        self.assertEqual(calls, [False, False, True, True, True])
        self.assertEqual(resets, [True])
        self.assertEqual(measurement.elapsed_seconds, 3.0)
        self.assertEqual(measurement.qps, 100.0)
        self.assertEqual(measurement.iteration_qps, (100.0, 100.0, 100.0))

    def test_adaptive_measurement_stops_at_minimum_when_precise(self) -> None:
        calls: list[bool] = []

        with patch(
            "perf_results.perf_counter", side_effect=[10.0, 11.0, 12.0, 13.0]
        ):
            measurement = run_measured_iterations(
                calls.append,
                warmup=1,
                iterations=30,
                min_iterations=3,
                qps_relative_ci_half_width=0.05,
                num_queries=100,
            )

        self.assertEqual(calls, [False, True, True, True])
        self.assertEqual(measurement.iteration_qps, (100.0, 100.0, 100.0))
        self.assertEqual(measurement.qps_ci_lower, 100.0)
        self.assertEqual(measurement.qps_ci_upper, 100.0)
        self.assertEqual(measurement.qps_relative_ci_half_width, 0.0)
        self.assertTrue(measurement.converged)

    def test_adaptive_measurement_uses_cap_when_not_precise(self) -> None:
        with patch(
            "perf_results.perf_counter",
            side_effect=[0.0, 1.0, 3.0, 4.0, 6.0, 7.0],
        ):
            measurement = run_measured_iterations(
                lambda _: None,
                warmup=0,
                iterations=5,
                min_iterations=3,
                qps_relative_ci_half_width=0.05,
                num_queries=100,
            )

        self.assertEqual(len(measurement.iteration_qps), 5)
        self.assertAlmostEqual(measurement.qps, 500 / 7)
        self.assertGreater(measurement.qps_relative_ci_half_width, 0.05)
        self.assertFalse(measurement.converged)
        with self.assertRaisesRegex(RuntimeError, r"did not converge.*runs=5"):
            require_measurement_convergence(
                measurement,
                context="n_probe=1",
            )

    def test_two_iteration_agreement_accepts_five_percent_or_less(self) -> None:
        require_iteration_agreement(
            Measurement(2.0, 97.5, (100.0, 95.0)),
            context="n_probe=16",
        )

    def test_two_iteration_agreement_rejects_more_than_five_percent(self) -> None:
        with self.assertRaisesRegex(
            RuntimeError,
            r"n_probe=16.*run 1=100\.00 QPS.*run 2=94\.00 QPS.*6\.00%",
        ):
            require_iteration_agreement(
                Measurement(2.0, 97.0, (100.0, 94.0)),
                context="n_probe=16",
            )

    def test_iteration_agreement_ignores_non_two_run_measurements(self) -> None:
        require_iteration_agreement(
            Measurement(3.0, 90.0, (100.0, 70.0, 100.0)),
            context="n_probe=16",
        )

    def test_recall_matches_perf_semantics(self) -> None:
        labels = np.array([[1, 2], [8, 9]], dtype=np.int64)
        ground_truth = np.array([[2, 3], [8, 7]], dtype=np.int64)
        self.assertEqual(recall_at_k(labels, ground_truth, 2), 0.5)

    def test_timing_summary_uses_seconds_and_expected_samples(self) -> None:
        timings = np.array([[0.001, 0.004], [0.003, 0.008]])
        summary = summarize_timings(timings, ("prepare", "search"), expected_samples=2)
        self.assertEqual(summary["prepare_median_ms"], 2.0)
        self.assertEqual(summary["search_median_ms"], 6.0)
        self.assertAlmostEqual(summary["prepare_p95_ms"], 2.9)

    def test_writers_keep_recall_qps_and_stage_timings_in_local_csvs(self) -> None:
        results = [
            SweepResult(
                parameter=16,
                recall=0.75,
                qps=123.456,
                timing_samples=3,
                timing_summary={"search_median_ms": 1.5},
            )
        ]
        with TemporaryDirectory() as directory:
            timings = write_timing_results(
                results, directory, "method", parameter_name="ef_search"
            )
            self.assertEqual(
                Path(timings).read_text(),
                "ef_search,samples,qps,search_median_ms\n16,3,123.456,1.5\n",
            )
            curve = write_sweep_results(
                results, directory, "method", parameter_name="ef_search"
            )
            self.assertEqual(
                curve.read_text(), "ef_search,recall,qps\n16,0.75,123.456\n"
            )


if __name__ == "__main__":
    unittest.main()
