"""Synthetic end-to-end tests for the YFCC conversion recipe."""

import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import zarr

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "prepare_yfcc.py"
SPEC = importlib.util.spec_from_file_location("prepare_yfcc", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
prep = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prep)


def write_vectors(path, rows):
    matrix = np.asarray(rows, dtype="uint8")
    with path.open("wb") as out:
        np.asarray(matrix.shape, dtype="<u4").tofile(out)
        matrix.tofile(out)


def write_metadata(path, rows, tag_count=4):
    terms = np.asarray([tag for row in rows for tag in row], dtype="<i4")
    with path.open("wb") as out:
        np.asarray((len(rows), tag_count, len(terms)), dtype="<i8").tofile(out)
        np.asarray([0, *np.cumsum([len(row) for row in rows])], dtype="<i8").tofile(out)
        terms.tofile(out)
        np.ones(len(terms), dtype="<f4").tofile(out)


class PrepareYfccTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.raw = self.root / "raw"
        self.raw.mkdir()
        write_vectors(self.raw / prep.BASE, [[3, 0], [4, 0], [1, 2], [0, 3], [1, 1]])
        self.query_vectors = [[3, 0], [0, 8], [0, 4], [3, 2], [1, 1], [1, 0], [2, 1]]
        write_vectors(self.raw / prep.QUERY, self.query_vectors)
        write_metadata(self.raw / prep.BASE_META, [[2], [2, 0], [0, 2], [1], [4]], 5)
        # The first four single-tag queries use rows 0, 3, 4 and 5.
        # Tag 4 is absent from the conjunction trace.
        write_metadata(
            self.raw / prep.QUERY_META, [[2], [0, 2], [3, 2], [1], [0], [4], [2]], 5
        )
        self.hashes = {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in self.raw.iterdir()
        }
        self.recipe = {**prep.RECIPE, "source_sha256": self.hashes}
        self.kwargs = {"docs": 5, "dim": 2, "pool": 7, "trace": 4}
        zarr.config.set({"codec_pipeline.path": "zarrs.ZarrsCodecPipeline"})

    def test_masks_neighbors_and_query_order_for_both_workloads(self):
        with patch.multiple(prep, SCORE_BLOCK=2, DOC_BLOCK=2, QUERY_BLOCK=2):
            prep.write_stores(self.raw, self.root, **self.kwargs)
        mixed, single = [
            zarr.open_group(self.root / name, mode="r") for name in prep.STORES
        ]
        np.testing.assert_array_equal(
            mixed["pred_mask"][:],
            [
                [True, True, True, False, False],
                [False, True, True, False, False],
                [False] * 5,
                [False, False, False, True, False],
            ],
        )
        np.testing.assert_array_equal(
            mixed["neighbors"][:, :3], [[0, 1, 2], [2, 1, -1], [-1] * 3, [3, -1, -1]]
        )
        np.testing.assert_array_equal(mixed["neighbors"][:, 3:], -np.ones((4, 7)))
        queries = prep.normalize(np.asarray(self.query_vectors))
        np.testing.assert_array_equal(mixed["test"][:], queries[:4])
        np.testing.assert_array_equal(single["test"][:], queries[[0, 3, 4, 5]])
        for key in ("pred_mask", "neighbors"):
            np.testing.assert_array_equal(single[key][:2], mixed[key][:][[0, 3]])
        np.testing.assert_array_equal(
            single["pred_mask"][2:],
            [[False, True, True, False, False], [False, False, False, False, True]],
        )
        np.testing.assert_array_equal(single["neighbors"][2:, :2], [[2, 1], [4, -1]])
        np.testing.assert_array_equal(single["neighbors"][2:, 2:], -np.ones((2, 8)))
        np.testing.assert_array_equal(single["train"][:], mixed["train"][:])
        np.testing.assert_allclose(np.linalg.norm(mixed["train"][:], axis=1), 1)
        self.assertFalse((self.root / ".normalized.f32").exists())

    def test_rejects_insufficient_single_tag_queries(self):
        with self.assertRaisesRegex(ValueError, "fewer than 6 single-tag queries"):
            prep.write_stores(self.raw, self.root, **{**self.kwargs, "trace": 6})

    def test_verified_local_sources_and_idempotent_rerun(self):
        out = self.root / "data"
        real_write = prep.write_stores
        with (
            patch.multiple(
                prep,
                CHECKSUMS=self.hashes,
                RECIPE=self.recipe,
                DOCS=5,
                DIM=2,
                TRACE=4,
            ),
            patch.object(
                prep,
                "write_stores",
                side_effect=lambda raw, path: real_write(raw, path, **self.kwargs),
            ) as write,
        ):
            prep.prepare(out, self.raw)
            prep.prepare(out, self.raw)
            self.assertEqual(write.call_count, 1)
        self.assertEqual(
            (out / "raw/yfcc100M" / prep.BASE_META).read_bytes(),
            (self.raw / prep.BASE_META).read_bytes(),
        )

    def test_refuses_existing_store_and_bad_source(self):
        out = self.root / "data"
        out.mkdir()
        (out / prep.STORES[0]).mkdir()
        with self.assertRaisesRegex(ValueError, "Refusing to replace"):
            prep.prepare(out, self.raw)
        (out / prep.STORES[0]).rmdir()
        (self.raw / prep.QUERY).write_bytes(b"corrupt")
        with (
            patch.object(prep, "CHECKSUMS", self.hashes),
            self.assertRaisesRegex(ValueError, "SHA-256 mismatch"),
        ):
            prep.prepare(out, self.raw)
        self.assertFalse((out / prep.MANIFEST).exists())
        self.assertFalse((out / ".yfcc-preparation.lock").exists())

    def test_rejects_truncated_files(self):
        (self.raw / prep.BASE).write_bytes(b"\0" * 7)
        with self.assertRaisesRegex(ValueError, "u8bin"):
            prep.vectors(self.raw / prep.BASE, (5, 2))
        (self.raw / prep.BASE_META).write_bytes(b"\0" * 23)
        with self.assertRaisesRegex(ValueError, "spmat"):
            prep.sparse_rows(self.raw / prep.BASE_META, 5)


if __name__ == "__main__":
    unittest.main()
