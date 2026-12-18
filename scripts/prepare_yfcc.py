"""Prepare the ORCHID YFCC-10M stores from the BigANN filtered-track inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import zarr
from zarr.codecs import ZstdCodec

ROOT = Path(__file__).resolve().parents[1]
SOURCE_URL = "https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/yfcc100M/"
BASE = "base.10M.u8bin"
QUERY = "query.private.2727415019.100K.u8bin"
BASE_META = "base.metadata.10M.spmat"
QUERY_META = "query.metadata.private.2727415019.100K.spmat"
CHECKSUMS = {
    BASE: "589030afcbcc44a50ff798cec935f0980815a02eb7075b224d4f7c12febe96bf",
    BASE_META: "2f9c9a533fde31cb062edfdf5c9410f088bb5d7bf4a721ab98c47e3d2954287d",
    QUERY: "0e06b358d41c2b9f4c7f5c2bc81f80061bc4d4b38d67b3c0b23d1700a3d8734d",
    QUERY_META: "174f0e04871223f8273b9516aff7a422c91ffb01c98d573c6746cf9718c70884",
}
STORES = ("yfcc10m.zarr", "yfcc10m_single.zarr")
RECIPE = {"version": 2, "source_sha256": CHECKSUMS}
MANIFEST = "yfcc-preparation.json"
DOCS, DIM, POOL, K = 10_000_000, 192, 100_000, 10
TRACE = 1_024 + 10_000  # Reserved fitting/validation rows, then held-out test rows.
DOC_BLOCK, QUERY_BLOCK, SCORE_BLOCK = 156_250, 32, 32_768


def require_checksum(path: Path, expected: str) -> None:
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(
            f"SHA-256 mismatch for {path}: expected {expected}, got {actual}"
        )


def verified_inputs(directory: Path, fetch: bool) -> None:
    for name, digest in CHECKSUMS.items():
        path = directory / name
        if not path.exists() and fetch:
            directory.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(
                prefix=".yfcc-download-", dir=directory
            ) as tmp:
                partial = Path(tmp) / name
                request = Request(
                    SOURCE_URL + name, headers={"User-Agent": "ORCHID-YFCC/1.0"}
                )
                print(f"Downloading {name}", flush=True)
                with (
                    urlopen(request, timeout=60) as response,
                    partial.open("wb") as output,
                ):
                    shutil.copyfileobj(response, output, length=8 * 1024**2)
                require_checksum(partial, digest)
                partial.rename(path)
        else:
            require_checksum(path, digest)


def vectors(path: Path, expected: tuple[int, int]) -> np.ndarray:
    shape = tuple(map(int, np.fromfile(path, dtype="<u4", count=2)))
    if shape != expected or path.stat().st_size != 8 + expected[0] * expected[1]:
        raise ValueError(f"Unexpected u8bin header or length: {path}")
    return np.memmap(path, mode="r", dtype="uint8", offset=8, shape=expected)


def sparse_rows(path: Path, expected_rows: int) -> tuple[int, np.ndarray, np.ndarray]:
    header = np.fromfile(path, dtype="<i8", count=3)
    if len(header) != 3:
        raise ValueError(f"Truncated spmat header: {path}")
    rows, tags, nnz = map(int, header)
    offset = 24 + 8 * (rows + 1)
    if (
        rows != expected_rows
        or tags <= 0
        or nnz < 0
        or path.stat().st_size != offset + 8 * nnz
    ):
        raise ValueError(f"Unexpected spmat header or length: {path}")
    offsets = np.memmap(path, mode="r", dtype="<i8", offset=24, shape=(rows + 1,))
    if offsets[0] != 0 or offsets[-1] != nnz or np.any(offsets[1:] < offsets[:-1]):
        raise ValueError(f"Invalid spmat row offsets: {path}")
    terms = np.memmap(path, mode="r", dtype="<i4", offset=offset, shape=(nnz,))
    return tags, offsets, terms


def normalize(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float32)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("YFCC contains a zero-norm vector")
    values /= norms
    return values


def postings(
    offsets: np.ndarray, terms: np.ndarray, requested: np.ndarray, tag_count: int
):
    """Index only tags actually used by the trace, in ascending external ID order."""
    wanted = np.zeros(tag_count, dtype=bool)
    wanted[requested] = True
    parts: dict[int, list[np.ndarray]] = {int(tag): [] for tag in requested}
    for start in range(0, len(offsets) - 1, DOC_BLOCK):
        stop = min(start + DOC_BLOCK, len(offsets) - 1)
        row_offsets = offsets[start : stop + 1]
        tags = terms[row_offsets[0] : row_offsets[-1]]
        if np.any((tags < 0) | (tags >= tag_count)):
            raise ValueError("Out-of-range document tag")
        keep = wanted[tags]
        ids = np.repeat(np.arange(start, stop, dtype=np.int32), np.diff(row_offsets))[
            keep
        ]
        tags = tags[keep]
        order = np.argsort(tags, kind="stable")
        tags, ids = tags[order], ids[order]
        if tags.size:
            changes = np.flatnonzero(tags[1:] != tags[:-1]) + 1
            start_indices = np.r_[0, changes]
            for begin, end in zip(start_indices, np.r_[changes, tags.size]):
                parts[int(tags[begin])].append(np.unique(ids[begin:end]))
    return {
        tag: np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int32)
        for tag, chunks in parts.items()
    }


def matching_ids(terms: np.ndarray, tag_index: dict[int, np.ndarray]) -> np.ndarray:
    if not len(terms):
        raise ValueError("Unexpected empty YFCC query predicate")
    lists = sorted((tag_index[int(tag)] for tag in terms), key=len)
    matches = lists[0]
    for other in lists[1:]:
        if not matches.size:
            break
        matches = np.intersect1d(matches, other, assume_unique=True)
    return matches


def exact_topk(base: np.ndarray, query: np.ndarray, ids: np.ndarray, k: int = K):
    """Normalized inner product with deterministic ties (ascending external ID)."""
    best_ids = np.empty(0, dtype=np.int32)
    best_scores = np.empty(0, dtype=np.float32)
    for start in range(0, len(ids), SCORE_BLOCK):
        block = ids[start : start + SCORE_BLOCK]
        scores = np.einsum("ij,j->i", base[block], query)
        pool_ids = np.concatenate((best_ids, block))
        pool_scores = np.concatenate((best_scores, scores))
        order = np.lexsort((pool_ids, -pool_scores))[:k]
        best_ids, best_scores = pool_ids[order], pool_scores[order]
    result = np.full(k, -1, dtype=np.int64)
    result[: len(best_ids)] = best_ids
    return result


def create(group, name, shape, chunks, dtype, fill_value=0):
    return group.create_array(
        name,
        shape=shape,
        chunks=tuple(min(a, b) for a, b in zip(shape, chunks)),
        dtype=dtype,
        compressors=[ZstdCodec(level=0, checksum=False)],
        fill_value=fill_value,
    )


def write_query_arrays(
    group,
    rows,
    raw_queries,
    offsets,
    terms,
    tag_index,
    base,
    prefix_neighbors=None,
):
    queries = normalize(raw_queries[rows])
    n, d = len(rows), queries.shape[1]
    test = create(group, "test", (n, d), (1024, d), "float32")
    mask = create(group, "pred_mask", (n, len(base)), (QUERY_BLOCK, DOC_BLOCK), "bool")
    neighbors = create(group, "neighbors", (n, K), (1024, K), "int64", -1)
    test[:] = queries
    all_neighbors = np.full((n, K), -1, dtype=np.int64)
    for start in range(0, n, QUERY_BLOCK):
        stop = min(start + QUERY_BLOCK, n)
        stripe = np.zeros((stop - start, len(base)), dtype=bool)
        for i, row in enumerate(rows[start:stop]):
            ids = matching_ids(terms[offsets[row] : offsets[row + 1]], tag_index)
            stripe[i, ids] = True
            if prefix_neighbors is not None and row < len(prefix_neighbors):
                all_neighbors[start + i] = prefix_neighbors[row]
            else:
                all_neighbors[start + i] = exact_topk(base, queries[start + i], ids)
        mask[start:stop] = stripe
        if start % (QUERY_BLOCK * 16) == 0:
            print(f"{Path(group.store.root).name}: {stop}/{n} queries", flush=True)
    neighbors[:] = all_neighbors
    return all_neighbors


def write_stores(
    raw: Path,
    staging: Path,
    *,
    docs=DOCS,
    dim=DIM,
    pool=POOL,
    trace=TRACE,
) -> None:
    raw_base = vectors(raw / BASE, (docs, dim))
    raw_query = vectors(raw / QUERY, (pool, dim))
    tags, doc_offsets, doc_terms = sparse_rows(raw / BASE_META, docs)
    query_tags, offsets, terms = sparse_rows(raw / QUERY_META, pool)
    if tags != query_tags or not 0 < trace <= pool:
        raise ValueError("Inconsistent metadata vocabularies or query window")
    counts = np.diff(offsets)
    single = np.flatnonzero(counts == 1)[:trace]
    if len(single) < trace:
        raise ValueError(f"YFCC query pool has fewer than {trace} single-tag queries")
    if np.any(counts[:trace] == 0):
        raise ValueError("Unexpected empty YFCC query predicate")
    requested = np.union1d(terms[: offsets[trace]], terms[offsets[single]])
    if np.any((requested < 0) | (requested >= tags)):
        raise ValueError("Out-of-range query tag")
    tag_index = postings(doc_offsets, doc_terms, requested, tags)
    groups = [
        zarr.open_group(staging / name, mode="w", zarr_format=3) for name in STORES
    ]
    trains = [
        create(group, "train", (docs, dim), (DOC_BLOCK, 6), "float32")
        for group in groups
    ]
    scratch = staging / ".normalized.f32"
    base = np.memmap(scratch, mode="w+", dtype="float32", shape=(docs, dim))
    for start in range(0, docs, DOC_BLOCK):
        stop = min(start + DOC_BLOCK, docs)
        block = normalize(raw_base[start:stop])
        base[start:stop] = block
        for train in trains:
            train[start:stop] = block
    base.flush()
    print(
        f"Prepared {docs:,} base vectors; evaluating filtered ground truth", flush=True
    )
    truth = write_query_arrays(
        groups[0], np.arange(trace), raw_query, offsets, terms, tag_index, base
    )
    write_query_arrays(
        groups[1], single, raw_query, offsets, terms, tag_index, base, truth
    )
    del base
    scratch.unlink()


def validate_stores(directory: Path) -> None:
    for name in STORES:
        group = zarr.open_group(directory / name, mode="r")
        for key, shape, dtype in (
            ("train", (DOCS, DIM), "float32"),
            ("test", (TRACE, DIM), "float32"),
            ("pred_mask", (TRACE, DOCS), "bool"),
            ("neighbors", (TRACE, K), "int64"),
        ):
            if (
                key not in group
                or group[key].shape != shape
                or group[key].dtype != np.dtype(dtype)
            ):
                raise ValueError(f"Incomplete or incompatible output: {name}/{key}")


def prepare(directory: Path, raw: Path | None) -> None:
    zarr.config.set({"codec_pipeline.path": "zarrs.ZarrsCodecPipeline"})
    runtime_raw = directory / "raw/yfcc100M"
    source = raw if raw is not None else runtime_raw
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / ".yfcc-preparation.lock"
    try:
        handle = lock.open("x")
    except FileExistsError:
        raise ValueError(
            f"Preparation lock exists: {lock}; check for a running process"
        ) from None
    try:
        with handle:
            manifest = directory / MANIFEST
            if manifest.exists():
                if json.loads(manifest.read_text()) != RECIPE:
                    raise ValueError(
                        f"Different recipe at {manifest}; use a fresh output directory"
                    )
                validate_stores(directory)
                for name in (BASE_META, QUERY_META):
                    require_checksum(runtime_raw / name, CHECKSUMS[name])
                print(f"YFCC is already prepared in {directory}", flush=True)
                return
            for name in STORES:
                target = directory / name
                if target.exists() or target.is_symlink():
                    raise ValueError(
                        f"Refusing to replace {target}; use a fresh output directory"
                    )
            verified_inputs(source, fetch=raw is None)
            runtime_raw.mkdir(parents=True, exist_ok=True)
            for name in (BASE_META, QUERY_META):
                dest = runtime_raw / name
                if dest.exists() or dest.is_symlink():
                    require_checksum(dest, CHECKSUMS[name])
                else:
                    with tempfile.TemporaryDirectory(
                        prefix=".yfcc-metadata-", dir=runtime_raw
                    ) as tmp:
                        partial = Path(tmp) / name
                        shutil.copyfile(source / name, partial)
                        require_checksum(partial, CHECKSUMS[name])
                        partial.rename(dest)
            with tempfile.TemporaryDirectory(
                prefix=".yfcc-preparation-", dir=directory
            ) as tmp:
                stage = Path(tmp)
                write_stores(source, stage)
                validate_stores(stage)
                (stage / MANIFEST).write_text(json.dumps(RECIPE, indent=2) + "\n")
                for name in (*STORES, MANIFEST):
                    (stage / name).rename(directory / name)
            print(f"YFCC ready in {directory}", flush=True)
    finally:
        lock.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--raw-dir", type=Path, help="Use four existing checksum-verified BigANN files"
    )
    args = parser.parse_args()
    try:
        prepare(
            args.output_dir.resolve(), args.raw_dir.resolve() if args.raw_dir else None
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"YFCC preparation failed: {exc}\n")


if __name__ == "__main__":
    main()
