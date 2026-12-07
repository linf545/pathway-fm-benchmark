#!/usr/bin/env python3
"""E2: CPU-only, exact test-to-training Morgan-r2 Tanimoto analysis.

Uses precomputed Morgan r2/2048 feature files for NP-likeness, NP classification,
and PMN where those files match the task. KEGG has no listed feature file, so its
small (5,288-row) fingerprint set is generated in RAM only. No E2 fingerprint
cache is created; old E2 per-compound results are reused.

For large datasets, a multi-process RDKit BulkTanimotoSimilarity search uses an
*exact* popcount upper bound to avoid provably unnecessary comparisons. This
is not approximate nearest-neighbor search. The >400k-compound NP-likeness task
still requires substantial CPU work across 10 splits.

Outputs: results/e2_similarity/{per_compound/,summary_by_seed.tsv,
summary_across_seeds.tsv,test_train_similarity_distributions.png}

PlantCyc compound-pair similarity needs a separate endpoint-aware analysis.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.warning")
RDLogger.DisableLog("rdApp.error")
TASKS = ("np_likeness", "np_classification", "pmn", "kegg")
NBITS = 2048

# Fork-inherited by CPU workers; avoids copying the RDKit fingerprint list for
# every query or seed. This script targets the Linux host used for the benchmark.
_WORKER_FPS = None
_WORKER_GROUPS = None
_WORKER_WEIGHTS = None
_WORKER_ORDERS = None


def task_table(root: Path, task: str) -> tuple[pd.DataFrame, str]:
    if task == "np_likeness":
        key = "compound_id"
        path = root / "data/tasks/np_likeness/np_likeness_task.tsv"
        d = pd.read_csv(path, sep="\t", usecols=[key, "canonical_smiles", "murcko_scaffold"])
    elif task == "np_classification":
        key = "np_task_id"
        path = root / "data/tasks/np_classification/npclassifier_label_task.tsv"
        d = pd.read_csv(path, sep="\t")
    elif task == "pmn":
        key = "task_compound_id"
        path = root / "data/tasks/bao_plant_pathway/bao_plant_pathway_task.tsv"
        d = pd.read_csv(path, sep="\t", usecols=[key, "canonical_smiles", "murcko_scaffold", "dataset_name"])
    elif task == "kegg":
        key = "internal_compound_id"
        path = root / "data/splits/kegg_pathway/kegg_pathway_random_split_seed2026.tsv"
        d = pd.read_csv(path, sep="\t", usecols=[key, "canonical_smiles", "murcko_scaffold"])
    else:
        raise ValueError(task)
    if d[key].isna().any() or d[key].duplicated().any():
        raise ValueError(f"{task}: {key} must exist and be unique")
    if d["canonical_smiles"].isna().any():
        raise ValueError(f"{task}: missing canonical SMILES")
    d = d.reset_index(drop=True)
    d[key] = d[key].astype(str)
    return d, key


def assignments(root: Path, task: str, table: pd.DataFrame, key: str,
                mode: str, seed: int) -> np.ndarray:
    if task == "np_classification":
        col = f"{mode}_split_{seed}"
        if col not in table.columns:
            raise KeyError(f"{task}: missing {col}")
        labels = table[col].fillna("").astype(str).str.strip().str.lower()
        # NP-classification scaffold splits are encoded as
        # scaffold_train/scaffold_val/scaffold_test in the task TSV.
        if mode == "scaffold":
            labels = labels.str.replace(r"^scaffold_(train|val|test|validation)$", r"\1", regex=True)
        return labels.to_numpy()
    base = {
        "np_likeness": f"data/splits/np_likeness/np_likeness_{mode}_split_seed{seed}.tsv",
        "pmn": f"data/splits/pmn_secondary_pathway/pmn_secondary_pathway_{mode}_split_seed{seed}.tsv",
        "kegg": f"data/splits/kegg_pathway/kegg_pathway_{mode}_split_seed{seed}.tsv",
    }[task]
    path = root / base
    split = pd.read_csv(path, sep="\t", usecols=[key, "split"])
    if split[key].duplicated().any():
        raise ValueError(f"Duplicate {key} in {path}")
    labels = pd.Series(split["split"].values, index=split[key].astype(str))
    return table[key].map(labels).fillna("").astype(str).str.strip().str.lower().to_numpy()


def source_path(root: Path, task: str) -> tuple[Path | None, Path | None]:
    files = {
        "np_likeness": ("data/features/np_likeness/morgan_r2_2048.npz",
                        "data/features/np_likeness/morgan_r2_2048.metadata.tsv"),
        "np_classification": ("data/features/np_classification/full/morgan_r2_2048.features.npz",
                              "data/features/np_classification/full/morgan_r2_2048.metadata.tsv"),
        "pmn": ("data/features/bao_plant_pathway/morgan_r2_2048.npz", None),
        "kegg": (None, None),
    }
    p, meta = files[task]
    return (root / p if p else None, root / meta if meta else None)


def _npz_matrix(path: Path):
    """Load a sparse or dense .npz, returning (matrix, embedded_ids, description).

    Accepts scipy.save_npz CSR/CSC and numpy.savez arrays (X, features,
    fingerprints, arr_0, etc.). Never silently assume feature row order.
    """
    import scipy.sparse as sp
    try:
        matrix = sp.load_npz(path)
        return matrix.tocsr(), None, "SciPy sparse"
    except (ValueError, KeyError, TypeError, OSError):
        pass

    with np.load(path, allow_pickle=False) as z:
        names = z.files
        id_candidates = ("compound_id", "compound_ids", "np_task_id",
                         "task_compound_id", "internal_compound_id", "ids", "row_ids")
        embedded_ids = None
        for k in id_candidates:
            if k in z:
                embedded_ids = np.asarray(z[k]).astype(str).reshape(-1)
                break
        matrix_keys = ("X", "features", "fingerprints", "fps", "fp", "morgan", "arr_0")
        candidates = []
        for k in names:
            try:
                arr = z[k]
            except ValueError:  # an unrelated object-valued metadata array
                continue
            if arr.ndim == 2 and arr.shape[1] in (NBITS, NBITS // 8):
                candidates.append((k, arr))
        if not candidates:
            raise ValueError(f"{path}: cannot find (N,2048) or (N,256) matrix; NPZ keys={names}")
        candidates.sort(key=lambda ka: (ka[0] not in matrix_keys,
                                        matrix_keys.index(ka[0]) if ka[0] in matrix_keys else 99))
        name, arr = candidates[0]
        return np.array(arr), embedded_ids, f"NumPy array '{name}'"


def _metadata_ids(meta: Path | None, key: str, nrows: int) -> np.ndarray | None:
    if meta is None or not meta.exists():
        return None
    cols = pd.read_csv(meta, sep="\t", nrows=0).columns.tolist()
    for col in (key, "compound_id", "np_task_id", "task_compound_id",
                "internal_compound_id", "id", "row_id"):
        if col in cols:
            ids = pd.read_csv(meta, sep="\t", usecols=[col], dtype=str)[col].to_numpy()
            if len(ids) != nrows:
                raise ValueError(f"{meta}: {len(ids)} IDs but {nrows} feature rows")
            return ids
    print(f"  Metadata has no recognized ID column: {meta.name}; columns={cols}", flush=True)
    return None


def _packed_rows(matrix, row_positions: np.ndarray, chunk: int = 4096):
    """Yield (N,256) packed bytes, RDKit little-bit order, without densifying N x 2048."""
    import scipy.sparse as sp
    for start in range(0, len(row_positions), chunk):
        pos = row_positions[start:start + chunk]
        data = matrix[pos]
        if sp.issparse(data):
            data = data.toarray()
        data = np.asarray(data)
        if data.ndim != 2:
            raise ValueError(f"Unexpected feature matrix shape: {data.shape}")
        if data.shape[1] == NBITS:
            if not np.all((data == 0) | (data == 1)):
                raise ValueError("Morgan r2 features should be binary 0/1, not count features")
            packed = np.packbits(data.astype(np.uint8, copy=False), axis=1, bitorder="little")
        elif data.shape[1] == NBITS // 8 and data.dtype == np.uint8:
            packed = data
        else:
            raise ValueError(f"Expected binary Morgan 2048 features, got {data.shape}, {data.dtype}")
        yield start, packed


def _make_fingerprints_from_smiles(table: pd.DataFrame) -> list:
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NBITS)
    fps = []
    for idx, smi in enumerate(table["canonical_smiles"]):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES at row {idx}: {smi}")
        fps.append(generator.GetFingerprint(mol))
    return fps


def _sample_validation(fps: list, table: pd.DataFrame, task: str):
    """Confirm features are chemically aligned with task, using sampled SMILES."""
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NBITS)
    generator_chiral = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NBITS,
                                                                 includeChirality=True)
    n = len(table)
    indices = np.unique(np.linspace(0, n - 1, num=min(12, n), dtype=np.int64))
    default_matches = 0
    chiral_matches = 0
    for i in indices:
        mol = Chem.MolFromSmiles(table["canonical_smiles"].iat[int(i)])
        if mol is None:
            raise ValueError(f"{task}: invalid SMILES in validation sample at {i}")
        default_matches += int(fps[i] == generator.GetFingerprint(mol))
        chiral_matches += int(fps[i] == generator_chiral.GetFingerprint(mol))
    if default_matches == len(indices):
        print(f"  Chemistry + row-order QC: {default_matches}/{len(indices)} match Morgan r2", flush=True)
    elif chiral_matches == len(indices):
        print(f"  Chemistry + row-order QC: {chiral_matches}/{len(indices)} match Morgan r2 (chiral)", flush=True)
    else:
        raise ValueError(
            f"{task}: sampled Morgan fingerprints do not match SMILES (default "
            f"{default_matches}/{len(indices)}, chiral {chiral_matches}/{len(indices)}). "
            "Check the source feature generation parameters and row mapping; refusing "
            "to report potentially incorrect Tanimoto similarities."
        )


def load_fingerprints(root: Path, task: str, table: pd.DataFrame,
                      key: str) -> list:
    src, meta = source_path(root, task)
    if src is None:
        print(f"  KEGG: no listed precomputed feature file; generating {len(table):,} FPs in memory only", flush=True)
        return _make_fingerprints_from_smiles(table)
    if not src.exists():
        raise FileNotFoundError(f"Original Morgan features not found: {src}")
    print(f"  Reading existing features: {src}", flush=True)
    matrix, embedded_ids, fmt = _npz_matrix(src)
    rows, cols = matrix.shape
    print(f"  {fmt}; matrix={rows:,} x {cols:,}", flush=True)
    if cols not in (NBITS, NBITS // 8):
        raise ValueError(f"Bad Morgan feature dimension: {cols}")
    ids = _metadata_ids(meta, key, rows)
    if ids is not None and embedded_ids is not None and not np.array_equal(ids, embedded_ids):
        raise ValueError("Embedded feature IDs disagree with metadata TSV IDs")
    if ids is None:
        ids = embedded_ids

    expected = table[key].astype(str).to_numpy()
    if ids is None:
        if rows != len(table):
            if task == "pmn":
                print("  PMN feature matrix covers a different compound set; calculating the "
                      "2,431 task fingerprints in RAM (no persistent cache)", flush=True)
                return _make_fingerprints_from_smiles(table)
            raise ValueError(f"{task}: {rows} feature rows vs {len(table)} task rows; no IDs to join")
        print("  No ID vector in feature file: validating original row order against SMILES", flush=True)
        positions = np.arange(rows, dtype=np.int64)
    else:
        if pd.isna(ids).any() or pd.Index(ids).duplicated().any():
            raise ValueError(f"{task}: null/duplicate IDs in feature metadata")
        lookup = pd.Series(np.arange(rows), index=pd.Index(ids.astype(str)))
        mapped = lookup.reindex(expected)
        if mapped.isna().any():
            missing = expected[mapped.isna().to_numpy()][:5].tolist()
            if task == "pmn":
                print(f"  PMN original features do not cover all task rows (e.g. {missing}); "
                      "using in-memory generation for small PMN task", flush=True)
                return _make_fingerprints_from_smiles(table)
            raise ValueError(f"{task}: feature IDs missing task compounds: {missing}")
        positions = mapped.to_numpy(dtype=np.int64)
        print(f"  Matched {len(positions):,} task IDs to feature rows", flush=True)

    fps = [None] * len(table)
    for start, packed in _packed_rows(matrix, positions):
        fps[start:start + len(packed)] = [DataStructs.CreateFromBinaryText(bytes(row))
                                           for row in packed]
        if start and start % 100000 < 4096:
            print(f"  Converted {start:,}/{len(fps):,} feature rows", flush=True)
    del matrix
    _sample_validation(fps, table, task)
    return fps


def _popcount_upper(query_count: int, other_count: np.ndarray) -> np.ndarray:
    out = np.ones_like(other_count, dtype=np.float64)
    denom = np.maximum(query_count, other_count)
    valid = denom > 0
    out[valid] = np.minimum(query_count, other_count[valid]) / denom[valid]
    return out


def _worker_nearest(chunk):
    """Find provably exact best Tanimoto among training FPs for a chunk of queries."""
    global _WORKER_FPS, _WORKER_GROUPS, _WORKER_WEIGHTS, _WORKER_ORDERS
    start, query_indices = chunk
    result_scores = np.empty(len(query_indices), dtype=np.float32)
    result_ids = np.empty(len(query_indices), dtype=np.int64)
    for j, qidx in enumerate(query_indices):
        query = _WORKER_FPS[int(qidx)]
        qc = query.GetNumOnBits()
        if qc not in _WORKER_ORDERS:
            uppers = _popcount_upper(qc, _WORKER_WEIGHTS)
            order = np.argsort(-uppers, kind="stable")
            _WORKER_ORDERS[qc] = (order, uppers)
        order, uppers = _WORKER_ORDERS[qc]
        best = -1.0
        best_idx = -1
        for group_idx in order:
            # T(A,B) <= min(popcount(A),popcount(B)) / max(popcounts).
            # Therefore skipping a group at or below the best score is exact.
            if uppers[group_idx] <= best:
                break
            indices, fps = _WORKER_GROUPS[int(group_idx)]
            values = DataStructs.BulkTanimotoSimilarity(query, fps)
            loc = int(np.argmax(values))
            score = float(values[loc])
            if score > best:
                best = score
                best_idx = int(indices[loc])
            if best >= 1.0:
                break
        result_scores[j] = best
        result_ids[j] = best_idx
    return start, result_scores, result_ids


class ExactCPUFinder:
    """RDKit native bulk similarity, prefiltered by an exact Tanimoto upper bound."""
    def __init__(self, fps: list, workers: int, chunk_size: int, progress: int):
        if os.name != "posix" or "fork" not in mp.get_all_start_methods():
            raise RuntimeError("Parallel CPU implementation needs Linux/fork")
        self.fps = fps
        self.workers = workers
        self.chunk_size = chunk_size
        self.progress = progress

    def closest(self, train_idx: np.ndarray, test_idx: np.ndarray):
        global _WORKER_FPS, _WORKER_GROUPS, _WORKER_WEIGHTS, _WORKER_ORDERS
        if not len(train_idx) or not len(test_idx):
            raise ValueError("Empty train/test partition")
        if np.intersect1d(train_idx, test_idx).size:
            raise ValueError("Train/test intersection is not empty")
        weights = np.fromiter((self.fps[int(i)].GetNumOnBits() for i in train_idx),
                              dtype=np.int32, count=len(train_idx))
        all_counts = np.unique(weights)
        groups = []
        for c in all_counts:
            idx = train_idx[weights == c]
            groups.append((idx, [self.fps[int(i)] for i in idx]))
        _WORKER_FPS = self.fps
        _WORKER_GROUPS = groups
        _WORKER_WEIGHTS = all_counts
        _WORKER_ORDERS = {}
        best = np.empty(len(test_idx), dtype=np.float32)
        closest = np.empty(len(test_idx), dtype=np.int64)
        chunks = ((start, test_idx[start:start + self.chunk_size])
                  for start in range(0, len(test_idx), self.chunk_size))
        start_time = time.monotonic()
        next_log = self.progress
        completed = 0
        if self.workers == 1:
            iterator = map(_worker_nearest, chunks)
            for start, scores, ids in iterator:
                stop = start + len(ids)
                best[start:stop], closest[start:stop] = scores, ids
                completed += len(ids)
                if completed >= next_log or completed == len(test_idx):
                    print(f"    {completed:,}/{len(test_idx):,} queries "
                          f"({(time.monotonic()-start_time)/60:.1f} min)", flush=True)
                    next_log = completed + self.progress
        else:
            with mp.get_context("fork").Pool(processes=self.workers) as pool:
                for start, scores, ids in pool.imap(_worker_nearest, chunks, chunksize=1):
                    stop = start + len(ids)
                    best[start:stop], closest[start:stop] = scores, ids
                    completed += len(ids)
                    if completed >= next_log or completed == len(test_idx):
                        print(f"    {completed:,}/{len(test_idx):,} queries "
                              f"({(time.monotonic()-start_time)/60:.1f} min)", flush=True)
                        next_log = completed + self.progress
        _WORKER_GROUPS = None
        _WORKER_FPS = None
        _WORKER_WEIGHTS = None
        _WORKER_ORDERS = None
        return best, closest


def result_for(engine: ExactCPUFinder | None, table: pd.DataFrame, key: str,
               train: np.ndarray, test: np.ndarray, task: str, mode: str,
               seed: int, reference: str, output: Path, force: bool):
    stem = f"{task}_{mode}_seed{seed}_{reference}"
    file = output / "per_compound" / f"{stem}.tsv.gz"
    file.parent.mkdir(parents=True, exist_ok=True)
    if file.exists() and not force:
        print(f"  Reusing prior result: {file.name}", flush=True)
        df = pd.read_csv(file, sep="\t")
        if len(df) != len(test) or set(df["test_id"].astype(str)) != set(table[key].iloc[test]):
            raise ValueError(f"{file}: existing test IDs do not match current split; rerun with --force")
    else:
        if engine is None:
            raise RuntimeError(f"No feature engine for missing result: {file}")
        print(f"  {stem}: {len(train):,} reference vs {len(test):,} test", flush=True)
        sim, nn_idx = engine.closest(train, test)
        scaffold = table["murcko_scaffold"].fillna("").astype(str).to_numpy()
        train_scaffolds = set(s for s in scaffold[train] if s)
        df = pd.DataFrame({
            "task": task, "split_mode": mode, "seed": seed, "reference": reference,
            "test_id": table[key].iloc[test].to_numpy(),
            "nearest_train_id": table[key].iloc[nn_idx].to_numpy(),
            "max_tanimoto": sim,
            "test_scaffold": scaffold[test],
            "nearest_train_scaffold": scaffold[nn_idx],
            "shared_murcko_scaffold": [bool(s) and s in train_scaffolds for s in scaffold[test]],
        })
        # Atomic output protects against incomplete files if interrupted.
        tmp = file.with_name(file.name + ".partial")
        df.to_csv(tmp, sep="\t", index=False, compression="gzip")
        tmp.replace(file)
    values = df["max_tanimoto"].to_numpy(dtype=float)
    return dict(task=task, split_mode=mode, seed=seed, reference=reference,
                n_train=len(train), n_test=len(test), mean=float(values.mean()),
                median=float(np.median(values)), p25=float(np.quantile(values, .25)),
                p75=float(np.quantile(values, .75)),
                pct_ge_050=float(100 * np.mean(values >= .5)),
                pct_ge_070=float(100 * np.mean(values >= .7)),
                pct_ge_085=float(100 * np.mean(values >= .85)),
                pct_exact_fp_match=float(100 * np.mean(values >= 1 - 1e-7)),
                pct_shared_murcko_scaffold=float(100 * df["shared_murcko_scaffold"].astype(bool).mean()))


def summarize_and_plot(output: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = pd.read_csv(output / "summary_by_seed.tsv", sep="\t")
    cols = ["mean", "median", "p25", "p75", "pct_ge_050", "pct_ge_070",
            "pct_ge_085", "pct_exact_fp_match", "pct_shared_murcko_scaffold"]
    agg = d.groupby(["task", "split_mode", "reference"], as_index=False)[cols].agg(["mean", "std"])
    agg.columns = ["_".join(filter(None, col)) if isinstance(col, tuple) else col for col in agg.columns]
    agg.to_csv(output / "summary_across_seeds.tsv", sep="\t", index=False)
    fig, axs = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    names = {"np_likeness": "NP-likeness", "np_classification": "NP classification",
             "pmn": "PMN: Dataset B external", "kegg": "KEGG pathway"}
    bins = np.linspace(0, 1, 31)
    for ax, task in zip(axs.flat, TASKS):
        subset = d[d.task.eq(task)]
        for mode, label in (("random", "Random"), ("scaffold", "Scaffold")):
            subset2 = subset[(subset.split_mode == mode) & (subset.reference == "train")]
            hist = np.zeros(len(bins)-1, dtype=float)
            for _, r in subset2.iterrows():
                file = output / "per_compound" / f"{task}_{mode}_seed{int(r.seed)}_train.tsv.gz"
                vals = pd.read_csv(file, sep="\t", usecols=["max_tanimoto"])["max_tanimoto"].to_numpy()
                hist += np.histogram(vals, bins=bins)[0]
            if hist.sum():
                ax.stairs(hist / hist.sum(), bins, label=label, linewidth=1.8)
        if task == "pmn":
            p = output / "per_compound/pmn_external_seed0_all_A.tsv.gz"
            if p.exists():
                vals = pd.read_csv(p, sep="\t", usecols=["max_tanimoto"])["max_tanimoto"].to_numpy()
                hist = np.histogram(vals, bins=bins)[0]
                ax.stairs(hist / hist.sum(), bins, label="Dataset B vs all A", linestyle="--")
        ax.set(title=names[task], ylabel="Fraction of test compounds", xlim=(0, 1))
        if ax.lines or ax.patches or ax.containers:
            ax.legend(fontsize=8)
    for ax in axs[1]:
        ax.set_xlabel("Maximum Morgan r2 Tanimoto similarity to reference")
    fig.suptitle("Chemical similarity between evaluation and reference compounds\n"
                 "(pooled across split seeds)")
    fig.tight_layout()
    fig.savefig(output / "test_train_similarity_distributions.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("results/e2_similarity"))
    parser.add_argument("--tasks", nargs="+", choices=TASKS+("all",), default=["all"])
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=[2026, 2027, 2028, 2029, 2030])
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--chunk-size", type=int, default=32,
                        help="Number of test compounds per multiprocessing job")
    parser.add_argument("--progress", type=int, default=2000)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--check-features", action="store_true",
                        help="Load and validate original Morgan features without calculating similarities")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--device", choices=["cpu"], default="cpu", help="CPU only (compatibility flag)")
    args = parser.parse_args()
    if args.workers < 1 or args.chunk_size < 1 or args.progress < 1:
        parser.error("workers, chunk-size and progress must all be positive")
    root = args.root.resolve()
    output = args.output if args.output.is_absolute() else root / args.output
    output.mkdir(parents=True, exist_ok=True)
    tasks = TASKS if "all" in args.tasks else tuple(dict.fromkeys(args.tasks))
    print(f"CPU-only E2; tasks: {', '.join(tasks)}; workers: {args.workers}", flush=True)
    if args.summarize_only:
        summarize_and_plot(output)
        return

    summary_path = output / "summary_by_seed.tsv"
    previous = (pd.read_csv(summary_path, sep="\t").to_dict("records")
                if summary_path.exists() else [])
    new_rows = []
    for task in tasks:
        print(f"\n=== {task} ===", flush=True)
        table, key = task_table(root, task)
        print(f"  {len(table):,} compounds; id={key}", flush=True)
        work = []
        for mode in ("random", "scaffold"):
            for seed in args.seeds:
                labels = assignments(root, task, table, key, mode, seed)
                train = np.flatnonzero(labels == "train")
                if task == "pmn":
                    a = table[key].str.startswith("BAO_A_").to_numpy()
                    b = table[key].str.startswith("BAO_B_").to_numpy()
                    train = np.flatnonzero((labels == "train") & a)
                    test = np.flatnonzero(b)
                else:
                    test = np.flatnonzero(labels == "test")
                if not len(train) or not len(test):
                    raise ValueError(f"{task}/{mode}/{seed} has empty train/test")
                work.append((train, test, mode, seed, "train"))
        if task == "pmn":
            a = np.flatnonzero(table[key].str.startswith("BAO_A_").to_numpy())
            b = np.flatnonzero(table[key].str.startswith("BAO_B_").to_numpy())
            if not len(a) or not len(b):
                raise ValueError("PMN task IDs do not identify A and B")
            work.append((a, b, "external", 0, "all_A"))

        needed = [w for w in work if args.force or not
                  (output / "per_compound" / f"{task}_{w[2]}_seed{w[3]}_{w[4]}.tsv.gz").exists()]
        if args.check_features or needed:
            fps = load_fingerprints(root, task, table, key)
            engine = ExactCPUFinder(fps, args.workers, args.chunk_size, args.progress)
        else:
            fps, engine = None, None
            print("  All requested per-compound results exist; no fingerprint loading", flush=True)
        if args.check_features:
            print("  Feature validation passed", flush=True)
            del engine, fps
            continue
        for train, test, mode, seed, reference in work:
            new_rows.append(result_for(engine, table, key, train, test, task, mode,
                                       seed, reference, output, args.force))
        del engine, fps
        combined = pd.DataFrame(previous + new_rows).drop_duplicates(
            subset=["task", "split_mode", "seed", "reference"], keep="last")
        combined.to_csv(summary_path, sep="\t", index=False)
    if args.check_features:
        print("\nOriginal features verified; no fingerprint cache written.", flush=True)
        return
    available = set(pd.read_csv(summary_path, sep="\t")["task"])
    print(f"\nUpdated {summary_path}", flush=True)
    if set(TASKS).issubset(available):
        summarize_and_plot(output)
        print(f"Created {output / 'summary_across_seeds.tsv'}", flush=True)
        print(f"Created {output / 'test_train_similarity_distributions.png'}", flush=True)
    else:
        print("Run other tasks to generate the combined summary and figure.", flush=True)


if __name__ == "__main__":
    main()
