#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
  python mrmr_cicids2018.py --data-dir "D:\\CIC2018" --output mrmr_2018 ^
      --n-jobs 8
"""
import argparse
import json
import re
import time
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore", category=RuntimeWarning)

SEED = 0 
DEFAULT_CHUNK_SIZE = 250_000
MI_NEIGHBORS = 3
MAX_NAN_SHARE = 0.50

DISCRETE_FEATURES = {
    "protocol",
    "fin flag count", "syn flag count", "rst flag count",
    "psh flag count", "ack flag count", "urg flag count",
    "cwr flag count", "ece flag count",          # 2018 spelling: CWR
    "fwd psh flags", "fwd urg flags", "bwd psh flags", "bwd urg flags",
    "fwd rst flags", "bwd rst flags",
    "icmp code", "icmp type",
}

DROP_COLUMNS = {
    "id", "flow id", "flow_id", "flowid",
    "src ip", "src_ip", "source ip", "source_ip",
    "dst ip", "dst_ip", "destination ip", "destination_ip", "destination port",
    "dst port", "dst_port", "destination_port",
    "src port", "src_port", "source port", "source_port",
    "timestamp", "flow start", "flow start time",
    "label", "label_original", "label original",
    "label_corrected", "label corrected",
    "binary_label", "binary label", "attempted category",
    "similarhttp", "index", "unnamed: 0",
}


def norm_name(value):
    value = str(value).replace("\ufeff", "").strip()
    value = re.sub(r"\s+", " ", value)
    return value.lower()


def find_column(columns, wanted):
    wanted = norm_name(wanted)
    for col in columns:
        if norm_name(col) == wanted:
            return col
    return None


def read_header(path):
    return list(pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns)


def get_label_column(columns):
    label = find_column(columns, "Label")
    if label is not None:
        return label
    original = find_column(columns, "Label_Original")
    if original is not None:
        print("WARNING: Label column not found; falling back to Label_Original.")
        return original
    raise ValueError("CSV has neither Label nor Label_Original column.")


def get_feature_columns(columns):
    features = []
    for col in columns:
        normalized = norm_name(col)
        if normalized in DROP_COLUMNS or normalized.startswith("unnamed:"):
            continue
        features.append(col)
    return features


def prepare_labels(frame, label_column, correct_attempted=False):
    labels = frame[label_column].astype("string").str.strip()
    labels = labels.replace({"": pd.NA, "nan": pd.NA, "NaN": pd.NA, "None": pd.NA})
    if correct_attempted:
        attempted_col = find_column(frame.columns, "Attempted Category")
        if attempted_col is not None:
            attempted = pd.to_numeric(frame[attempted_col], errors="coerce")
            labels.loc[attempted.isin([0, 2])] = "BENIGN"
    return labels


def discover_csv_files(data_dir):
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Data directory does not exist: {root}")
    files = sorted(p for p in root.rglob("*.csv") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No CSV files found under: {root}")
    return files


def validate_label_columns(csv_files):
    selected_type = None
    for path in csv_files:
        this_type = norm_name(get_label_column(read_header(path)))
        if selected_type is None:
            selected_type = this_type
        elif this_type != selected_type:
            raise ValueError(
                "Inconsistent label columns across CSV files: found both "
                f"'{selected_type}' and '{this_type}'. Use consistently prepared files."
            )
    return selected_type


def pass1_count_labels(csv_files, label_type, correct_attempted=False,
                       chunk_size=DEFAULT_CHUNK_SIZE):
    print("\n" + "=" * 68 + "\nPASS 1: COUNT LABELS\n" + "=" * 68)
    counts = {}
    for i, path in enumerate(csv_files, 1):
        print(f"[{i}/{len(csv_files)}] Counting {path.name}")
        columns = read_header(path)
        label_col = get_label_column(columns)
        if norm_name(label_col) != label_type:
            raise ValueError(f"Unexpected label column in {path}")
        attempted_col = find_column(columns, "Attempted Category")
        usecols = [label_col]
        if correct_attempted and attempted_col is not None:
            usecols.append(attempted_col)

        for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunk_size,
                                 low_memory=False, encoding="utf-8-sig"):
            labels = prepare_labels(chunk, label_col, correct_attempted).dropna()
            for label, count in labels.value_counts().items():
                counts[str(label)] = counts.get(str(label), 0) + int(count)

    result = pd.Series(counts, dtype="int64").sort_values(ascending=False)
    print("\nLabel distribution:\n", result.to_string())
    print(f"\nTotal labeled rows: {int(result.sum()):,}")
    return result


# ----------------------------- preprocessing -----------------------------
def prepare_training_data(X_train, X_test, discrete_names,
                          max_nan_share=MAX_NAN_SHARE):
    """Clean/impute/scale using X_train statistics; apply same transforms to X_test."""
    X_train = X_train.copy()
    X_test = X_test.copy()

    keep, seen = [], set()
    for col in X_train.columns:
        key = norm_name(re.sub(r"\.\d+$", "", str(col)))
        if key not in seen:
            seen.add(key)
            keep.append(col)
    X_train = X_train.loc[:, keep]
    X_test = X_test.loc[:, keep]

    discrete_set = {norm_name(x) for x in discrete_names}
    X_train = X_train.apply(pd.to_numeric, errors="coerce").astype(np.float64)
    X_test = X_test.apply(pd.to_numeric, errors="coerce").astype(np.float64)

    limit = np.finfo(np.float32).max
    for col in X_train.columns:
        a = X_train[col].to_numpy(dtype=np.float64, copy=True)
        b = X_test[col].to_numpy(dtype=np.float64, copy=True)
        bad_a = (~np.isfinite(a)) | (np.abs(a) > limit)
        bad_b = (~np.isfinite(b)) | (np.abs(b) > limit)
        if bad_a.any():
            print(f"  {col}: {int(bad_a.sum()):,} invalid train values -> missing")
            a[bad_a] = np.nan
        if bad_b.any():
            print(f"  {col}: {int(bad_b.sum()):,} invalid test values -> missing")
            b[bad_b] = np.nan
        X_train[col] = a
        X_test[col] = b

    # Drop features with > 50% missing.
    missing_share = X_train.isna().mean()
    keep = missing_share[missing_share <= max_nan_share].index.tolist()
    dropped = [c for c in X_train.columns if c not in keep]
    if dropped:
        print("Dropped features with excessive missingness:", ", ".join(map(str, dropped)))
    X_train = X_train[keep]
    X_test = X_test[keep]
    if X_train.shape[1] == 0:
        raise ValueError("No features remain after missing-value filtering.")

    for col in X_train.columns:
        if norm_name(col) in discrete_set:
            modes = X_train[col].mode(dropna=True)
            fill = modes.iloc[0] if len(modes) else 0.0
        else:
            fill = X_train[col].median()
            if pd.isna(fill):
                fill = 0.0
        X_train[col] = X_train[col].fillna(fill)
        X_test[col] = X_test[col].fillna(fill)

    for col in X_train.columns:
        if norm_name(col) in discrete_set:
            continue
        lo = float(X_train[col].min())
        hi = float(X_train[col].max())
        span = hi - lo
        if not np.isfinite(span) or span == 0.0:
            X_train[col] = 0.0
            X_test[col] = 0.0
        else:
            X_train[col] = (X_train[col] - lo) / span
            X_test[col] = ((X_test[col] - lo) / span).clip(0.0, 1.0)

    X_train = X_train.astype(np.float32)
    X_test = X_test.astype(np.float32)

    nunique = X_train.nunique(dropna=False)
    keep = nunique[nunique > 1].index.tolist()
    removed = [c for c in X_train.columns if c not in keep]
    if removed:
        print("Removed constant features:", ", ".join(map(str, removed)))
    X_train = X_train[keep]
    X_test = X_test[keep]

    if X_train.shape[1] == 0:
        raise ValueError("All candidate features are constant or invalid.")
    if not np.isfinite(X_train.to_numpy()).all():
        raise ValueError("Non-finite values remain in training data after preprocessing.")
    if not np.isfinite(X_test.to_numpy()).all():
        raise ValueError("Non-finite values remain in test data after preprocessing.")

    discrete_mask = np.array([norm_name(c) in discrete_set for c in X_train.columns], dtype=bool)
    print(f"Preprocessed features: {X_train.shape[1]} "
          f"({int(discrete_mask.sum())} discrete, {int((~discrete_mask).sum())} continuous)")
    return X_train, X_test, discrete_mask, list(X_train.columns)


def sanitize_mi_matrix(X, discrete_mask, label="MI matrix"):
    """Last defensive check immediately before passing data to sklearn."""
    arr = np.asarray(X, dtype=np.float64).copy()
    limit = np.finfo(np.float32).max
    bad = (~np.isfinite(arr)) | (np.abs(arr) > limit)
    bad_count = int(bad.sum())
    if bad_count:
        print(f"[SANITIZER] {label}: replacing {bad_count:,} invalid values")
        for j in range(arr.shape[1]):
            col_bad = bad[:, j]
            if col_bad.any():
                valid = arr[~col_bad, j]
                fill = float(np.median(valid)) if len(valid) else 0.0
                arr[col_bad, j] = fill

    for j in range(arr.shape[1]):
        if discrete_mask[j]:
            continue
        lo = float(np.min(arr[:, j]))
        hi = float(np.max(arr[:, j]))
        span = hi - lo
        if not np.isfinite(span) or span == 0.0:
            arr[:, j] = 0.0
        else:
            arr[:, j] = (arr[:, j] - lo) / span

    arr = arr.astype(np.float32)
    if not np.isfinite(arr).all():
        raise ValueError(f"{label} still contains NaN or infinity after sanitization")
    return arr


# ----------------------------- mutual information -----------------------------
def calculate_relevance(X_rel, y_rel, discrete_mask, seed, n_jobs=-1):
    print("\nCalculating relevance MI...")
    X_array = sanitize_mi_matrix(X_rel, discrete_mask, "relevance input")
    y_array = np.asarray(y_rel)
    if len(X_array) != len(y_array):
        raise ValueError("Relevance X and y have different row counts")
    if not np.isfinite(y_array).all():
        raise ValueError("Target labels contain invalid values")
    print(f"MI input verified: {len(X_array):,} rows x {X_array.shape[1]} features; all finite")
    values = mutual_info_classif(
        X_array, y_array, discrete_features=discrete_mask,
        n_neighbors=MI_NEIGHBORS, random_state=seed, n_jobs=n_jobs,
    )
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


def pairwise_mi(x, x_is_discrete, y, y_is_discrete, seed):
    """MI between one candidate feature x and a selected feature y.

    Fields with >50 distinct values (or >10% unique ratio) are treated as
    continuous here, since thousands of classes would create singleton
    classes and make sklearn fail.
    """
    x = np.asarray(x, dtype=np.float32).reshape(-1, 1)
    y = np.asarray(y)
    if not np.isfinite(x).all() or not np.isfinite(y.astype(np.float64)).all():
        raise ValueError("Non-finite value reached pairwise MI")

    x_unique = np.unique(x).size
    y_unique = np.unique(y).size
    x_ratio = x_unique / max(1, len(x))
    y_ratio = y_unique / max(1, len(y))
    x_discrete_effective = bool(x_is_discrete and x_unique <= 50 and x_ratio <= 0.10)
    y_discrete_effective = bool(y_is_discrete and y_unique <= 50 and y_ratio <= 0.10)

    if y_discrete_effective:
        value = mutual_info_classif(
            x, y, discrete_features=np.array([x_discrete_effective]),
            n_neighbors=MI_NEIGHBORS, random_state=seed,
        )[0]
    else:
        value = mutual_info_regression(
            x, y.astype(np.float32), discrete_features=np.array([x_discrete_effective]),
            n_neighbors=MI_NEIGHBORS, random_state=seed,
        )[0]
    return float(value) if np.isfinite(value) else 0.0


# ----------------------------- sampling -----------------------------
def sample_fraction(n, cap):
    """Share of a group's rows to keep so that about `cap` rows remain."""
    return 1.0 if n <= cap else (cap + 0.5) / n


def keep_systematic(keys, frac, seen):
    """Deterministic thinning per group: keeps floor(n * frac) rows, evenly
    spaced over the whole stream. `seen` carries counts across chunks."""
    keep = np.zeros(len(keys), dtype=bool)
    for k in np.unique(keys):
        where = np.flatnonzero(keys == k)
        pos = seen[k] + np.arange(len(where), dtype=np.float64)
        p = frac.get(k, 0.0)
        keep[where] = np.floor((pos + 1.0) * p) > np.floor(pos * p)
        seen[k] += len(where)
    return keep


def load_sampled(files, label_type, correct_attempted, frac_mc, chunk_size):
    print("\n" + "=" * 68 + "\nPASS 2: STREAM AND SAMPLE\n" + "=" * 68)
    seen_mc = defaultdict(int)
    parts, total = [], 0
    for i, path in enumerate(files, 1):
        print(f"[{i}/{len(files)}] Loading {path.name}")
        columns = read_header(path)
        label_col = get_label_column(columns)
        if norm_name(label_col) != label_type:
            raise ValueError(f"Unexpected label column in {path}")
        feature_cols = get_feature_columns(columns)
        attempted_col = find_column(columns, "Attempted Category")
        usecols = list(feature_cols) + [label_col]
        if correct_attempted and attempted_col is not None:
            usecols.append(attempted_col)
        usecols = list(dict.fromkeys(usecols))

        for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunk_size,
                                 low_memory=False, encoding="utf-8-sig"):
            lab = prepare_labels(chunk, label_col, correct_attempted)
            lab = lab.fillna("").astype(str).str.strip()
            valid = ((lab != "") & (lab.str.lower() != "label")).to_numpy()
            idx = np.flatnonzero(valid)
            if len(idx) == 0:
                continue
            mc = lab.to_numpy()[idx]

            keep = keep_systematic(mc, frac_mc, seen_mc)
            if not keep.any():
                continue

            rows = idx[keep]
            feats = chunk[feature_cols].iloc[rows].apply(
                pd.to_numeric, errors="coerce").astype(np.float64)
            feats["__TARGET__"] = mc[keep]
            parts.append(feats)
            total += len(feats)
        print(f"  sampled rows so far: {total:,}")

    if not parts:
        raise ValueError("No labeled records were loaded.")
    print("Combining chunks...")
    data = pd.concat(parts, ignore_index=True, sort=False)
    del parts
    return data


# ----------------------------- mRMR run -----------------------------
def run_mrmr(X, y_text, out, args, t0):
    out.mkdir(parents=True, exist_ok=True)
    dist = y_text.value_counts()
    dist.index.name = "Class"
    dist.to_csv(out / "sampled_class_distribution.csv", header=["Count"])
    y = LabelEncoder().fit_transform(y_text.astype(str))
    n_rows, n_candidates = X.shape
    print(f"\n{n_rows:,} rows x {n_candidates} candidate features")
    print(dist.to_string())

    X_all, _, discrete_mask, names = prepare_training_data(
        X, X.iloc[:0], DISCRETE_FEATURES)
    removed = [c for c in X.columns if c not in names]
    n = len(names)

    # ---------------- relevance ----------------
    print(f"\nRelevance MI on {n_rows:,} rows, {n} features...")
    rel = calculate_relevance(X_all, y, discrete_mask, SEED, n_jobs=args.n_jobs)
    pd.DataFrame({
        "Feature": names,
        "Feature_Type": np.where(discrete_mask, "discrete", "continuous"),
        "Relevance_MI": rel,
    }).sort_values("Relevance_MI", ascending=False).to_csv(
        out / "relevance_only.csv", index=False)

    # ---------------- redundancy matrix ----------------
    if args.redundancy_sample > 0 and n_rows > args.redundancy_sample:
        step = int(np.ceil(n_rows / args.redundancy_sample))
        X_red_df = X_all.iloc[::step]
    else:
        X_red_df = X_all
    X_red = np.asfortranarray(sanitize_mi_matrix(X_red_df, discrete_mask,
                                                 "redundancy input"))
    del X_all, X_red_df
    print(f"Redundancy MI rows: {len(X_red):,}")

    # ---------------- greedy mRMR over ALL features ----------------
    remaining = set(range(n))
    red_sum = np.zeros(n, dtype=np.float64)
    first = int(np.argmax(rel))
    selected = [first]
    remaining.remove(first)
    rows = [{"Rank": 1, "Feature": names[first],
             "Feature_Type": "discrete" if discrete_mask[first] else "continuous",
             "Relevance_MI": float(rel[first]), "Mean_Redundancy": 0.0,
             "mRMR_Score": float(rel[first])}]
    print(f"Rank 1/{n}: {names[first]}")

    while remaining:
        latest = selected[-1]
        cand = sorted(remaining)
        vals = Parallel(n_jobs=args.n_jobs)(
            delayed(pairwise_mi)(
                X_red[:, c], bool(discrete_mask[c]),
                X_red[:, latest], bool(discrete_mask[latest]), SEED)
            for c in cand
        )
        for c, v in zip(cand, vals):
            red_sum[c] += v

        best, best_score, best_red = None, -np.inf, 0.0
        for c in cand:  
            mean_red = red_sum[c] / len(selected)
            score = rel[c] - mean_red
            if score > best_score:
                best, best_score, best_red = c, score, mean_red

        selected.append(best)
        remaining.remove(best)
        rows.append({"Rank": len(selected), "Feature": names[best],
                     "Feature_Type": "discrete" if discrete_mask[best] else "continuous",
                     "Relevance_MI": float(rel[best]),
                     "Mean_Redundancy": float(best_red),
                     "mRMR_Score": float(best_score)})
        print(f"Rank {len(selected)}/{n}: {names[best]} "
              f"(score={best_score:.6f}) [{(time.time() - t0) / 60:.1f} min]")
        pd.DataFrame(rows).to_csv(out / "mrmr_full_ranking.csv", index=False)

    ranking = pd.DataFrame(rows)
    ranking.to_csv(out / "mrmr_full_ranking.csv", index=False)

    with open(out / "preprocessing_report.txt", "w", encoding="utf-8") as f:
        f.write(f"CSE-CIC-IDS2018 mRMR report (multiclass)\n{'=' * 40}\n\n")
        f.write(f"Rows used (sample): {n_rows:,}\n")
        f.write(f"Candidate features loaded: {n_candidates}\n")
        f.write(f"Features ranked: {n}\n")
        f.write(f"Removed by preprocessing (missing/duplicate/constant): "
                f"{', '.join(map(str, removed)) or 'none'}\n")
        f.write(f"Correct attempted: {args.correct_attempted}\n")
        f.write(f"Redundancy rows: {len(X_red):,}\n\nClasses in sample:\n")
        f.write(dist.to_string() + "\n\nFeature types:\n")
        for nm, d in zip(names, discrete_mask):
            f.write(f"{nm}: {'discrete' if d else 'continuous'}\n")
    return ranking

def main():
    ap = argparse.ArgumentParser(description="CSE-CIC-IDS2018 full-ranking mRMR (multiclass)")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", default="mrmr_2018")
    ap.add_argument("--max-per-class", type=int, default=200_000,
                    help="rows kept per class (all rows if fewer); 0 = no cap")
    ap.add_argument("--redundancy-sample", type=int, default=200_000,
                    help="0 = all sampled rows. N>0 = every n-th row (deterministic), about N rows.")
    ap.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--correct-attempted", action="store_true",
                    help="relabel Attempted Category 0 or 2 as BENIGN (separate experiment)")
    args = ap.parse_args()

    if args.chunk_size <= 0:
        ap.error("--chunk-size must be greater than zero")
    if args.max_per_class < 0 or args.redundancy_sample < 0:
        ap.error("Sample sizes must be 0 or greater")

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("=" * 68)
    print("CSE-CIC-IDS2018 mRMR FEATURE RANKING (MULTICLASS)")
    print("=" * 68)
    print(f"Correct attempted: {args.correct_attempted}")
    print("Target: normalized Label (Label_Original is excluded from features)")
    print("Dst Port and Protocol are retained; Protocol is discrete, Dst Port is numeric")

    files = discover_csv_files(args.data_dir)
    print(f"CSV files found: {len(files)}")
    label_type = validate_label_columns(files)
    print(f"Selected label column: {label_type}")

    counts = pass1_count_labels(files, label_type, args.correct_attempted,
                                args.chunk_size)
    counts = counts[counts.index.str.lower() != "label"]  # stray header lines
    counts.to_csv(out / "class_distribution.csv", header=["Count"])

    cap_mc = args.max_per_class if args.max_per_class > 0 else np.inf
    frac_mc = {c: sample_fraction(int(n), cap_mc) for c, n in counts.items()}

    data = load_sampled(files, label_type, args.correct_attempted,
                        frac_mc, args.chunk_size)
    print(f"Sampled {len(data):,} rows in {(time.time() - t0) / 60:.1f} min")

    y_text = data["__TARGET__"].reset_index(drop=True)
    X = data.drop(columns=["__TARGET__"]).reset_index(drop=True)
    del data
    run_mrmr(X, y_text, out, args, t0)

    with open(out / "run_config.json", "w", encoding="utf-8") as f:
        json.dump({"mode": "multiclass", "random_state": SEED, "split": "none",
                   "sampling": "systematic per class, single pass",
                   "max_per_class": args.max_per_class,
                   "redundancy_sample": args.redundancy_sample,
                   "correct_attempted": args.correct_attempted,
                   "label_counts": {k: int(v) for k, v in counts.items()},
                   "discrete_features": sorted(DISCRETE_FEATURES),
                   "dropped_columns": sorted(DROP_COLUMNS),
                   "relevance_floor": None, "early_stop": False,
                   "runtime_minutes": round((time.time() - t0) / 60, 1)},
                  f, indent=2)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Saved to {out.resolve()}")


if __name__ == "__main__":
    main()