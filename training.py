from __future__ import annotations

import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore", message=".*Falling back to prediction.*")
warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)


DATA_DIR = Path(r"CICIDS2018_improved_fixed_1111")                 
OUTPUT_DIR = Path(r"CICIDS2018_XGBOOST_MULTICLASS_V3_RESULTS")

LABEL_COL = "Label"
TIME_COL = "Timestamp"

# 25 multiclass-mRMR features.
MULTICLASS_FEATURES = [
    "Packet Length Std", "SYN Flag Count", "ECE Flag Count",
    "Fwd Header Length", "FIN Flag Count", "FWD Init Win Bytes",
    "Bwd Packet Length Max", "CWR Flag Count", "Flow IAT Mean",
    "Fwd Seg Size Min", "Bwd Packet Length Std", "Bwd RST Flags",
    "Packet Length Max", "Bwd Header Length", "RST Flag Count",
    "Bwd PSH Flags", "Bwd IAT Min", "Subflow Bwd Bytes",
    "Fwd Packet Length Max", "Fwd IAT Min", "PSH Flag Count",
    "Total Length of Bwd Packet", "Flow IAT Max", "Bwd Init Win Bytes",
    "Bwd Segment Size Avg",
]
SELECTED_FEATURES = MULTICLASS_FEATURES

ID_COLUMN_CANDIDATES = [
    "Flow ID", "Src IP", "Source IP", "Src Port", "Source Port",
    "Dst IP", "Destination IP", "Dst Port", "Destination Port", "Protocol",
]

LABEL_MAP = {
    "BENIGN": "BENIGN", "Benign": "BENIGN",
    "Botnet": "Botnet", "Bot": "Botnet",
    "FTP-Patator": "Brute Force", "SSH-Patator": "Brute Force",
    "FTP-BruteForce": "Brute Force", "SSH-Bruteforce": "Brute Force",
    "Brute Force": "Brute Force",
    "DDoS": "Dos/Ddos", "DoS Hulk": "Dos/Ddos", "DoS GoldenEye": "Dos/Ddos",
    "DoS Slowloris": "Dos/Ddos", "DoS Slowhttptest": "Dos/Ddos",
    "DoS": "Dos/Ddos", "Dos/Ddos": "Dos/Ddos", "Heartbleed": "Dos/Ddos",
    "DDOS attack-HOIC": "Dos/Ddos", "DDOS attack-LOIC-UDP": "Dos/Ddos",
    "DoS attacks-Hulk": "Dos/Ddos", "DoS attacks-GoldenEye": "Dos/Ddos",
    "DoS attacks-Slowloris": "Dos/Ddos", "DoS attacks-SlowHTTPTest": "Dos/Ddos",
    "Infiltration": "Infiltration", "Infilteration": "Infiltration",
    "Portscan": "Portscan", "Port Scan": "Portscan",
    "Web Attack - Brute Force": "Web Attack", "Web Attack - XSS": "Web Attack",
    "Web Attack - SQL": "Web Attack", "Web Attack - SQL Injection": "Web Attack",
    "Web Attack": "Web Attack",
    "Brute Force -Web": "Web Attack", "Brute Force -XSS": "Web Attack",
    "SQL Injection": "Web Attack",
}

MAX_ROWS_PER_CLASS = 3_000_000
CHUNK_ROWS = 2_000_000

TEST_FRAC = 0.20
GAP_MINUTES = 0.0

# Stage A: 
N_TRIALS_A = 300
A_FOLDS = 3
A_CAP_PER_CLASS = 150_000        

# Stage B: 
STAGE_B_TOP_K = 10
B_FOLDS = 4
B_CAP_PER_CLASS = 600_000        
B_SEEDS = [42, 43, 44]
STABILITY_PENALTY = 0.5
REUSE_STAGE_B = True            

# XGBoost
MAX_BOOST_ROUNDS = 3000
EARLY_STOPPING_ROUNDS = 50
DEVICE = "cuda"
SEED = 42
FINAL_ROUNDS_MULTIPLIER = 1.10   

STUDY_DB = "sqlite:///optuna_2018_multiclass_v3.db"
STUDY_NAME = "xgb_2018_multiclass_mrmr25_v3"


# 2. LOADING (chunk)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if int(xgb.__version__.split(".")[0]) < 2:
    raise RuntimeError("XGBoost >= 2.0 is required (device='cuda').")
if len(SELECTED_FEATURES) != len(set(SELECTED_FEATURES)):
    raise ValueError("SELECTED_FEATURES contains duplicates.")

files = sorted(p for p in DATA_DIR.rglob("*.csv") if OUTPUT_DIR not in p.parents)
if not files:
    raise FileNotFoundError(f"No CSV files under {DATA_DIR}")

for f in files:
    cols = pd.read_csv(f, nrows=0).columns.tolist()
    miss = sorted(set(SELECTED_FEATURES + [LABEL_COL, TIME_COL]) - set(cols))
    if miss:
        raise ValueError(f"{f.name}: missing columns {miss}")


_common = None
for f in files:
    _c = set(pd.read_csv(f, nrows=0).columns)
    _common = _c if _common is None else (_common & _c)
id_cols = [c for c in ID_COLUMN_CANDIDATES if c in _common]
print("Identification columns found for the manifest:", id_cols)
if not any(c in id_cols for c in ["Src IP", "Source IP"]):
    print("WARNING: no source/destination IP columns in the CSV files. The "
          "manifest will still list file + row number + timestamp, but "
          "matching captured flows by 5-tuple will not be possible.")


def parse_timestamps(series: pd.Series) -> pd.Series:
    out = pd.to_datetime(series, format="%Y-%m-%d %H:%M:%S.%f", errors="coerce")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%d/%m/%Y %I:%M:%S %p",
                "%d/%m/%Y %H:%M:%S"):
        if not out.isna().any():
            break
        out = out.fillna(pd.to_datetime(series, format=fmt, errors="coerce"))
    if out.isna().any():                       # last resort
        try:
            alt = pd.to_datetime(series, format="mixed", dayfirst=True,
                                 errors="coerce")
        except (TypeError, ValueError):
            alt = pd.to_datetime(series, dayfirst=True, errors="coerce")
        out = out.fillna(alt)
    return out


def clean_labels(s: pd.Series) -> pd.Series:
    s = s.astype("string").str.strip()
    return s.replace(LABEL_MAP)


print("Pass 1/2: counting labels...")
totals: dict[str, int] = {}
for f in files:
    for chunk in pd.read_csv(f, usecols=[LABEL_COL], dtype=str,
                             chunksize=CHUNK_ROWS):
        lab = clean_labels(chunk[LABEL_COL])
        lab = lab[lab != "Label"]                      # repeated header rows
        for k, v in lab.value_counts().items():
            totals[k] = totals.get(k, 0) + int(v)

stride = {k: max(1, math.ceil(v / MAX_ROWS_PER_CLASS)) for k, v in totals.items()}
print("Class totals and thinning stride:")
for k, v in sorted(totals.items(), key=lambda kv: -kv[1]):
    print(f"  {k:<30}{v:>12,}  stride={stride[k]}")

print("\nPass 2/2: loading thinned rows...")
use_cols = SELECTED_FEATURES + [LABEL_COL, TIME_COL]
offset = {k: 0 for k in totals}
parts = []
for file_no, f in enumerate(files):
    for chunk in pd.read_csv(f, usecols=use_cols, low_memory=False,
                             chunksize=CHUNK_ROWS):
        chunk["_src"] = np.int16(file_no)
        chunk["_row_in_file"] = chunk.index.to_numpy()      # 0-based data row
        chunk[LABEL_COL] = clean_labels(chunk[LABEL_COL])
        chunk = chunk[chunk[LABEL_COL] != "Label"]
        pos = chunk.groupby(LABEL_COL).cumcount().to_numpy()
        off = chunk[LABEL_COL].map(offset).to_numpy()
        st = chunk[LABEL_COL].map(stride).to_numpy()
        keep = ((pos + off) % st) == 0
        for k, n in chunk[LABEL_COL].value_counts().items():
            offset[k] += int(n)
        parts.append(chunk[keep])
    print(f"  loaded {f.name}")

df = pd.concat(parts, ignore_index=True)
del parts
print("Loaded shape:", df.shape)

t = parse_timestamps(df[TIME_COL])
bad = float(t.isna().mean())
print(f"Unparsed timestamp fraction: {bad:.4%}")
if bad > 0.01:
    raise ValueError("More than 1% of timestamps could not be parsed.")
df["_t"] = t
df = df.dropna(subset=["_t"])

_chk = df.groupby("_src")["_t"].agg(["min", "max", "count"])
_chk.index = [files[int(i)].name for i in _chk.index]
print("\nParsed time range per file (compare with the file names!):")
print(_chk.to_string())

X_df = df[SELECTED_FEATURES].apply(pd.to_numeric, errors="coerce")
X_df = X_df.replace([np.inf, -np.inf], np.nan)

dropped = [c for c in X_df.columns if X_df[c].nunique(dropna=True) <= 1]
if dropped:
    print("Dropping constant/empty features:", dropped)
    X_df = X_df.drop(columns=dropped)
feature_names = X_df.columns.tolist()
X = X_df.to_numpy(dtype=np.float32)

le = LabelEncoder()
y = le.fit_transform(df[LABEL_COL].astype(str).to_numpy())
class_names = le.classes_
n_classes = len(class_names)
times_ns = df["_t"].astype("datetime64[ns]").astype("int64").to_numpy()
src = df["_src"].to_numpy(dtype=np.int16)
row_in_file = df["_row_in_file"].to_numpy(dtype=np.int64)
del df, X_df

print(f"\nRows: {len(y):,}   Classes: {n_classes}   Features: {len(feature_names)}")
for i, c in enumerate(class_names):
    print(f"  {c:<30}{int(np.sum(y == i)):>12,}")


# 3. CHRONOLOGICAL TEST SET AND FORWARD-CHAINING FOLDS

def thin_indices(idx: np.ndarray, cap: int | None) -> np.ndarray:
    if cap is None or len(idx) <= cap:
        return idx
    return idx[np.linspace(0, len(idx) - 1, cap).astype(int)]


dev_parts, test_parts = [], []
for cid, cname in enumerate(class_names):
    idx = np.flatnonzero(y == cid)
    idx = idx[np.argsort(times_ns[idx], kind="stable")]
    if len(idx) < 20:
        raise ValueError(f"Class '{cname}' has only {len(idx)} rows; merge it.")
    n_test = max(1, int(np.ceil(TEST_FRAC * len(idx))))
    dev_parts.append(idx[:-n_test])
    test_parts.append(idx[-n_test:])
development_idx = np.concatenate(dev_parts)
test_idx = np.concatenate(test_parts)

dev_sorted_by_class = []
for cid in range(n_classes):
    c = development_idx[y[development_idx] == cid]
    dev_sorted_by_class.append(c[np.argsort(times_ns[c], kind="stable")])


def make_folds(n_folds: int, cap: int | None, seed: int):
    """Expanding window: blocks 1..k -> block k+1, per class."""
    folds = []
    for fold in range(n_folds):
        tr_parts, va_parts = [], []
        for cid, c in enumerate(dev_sorted_by_class):
            blocks = np.array_split(c, n_folds + 1)
            tr = np.concatenate(blocks[: fold + 1])
            va = blocks[fold + 1]
            if GAP_MINUTES > 0 and len(va):
                cutoff = times_ns[va].min() - int(GAP_MINUTES * 60 * 1e9)
                tr = tr[times_ns[tr] < cutoff]
            if len(tr) == 0 or len(va) == 0:
                raise ValueError(
                    f"Empty block for class '{class_names[cid]}' fold {fold + 1}.")
            tr_parts.append(thin_indices(tr, cap))
            va_parts.append(va)
        rng = np.random.default_rng(seed + fold)
        folds.append((rng.permutation(np.concatenate(tr_parts)),
                      rng.permutation(np.concatenate(va_parts))))
    return folds


folds_A = make_folds(A_FOLDS, A_CAP_PER_CLASS, SEED)
folds_B = make_folds(B_FOLDS, B_CAP_PER_CLASS, SEED)
for name, fs in [("Stage A", folds_A), ("Stage B", folds_B)]:
    for i, (tr, va) in enumerate(fs, 1):
        print(f"{name} fold {i}: train={len(tr):,} val={len(va):,}")

pd.DataFrame([{
    "class": cn,
    "dev_rows": int(np.sum(y[development_idx] == i)),
    "test_rows": int(np.sum(y[test_idx] == i)),
} for i, cn in enumerate(class_names)]).to_csv(
    OUTPUT_DIR / "class_split_summary.csv", index=False)


# 4. TRAIN / EVALUATE HELPERS

def class_weights(y_tr: np.ndarray, power: float) -> np.ndarray:
    counts = np.bincount(y_tr, minlength=n_classes)
    return (len(y_tr) / (n_classes * np.maximum(counts, 1))) ** power


def build_model(params: dict, seed: int, n_estimators: int,
                early_stop: bool) -> xgb.XGBClassifier:
    kw = dict(
        objective="multi:softprob", num_class=n_classes,
        eval_metric="mlogloss", tree_method="hist", device=DEVICE,
        n_estimators=n_estimators, random_state=seed, verbosity=0,
        **params,
    )
    if early_stop:
        kw["early_stopping_rounds"] = EARLY_STOPPING_ROUNDS
    return xgb.XGBClassifier(**kw)


def evaluate(params_full: dict, folds, seed: int, trial=None):
    p = dict(params_full)
    wp = p.pop("class_weight_power")
    scores, rounds = [], []
    for k, (tr, va) in enumerate(folds):
        w = class_weights(y[tr], wp)[y[tr]]
        m = build_model(p, seed, MAX_BOOST_ROUNDS, early_stop=True)
        m.fit(X[tr], y[tr], sample_weight=w,
              eval_set=[(X[va], y[va])], verbose=False)
        pred = m.predict(X[va])
        scores.append(float(f1_score(y[va], pred, labels=np.arange(n_classes),
                                     average="macro", zero_division=0)))
        rounds.append(int(m.best_iteration) + 1)
        if trial is not None:
            trial.report(float(np.mean(scores)), step=k)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return scores, rounds


# 5. STAGE A: BROAD OPTUNA SEARCH

def suggest(trial: optuna.Trial) -> dict:
    params = {
        "class_weight_power": trial.suggest_float("class_weight_power", 0.0, 1.0),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.30, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 50.0, log=True),
        "gamma": trial.suggest_float("gamma", 0.0, 10.0),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.5, 1.0),
        "colsample_bynode": trial.suggest_float("colsample_bynode", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 50.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 200.0, log=True),
        "max_bin": trial.suggest_categorical("max_bin", [64, 128, 256, 512, 1024]),
        "max_delta_step": trial.suggest_int("max_delta_step", 0, 5),
        "grow_policy": trial.suggest_categorical("grow_policy",
                                                 ["depthwise", "lossguide"]),
    }
    if params["grow_policy"] == "lossguide":
        params["max_leaves"] = trial.suggest_int("max_leaves", 16, 512, log=True)
    return params


def objective(trial: optuna.Trial) -> float:
    params = suggest(trial)
    scores, rounds = evaluate(params, folds_A, SEED, trial)
    trial.set_user_attr("fold_macro_f1", scores)
    trial.set_user_attr("best_rounds", rounds)
    return float(np.mean(scores))


study = optuna.create_study(
    study_name=STUDY_NAME, storage=STUDY_DB, load_if_exists=True,
    direction="maximize",
    sampler=optuna.samplers.TPESampler(
        seed=SEED, multivariate=True, group=True, n_startup_trials=40),
    pruner=optuna.pruners.MedianPruner(n_startup_trials=20, n_warmup_steps=0),
)

done = len([t for t in study.trials if t.state in (
    optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)])
remaining = max(0, N_TRIALS_A - done)
print(f"\nStage A: {done} trials already in study, running {remaining} more...")
t0 = time.time()
if remaining:
    study.optimize(objective, n_trials=remaining, show_progress_bar=True)
print(f"Stage A finished in {(time.time() - t0) / 60:.1f} min")

study.trials_dataframe().to_csv(OUTPUT_DIR / "optuna_trials_stageA.csv", index=False)

completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
if not completed:
    raise RuntimeError("No completed Stage A trials.")
top = sorted(completed, key=lambda t: t.value, reverse=True)[:STAGE_B_TOP_K]
print("\nTop Stage A trials:")
for t in top:
    print(f"  trial {t.number:>4}  macro F1 = {t.value:.5f}")

# 6. STAGE B: CONFIRM TOP TRIALS (bigger folds, several seeds)

stage_b_path = OUTPUT_DIR / "stageB_results.csv"
if REUSE_STAGE_B and stage_b_path.exists():
    print(f"\nStage B: reusing saved results from {stage_b_path.name}")
    stage_b = pd.read_csv(stage_b_path).sort_values(
        "robust_score", ascending=False)
    best_no = int(stage_b.iloc[0]["stageA_trial"])
    best_trial = next(t for t in completed if t.number == best_no)
    final_rounds = max(1, int(stage_b.iloc[0]["mean_best_rounds"]
                              * FINAL_ROUNDS_MULTIPLIER))
else:
    print("\nStage B: re-evaluating top trials on larger folds with several seeds...")
    rows, b_results = [], {}
    for t in top:
        all_scores, all_rounds = [], []
        for s in B_SEEDS:
            sc, rd = evaluate(t.params, folds_B, s)
            all_scores += sc
            all_rounds += rd
        mean, std = float(np.mean(all_scores)), float(np.std(all_scores))
        robust = mean - STABILITY_PENALTY * std
        b_results[t.number] = (robust, all_rounds)
        rows.append({"stageA_trial": t.number, "stageA_f1": t.value,
                     "stageB_mean_f1": mean, "stageB_std": std,
                     "robust_score": robust,
                     "mean_best_rounds": float(np.mean(all_rounds)),
                     **t.params})
        print(f"  trial {t.number:>4}: mean={mean:.5f} std={std:.5f} robust={robust:.5f}")

    stage_b = pd.DataFrame(rows).sort_values("robust_score", ascending=False)
    stage_b.to_csv(OUTPUT_DIR / "stageB_results.csv", index=False)

    best_no = int(stage_b.iloc[0]["stageA_trial"])
    best_trial = next(t for t in top if t.number == best_no)
    final_rounds = max(1, int(np.mean(b_results[best_no][1])
                              * FINAL_ROUNDS_MULTIPLIER))

best_params = dict(best_trial.params)
weight_power = best_params.pop("class_weight_power")

print("\n" + "=" * 65)
print(f"WINNER: Stage A trial {best_no}")
print("=" * 65)
print("class_weight_power:", round(weight_power, 4))
for k, v in best_params.items():
    print(f"{k}: {v}")
print("final_n_estimators:", final_rounds)


def per_fold_class_f1(params_full: dict, folds, seed: int) -> pd.DataFrame:
    p = dict(params_full)
    wp = p.pop("class_weight_power")
    rows = []
    for k, (tr, va) in enumerate(folds, start=1):
        w = class_weights(y[tr], wp)[y[tr]]
        m = build_model(p, seed, MAX_BOOST_ROUNDS, early_stop=True)
        m.fit(X[tr], y[tr], sample_weight=w,
              eval_set=[(X[va], y[va])], verbose=False)
        pr = m.predict(X[va])
        f1c = f1_score(y[va], pr, labels=np.arange(n_classes), average=None,
                       zero_division=0)
        for cid in range(n_classes):
            rows.append({"fold": k, "class": class_names[cid],
                         "val_rows": int(np.sum(y[va] == cid)),
                         "f1": float(f1c[cid])})
    return pd.DataFrame(rows)


print("\nPer-fold, per-class F1 of the winner (Stage B folds)...")
fold_class = per_fold_class_f1(best_trial.params, folds_B, SEED)
fold_class.to_csv(OUTPUT_DIR / "winner_fold_class_f1.csv", index=False)
print(fold_class.pivot(index="class", columns="fold", values="f1").round(4)
      .to_string())


def parse_ts(series: pd.Series) -> pd.Series:
    return parse_timestamps(series)


def export_test_manifest(pred_labels: np.ndarray, max_proba: np.ndarray) -> None:

    meta = pd.DataFrame({
        "_src": src[test_idx],
        "row_in_file": row_in_file[test_idx],
        "true_label": class_names[y[test_idx]],
        "pred_label": class_names[pred_labels],
        "max_proba": max_proba.astype(np.float32),
    })
    meta["correct"] = meta["true_label"] == meta["pred_label"]

    want = list(dict.fromkeys(id_cols + [TIME_COL, LABEL_COL] + feature_names))
    pieces = []
    for fi, f in enumerate(files):
        sub = meta[meta["_src"] == fi]
        if sub.empty:
            continue
        need = sub["row_in_file"].to_numpy()
        got = []
        for chunk in pd.read_csv(f, usecols=want, low_memory=False,
                                 chunksize=CHUNK_ROWS):
            hit = chunk[np.isin(chunk.index.to_numpy(), need)].copy()
            if len(hit):
                hit["row_in_file"] = hit.index.to_numpy()
                got.append(hit)
        if not got:
            continue
        g = pd.concat(got).rename(columns={LABEL_COL: "Label_raw"})
        m = sub.merge(g, on="row_in_file", how="left")
        m.insert(0, "source_file", f.name)
        m.insert(1, "csv_line_number", m["row_in_file"] + 2)   # +1 header, +1 for 1-based
        pieces.append(m.drop(columns=["_src"]))

    manifest = pd.concat(pieces, ignore_index=True)
    manifest["_ts"] = parse_ts(manifest[TIME_COL])
    manifest = manifest.sort_values(["source_file", "_ts"], kind="stable")

    front = ["source_file", "csv_line_number", "row_in_file"] + \
            [c for c in id_cols if c not in feature_names] + \
            [TIME_COL, "Label_raw", "true_label", "pred_label", "correct",
             "max_proba"]
    ordered = front + [c for c in feature_names]
    ordered = list(dict.fromkeys(ordered))
    manifest[ordered].to_csv(OUTPUT_DIR / "test_flows_manifest.csv", index=False)
    manifest.loc[~manifest["correct"], ordered].to_csv(
        OUTPUT_DIR / "test_flows_misclassified.csv", index=False)

    summ = (manifest.groupby(["source_file", "true_label"])
            .agg(test_flows=("correct", "size"),
                 correctly_classified=("correct", "sum"),
                 first_time=("_ts", "min"), last_time=("_ts", "max"))
            .reset_index())
    summ.to_csv(OUTPUT_DIR / "test_flows_summary_by_file_class.csv", index=False)
    print("\nTest-flow manifest written:", len(manifest), "flows")
    print(summ.to_string(index=False))


# 7. DEVELOPMENT MODEL -> INTERNAL TEST

X_dev, y_dev = X[development_idx], y[development_idx]
X_te, y_te = X[test_idx], y[test_idx]

print(f"\nTraining development model ({final_rounds} trees)...")
dev_model = build_model(best_params, SEED, final_rounds, early_stop=False)
dev_model.fit(X_dev, y_dev,
              sample_weight=class_weights(y_dev, weight_power)[y_dev],
              verbose=False)
proba_te = dev_model.predict_proba(X_te)
pred = proba_te.argmax(axis=1)

report = classification_report(y_te, pred, labels=np.arange(n_classes),
                               target_names=class_names, zero_division=0,
                               digits=4)
matrix = confusion_matrix(y_te, pred, labels=np.arange(n_classes))
macro = f1_score(y_te, pred, labels=np.arange(n_classes), average="macro",
                 zero_division=0)
print("\n" + "=" * 65)
print("RESERVED CIC-IDS2018 CHRONOLOGICAL TEST RESULTS")
print("=" * 65)
print(report)
print(matrix)
print("Internal test Macro F1:", round(macro, 6))

dev_model.get_booster().save_model(OUTPUT_DIR / "xgboost_2018_development_model.json")
(OUTPUT_DIR / "internal_test_report.txt").write_text(
    report + f"\nInternal test Macro F1: {macro:.6f}\n", encoding="utf-8")
pd.DataFrame(matrix, index=class_names, columns=class_names).to_csv(
    OUTPUT_DIR / "internal_test_confusion_matrix.csv")

export_test_manifest(pred, proba_te.max(axis=1))


# 8. REFIT ON ALL 2018 DATA AND SAVE

print("\nRefitting on all CIC-IDS2018 rows...")
final_model = build_model(best_params, SEED, final_rounds, early_stop=False)
final_model.fit(X, y, sample_weight=class_weights(y, weight_power)[y],
                verbose=False)
final_model.get_booster().save_model(OUTPUT_DIR / "xgboost_2018_final.json")

with open(OUTPUT_DIR / "feature_names.json", "w", encoding="utf-8") as f:
    json.dump(feature_names, f, indent=2)
with open(OUTPUT_DIR / "label_classes.json", "w", encoding="utf-8") as f:
    json.dump([str(c) for c in class_names], f, indent=2)
with open(OUTPUT_DIR / "experiment_config.json", "w", encoding="utf-8") as f:
    json.dump({
        "feature_set": "multiclass_mrmr_top25",
        "features_used": feature_names,
        "id_columns_in_manifest": id_cols,
        "dropped_constant_features": dropped,
        "label_map": LABEL_MAP,
        "max_rows_per_class": MAX_ROWS_PER_CLASS,
        "test_fraction_per_class": TEST_FRAC,
        "stageA": {"trials": N_TRIALS_A, "folds": A_FOLDS, "cap": A_CAP_PER_CLASS},
        "stageB": {"top_k": STAGE_B_TOP_K, "folds": B_FOLDS,
                   "cap": B_CAP_PER_CLASS, "seeds": B_SEEDS,
                   "stability_penalty": STABILITY_PENALTY},
        "winner_stageA_trial": best_no,
        "best_params": best_params,
        "class_weight_power": weight_power,
        "final_n_estimators": final_rounds,
        "internal_test_macro_f1": float(macro),
        "xgboost_version": xgb.__version__,
        "seed": SEED,
    }, f, indent=2)

print("\nFINISHED. Results in:", OUTPUT_DIR)