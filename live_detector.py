#!/usr/bin/env python3
""""
  python3 live_detector.py --model xgboost_2018_development_model.json \
                           --features feature_names.json --labels label_classes.json
"""
import argparse
import csv
import difflib
import json
import os
import re
import socket
import sys
import time
from collections import Counter

import numpy as np
import xgboost as xgb


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def load_features(path):
    with open(path) as f:
        obj = json.load(f)
    if isinstance(obj, dict):
        for k in ("features", "feature_names", "columns", "features_used"):
            if k in obj:
                obj = obj[k]
                break
        else:
            raise SystemExit("features json is a dict without features/feature_names/columns key")
    return [str(x) for x in obj]


def build_index(features, header, mapping):
    """For each model feature, find its column index in the CICFlowMeter header."""
    hnorm = {norm(h.strip()): i for i, h in enumerate(header)}
    hexact = {h.strip(): i for i, h in enumerate(header)}
    idx, missing = [], []
    for f in features:
        src = mapping.get(f, f)
        if src in hexact:
            idx.append(hexact[src])
        elif norm(src) in hnorm:
            idx.append(hnorm[norm(src)])
        else:
            idx.append(None)
            missing.append(f)
    return idx, missing


def to_float(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return 0.0
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--features", required=True, help="json list of feature names in model order")
    ap.add_argument("--labels", help="json list of class names (index = class id)")
    ap.add_argument("--map", help="json {model_feature_name: cicflowmeter_column_name}")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--threshold", type=float, default=0.5, help="binary models: attack if p >= threshold")
    ap.add_argument("--benign-class", type=int, default=0, help="class id treated as benign")
    ap.add_argument("--nan-fill", type=float, default=0.0,
                    help="value for NaN/inf (use the same preprocessing as in training!)")
    ap.add_argument("--shap", action="store_true", help="print top SHAP features for each alert")
    ap.add_argument("--out", default="detections.csv")
    ap.add_argument("--append", action="store_true",
                    help="append to --out instead of starting a fresh file")
    ap.add_argument("--show-benign", action="store_true", help="also print benign flows")
    a = ap.parse_args()

    features = load_features(a.features)
    labels = None
    if a.labels:
        labels = json.load(open(a.labels))
        if isinstance(labels, dict):          # also accept {"classes": [...]} style files
            for k in ("classes", "labels", "label_classes"):
                if k in labels:
                    labels = labels[k]
                    break
    mapping = json.load(open(a.map)) if a.map else {}

    booster = xgb.Booster()
    booster.load_model(a.model)
    print(f"model loaded, {len(features)} features, booster feature_names set: "
          f"{booster.feature_names is not None}")

    try:
        num_class = int(json.loads(booster.save_config())["learner"]["learner_model_param"]["num_class"])
    except Exception:
        num_class = 0
    if num_class <= 1:
        print("model type: binary (class 0 = benign, class 1 = attack)")
        if labels is None:
            labels = ["BENIGN", "ATTACK"]
    else:
        print(f"model type: multiclass with {num_class} classes")
        if labels is None:
            print("WARNING: no --labels given, predictions will be shown as class numbers. "
                  "Pass --labels labels.json (list of class names in class-id order).")
        elif len(labels) != num_class:
            print(f"WARNING: --labels has {len(labels)} names but the model has {num_class} classes")

    explainer = None
    if a.shap:
        import shap
        explainer = shap.TreeExplainer(booster)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((a.host, a.port))
    srv.listen(1)
    print(f"waiting for the Java capture on {a.host}:{a.port} ...")

    mode = "a" if a.append else "w"
    need_header = (not a.append) or (not os.path.exists(a.out)) or os.path.getsize(a.out) == 0
    fout = open(a.out, mode, newline="")
    wr = csv.writer(fout)
    if need_header:
        wr.writerow(["time", "flow_ts", "flow_id", "src", "sport", "dst", "dport", "proto",
                     "pred_id", "pred", "prob", "top_features"])
        fout.flush()

    n_total = n_alert = n_skipped = 0
    per_class = Counter()
    try:
        while True:
            conn, addr = srv.accept()
            print("capture connected:", addr)
            f = conn.makefile("r", encoding="utf-8", newline="\n")
            header_line = f.readline()
            if not header_line:
                continue
            header = next(csv.reader([header_line.rstrip("\r\n")]))
            idx, missing = build_index(features, header, mapping)
            if missing:
                hn = [norm(h) for h in header]
                print("\nERROR: model features not found in the CICFlowMeter header:")
                for mname in missing:
                    close = difflib.get_close_matches(norm(mname), hn, n=2, cutoff=0.6)
                    print(f"  {mname!r}   closest header names: {[header[hn.index(c)].strip() for c in close]}")
                print("Fix with --map map.json ({model_feature: header_column}) and restart.")
                sys.exit(1)

            meta = {k: next((i for i, h in enumerate(header) if norm(h) == norm(k)), None)
                    for k in ("Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port", "Protocol", "Timestamp")}

            def m(row, k):
                i = meta[k]
                return row[i] if i is not None and i < len(row) else ""

            for line in f:
                line = line.rstrip("\r\n")
                if not line:
                    continue
                if line.startswith("Flow ID"):        
                    continue
                row = next(csv.reader([line]))
                if len(row) < len(header):
                    n_skipped += 1
                    continue
                x = np.array([[to_float(row[i]) for i in idx]], dtype=np.float32)
                x[~np.isfinite(x)] = a.nan_fill

                dm = xgb.DMatrix(x, feature_names=features)
                p = booster.predict(dm, validate_features=False)
                if p.ndim == 1 and p.shape[0] == 1:           
                    prob = float(p[0])
                    cls = 1 if prob >= a.threshold else 0
                else:                                             
                    pr = p.reshape(1, -1)[0]
                    cls = int(np.argmax(pr))
                    prob = float(pr[cls])
                name = labels[cls] if labels and cls < len(labels) else str(cls)
                is_attack = (cls != a.benign_class)

                n_total += 1
                per_class[name] += 1
                top = ""
                if is_attack:
                    n_alert += 1
                    if explainer is not None:
                        try:
                            sv = explainer.shap_values(dm)
                            if isinstance(sv, list):
                                sv = sv[cls]
                            sv = np.asarray(sv)
                            if sv.ndim == 3:
                                sv = sv[0, :, cls]
                            else:
                                sv = sv.reshape(-1)[:len(features)]
                            order = np.argsort(-np.abs(sv))[:5]
                            top = "; ".join(f"{features[j]}={x[0, j]:.4g}({sv[j]:+.3f})" for j in order)
                        except Exception as e:
                            top = f"shap failed: {e}"

                if is_attack or a.show_benign:
                    tag = "ALERT " if is_attack else "benign"
                    print(f"[{time.strftime('%H:%M:%S')}] {tag} {name:<14} p={prob:.3f}  "
                          f"{m(row, 'Src IP')}:{m(row, 'Src Port')} -> {m(row, 'Dst IP')}:{m(row, 'Dst Port')} "
                          f"proto={m(row, 'Protocol')}  {top}")
                wr.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), m(row, "Timestamp"), m(row, "Flow ID"),
                             m(row, "Src IP"), m(row, "Src Port"), m(row, "Dst IP"), m(row, "Dst Port"),
                             m(row, "Protocol"), cls, name, f"{prob:.4f}", top])
                fout.flush()

            print(f"capture disconnected. flows scored={n_total} alerts={n_alert} skipped_short_rows={n_skipped}")
            print("per class:", dict(per_class))
            conn.close()
    except KeyboardInterrupt:
        print(f"\nstopped. flows scored={n_total} alerts={n_alert} skipped_short_rows={n_skipped}")
        print("per class:", dict(per_class))
    finally:
        fout.close()
        srv.close()


if __name__ == "__main__":
    main()