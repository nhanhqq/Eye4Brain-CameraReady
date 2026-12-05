#!/usr/bin/env python3
"""Parse raw experimental reports into structured JSON and CSV tables in results/."""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

CLASS_NAMES = {
    "SEEDIV": ["Neutral", "Sad", "Fear", "Happy"],
    "SEEDV": ["Disgust", "Fear", "Sad", "Neutral", "Happy"],
}

DATASET_DISPLAY = {
    "SEEDIV": "SEED-IV",
    "SEEDV": "SEED-V",
}

ACTIVE_PARAMS = {
    "SEEDIV": {"total": 228_880, "classical": 228_832, "quantum": 48},
    "SEEDV": {"total": 229_773, "classical": 229_725, "quantum": 48},
}


def _parse_mean_sd(cell: str) -> tuple[float, float]:
    match = re.search(r"([0-9]+\.[0-9]+)\s*±\s*([0-9]+\.[0-9]+)", cell)
    if not match:
        raise ValueError(f"Could not parse mean ± SD from: {cell!r}")
    return float(match.group(1)), float(match.group(2))


def _parse_delta_ci(cell: str) -> dict[str, float] | None:
    if "—" in cell or cell.strip() == "-":
        return None
    match = re.search(r"([+-]?[0-9]+\.[0-9]+)\s*\[([+-]?[0-9]+\.[0-9]+),\s*([+-]?[0-9]+\.[0-9]+)\]", cell)
    if not match:
        raise ValueError(f"Could not parse delta CI from: {cell!r}")
    return {
        "delta": float(match.group(1)),
        "ci_low": float(match.group(2)),
        "ci_high": float(match.group(3)),
    }


def parse_main_report(report_path: Path) -> dict[str, Any]:
    text = report_path.read_text(encoding="utf-8")

    # 1. Summary tables (Cross-subject & Subject-dependent)
    summary_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    current_protocol: str | None = None
    for line in text.splitlines():
        if line.startswith("## Cross-subject"):
            current_protocol = "cross_subject"
        elif line.startswith("## Subject-dependent"):
            current_protocol = "subject_dependent"
        elif line.startswith("## "):
            current_protocol = None
        elif current_protocol and (line.startswith("| SEEDIV |") or line.startswith("| SEEDV |")):
            cols = [c.strip() for c in line.strip("|").split("|")]
            ds = cols[0]
            n_subj = int(cols[2].split("/")[0].strip())
            n_runs = int(cols[3].split("/")[0].strip())
            acc_m, acc_s = _parse_mean_sd(cols[4])
            bacc_m, bacc_s = _parse_mean_sd(cols[7])
            mp_m, mp_s = _parse_mean_sd(cols[8])
            mr_m, mr_s = _parse_mean_sd(cols[9])
            mf1_m, mf1_s = _parse_mean_sd(cols[10])
            wf1_m, wf1_s = _parse_mean_sd(cols[11])
            kap_m, kap_s = _parse_mean_sd(cols[12])
            mcc_m, mcc_s = _parse_mean_sd(cols[13])
            mauc_m, mauc_s = _parse_mean_sd(cols[14])
            wauc_m, wauc_s = _parse_mean_sd(cols[15])
            summary_by_key[(current_protocol, ds)] = {
                "dataset": DATASET_DISPLAY[ds],
                "dataset_key": ds,
                "protocol": current_protocol,
                "num_subjects": n_subj,
                "num_runs": n_runs,
                "seeds": [7, 42],
                "class_names": CLASS_NAMES[ds],
                "parameters": ACTIVE_PARAMS[ds],
                "metrics": {
                    "accuracy": {"mean": acc_m, "sd": acc_s},
                    "balanced_accuracy": {"mean": bacc_m, "sd": bacc_s},
                    "macro_precision": {"mean": mp_m, "sd": mp_s},
                    "macro_recall": {"mean": mr_m, "sd": mr_s},
                    "macro_f1": {"mean": mf1_m, "sd": mf1_s},
                    "weighted_f1": {"mean": wf1_m, "sd": wf1_s},
                    "cohen_kappa": {"mean": kap_m, "sd": kap_s},
                    "matthews_corrcoef": {"mean": mcc_m, "sd": mcc_s},
                    "roc_auc_macro_ovr": {"mean": mauc_m, "sd": mauc_s},
                    "roc_auc_weighted_ovr": {"mean": wauc_m, "sd": wauc_s},
                },
            }

    # 2. Per-subject/per-seed rows
    per_run_rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        if line.startswith("| cross-subject |") or line.startswith("| subject-dependent |"):
            cols = [c.strip() for c in line.strip("|").split("|")]
            if len(cols) >= 19 and cols[6] == "final":
                proto = "cross_subject" if cols[0] == "cross-subject" else "subject_dependent"
                ds = cols[1]
                tr_n, te_n = (int(x) for x in cols[8].split("/"))
                per_run_rows.append(
                    {
                        "protocol": proto,
                        "dataset": DATASET_DISPLAY[ds],
                        "dataset_key": ds,
                        "fold": int(cols[3]),
                        "subject": int(cols[4]),
                        "seed": int(cols[5]),
                        "best_epoch": int(cols[7]),
                        "target_train_samples": tr_n,
                        "target_test_samples": te_n,
                        "accuracy": float(cols[9]),
                        "balanced_accuracy": float(cols[10]),
                        "macro_precision": float(cols[11]),
                        "macro_recall": float(cols[12]),
                        "macro_f1": float(cols[13]),
                        "weighted_f1": float(cols[14]),
                        "roc_auc_macro_ovr": float(cols[15]),
                        "roc_auc_weighted_ovr": float(cols[16]),
                        "cohen_kappa": float(cols[17]),
                        "matthews_corrcoef": float(cols[18]),
                    }
                )

    # 3. Confusion matrices and per-class tables
    pattern = re.compile(
        r"### (cross-subject|subject-dependent) — (SEEDIV|SEEDV) \(V7 final\), subject (\d+), seed (\d+)\n\n"
        r"(.*?)\nConfusion matrix \(true rows × predicted columns\):\n\n```text\n(.*?)\n```",
        re.S,
    )
    cm_blocks = pattern.findall(text)

    pooled_cms: dict[tuple[str, str], list[list[int]]] = {}
    per_class_aucs: dict[tuple[str, str], dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    subject_run_acc: dict[tuple[str, str], dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    subject_run_f1: dict[tuple[str, str], dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))

    for r in per_run_rows:
        key = (r["protocol"], r["dataset_key"])
        subject_run_acc[key][r["subject"]].append(r["accuracy"])
        subject_run_f1[key][r["subject"]].append(r["macro_f1"])

    for proto_raw, ds, subj_s, seed_s, cls_table, cm_text in cm_blocks:
        proto = "cross_subject" if proto_raw == "cross-subject" else "subject_dependent"
        key = (proto, ds)
        cm = [[int(v) for v in row.split()] for row in cm_text.strip().splitlines()]
        k = len(cm)
        if key not in pooled_cms:
            pooled_cms[key] = [[0] * k for _ in range(k)]
        for i in range(k):
            for j in range(k):
                pooled_cms[key][i][j] += cm[i][j]

        for idx, line in enumerate(cls_table.strip().splitlines()[2:]):
            cols = [c.strip() for c in line.strip("|").split("|")]
            per_class_aucs[key][idx].append(float(cols[4].rstrip("%")))

    # Attach pooled confusion matrix, row-normalized percentages, per-class metrics, and per-subject averages
    benchmarks = []
    for key in [
        ("cross_subject", "SEEDIV"),
        ("subject_dependent", "SEEDIV"),
        ("cross_subject", "SEEDV"),
        ("subject_dependent", "SEEDV"),
    ]:
        entry = summary_by_key[key]
        cm = pooled_cms[key]
        k = len(cm)
        row_norm = [
            [round(100.0 * cm[i][j] / max(sum(cm[i]), 1), 2) for j in range(k)]
            for i in range(k)
        ]
        per_class = []
        for i, cname in enumerate(entry["class_names"]):
            row_sum = sum(cm[i])
            col_sum = sum(cm[r][i] for r in range(k))
            tp = cm[i][i]
            prec = 100.0 * tp / max(col_sum, 1)
            rec = 100.0 * tp / max(row_sum, 1)
            f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
            auc_mean = statistics.mean(per_class_aucs[key][i])
            per_class.append(
                {
                    "class_id": i,
                    "class_name": cname,
                    "precision": round(prec, 2),
                    "recall": round(rec, 2),
                    "f1": round(f1, 2),
                    "ovr_roc_auc": round(auc_mean, 2),
                    "pooled_support": row_sum,
                }
            )

        per_subject = []
        for subj in sorted(subject_run_acc[key]):
            per_subject.append(
                {
                    "subject": subj,
                    "accuracy_mean": round(statistics.mean(subject_run_acc[key][subj]), 2),
                    "macro_f1_mean": round(statistics.mean(subject_run_f1[key][subj]), 2),
                    "seed_accuracies": subject_run_acc[key][subj],
                }
            )

        entry["confusion_matrix_counts"] = cm
        entry["confusion_matrix_row_pct"] = row_norm
        entry["total_evaluated_sequences"] = sum(sum(r) for r in cm)
        entry["per_class_pooled"] = per_class
        entry["per_subject"] = per_subject
        benchmarks.append(entry)

    return {
        "model": "Eye4Brain",
        "protocol_note": (
            "Cross-subject uses Leave-One-Subject-Out (LOSO) CV; subject-dependent trains on N-1 "
            "source subjects plus 50% disjoint target (session, trial) groups and tests on the "
            "remaining 50% target trials. All metrics average seeds 7 and 42 within each subject "
            "before computing cross-subject Mean ± SD (ddof=1)."
        ),
        "benchmarks": benchmarks,
        "per_run_count": len(per_run_rows),
        "per_run": per_run_rows,
    }


def parse_ablation_report(ablation_path: Path) -> dict[str, Any]:
    text = ablation_path.read_text(encoding="utf-8")

    # 1. Variant catalog
    catalog: dict[str, dict[str, str]] = {}
    in_catalog = False
    for line in text.splitlines():
        if line.startswith("## Component catalog"):
            in_catalog = True
            continue
        if in_catalog and line.startswith("## "):
            in_catalog = False
        if in_catalog and line.startswith("| P"):
            cols = [c.strip() for c in line.strip("|").split("|")]
            vid = cols[0]
            name = "Full Eye4Brain" if vid == "P00" else cols[1]
            definition = (
                "Complete Eye4Brain architecture (all multimodal, temporal, quantum, and expert pathways)"
                if vid == "P00"
                else cols[2]
            )
            catalog[vid] = {"variant_id": vid, "name": name, "definition": definition}

    # 2. Main 4 benchmark tables
    section_map = {
        "### SEEDIV — Cross-subject": ("SEED-IV", "cross_subject"),
        "### SEEDIV — Subject-dependent": ("SEED-IV", "subject_dependent"),
        "### SEEDV — Cross-subject": ("SEED-V", "cross_subject"),
        "### SEEDV — Subject-dependent": ("SEED-V", "subject_dependent"),
    }
    records: dict[tuple[str, str, str], dict[str, Any]] = {}
    current_ctx: tuple[str, str] | None = None

    for line in text.splitlines():
        if line in section_map:
            current_ctx = section_map[line]
            continue
        if line.startswith("## "):
            current_ctx = None
            continue
        if current_ctx and line.startswith("| P"):
            cols = [c.strip() for c in line.strip("|").split("|")]
            vid = cols[0]
            ds, proto = current_ctx
            acc_m, acc_s = _parse_mean_sd(cols[2])
            f1_m, f1_s = _parse_mean_sd(cols[3])
            bacc_m, bacc_s = _parse_mean_sd(cols[4])
            delta_acc = _parse_delta_ci(cols[5])
            records[(ds, proto, vid)] = {
                "variant_id": vid,
                "name": catalog[vid]["name"],
                "dataset": ds,
                "protocol": proto,
                "accuracy_mean": acc_m,
                "accuracy_sd": acc_s,
                "macro_f1_mean": f1_m,
                "macro_f1_sd": f1_s,
                "balanced_accuracy_mean": bacc_m,
                "balanced_accuracy_sd": bacc_s,
                "delta_acc_pp": delta_acc,
                "delta_macro_f1_pp": None,
            }

    # 3. Paired Macro-F1 deltas
    in_f1 = False
    for line in text.splitlines():
        if line.startswith("## Paired Macro-F1 deltas"):
            in_f1 = True
            continue
        if in_f1 and line.startswith("## "):
            in_f1 = False
        if in_f1 and line.startswith("| P"):
            cols = [c.strip() for c in line.strip("|").split("|")]
            vid = cols[0]
            ds = DATASET_DISPLAY[cols[2]]
            proto = "cross_subject" if cols[3] == "cross-subject" else "subject_dependent"
            records[(ds, proto, vid)]["delta_macro_f1_pp"] = _parse_delta_ci(cols[4])

    ordered_rows = []
    for ds in ("SEED-IV", "SEED-V"):
        for proto in ("cross_subject", "subject_dependent"):
            for vid in sorted(catalog):
                ordered_rows.append(records[(ds, proto, vid)])

    return {
        "model": "Eye4Brain",
        "protocol_note": (
            "All 17 variants (Full Eye4Brain P00 and 16 Leave-One-Component-Out ablations P01–P16) "
            "were trained and evaluated under the identical full 150-epoch protocol, cross-validation "
            "folds, trial splits, hyperparameters, and random seeds (7 and 42). Paired deltas "
            "(Δ = Full Eye4Brain − Ablation, in percentage points) report subject-level seed-averaged "
            "differences with 10,000-resample bootstrap 95% confidence intervals."
        ),
        "catalog": [catalog[vid] for vid in sorted(catalog)],
        "results": ordered_rows,
    }


def export_all(report_path: Path, ablation_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    main_data = parse_main_report(report_path)
    ablation_data = parse_ablation_report(ablation_path)

    # Save JSONs
    summary_export = {k: v for k, v in main_data.items() if k != "per_run"}
    (out_dir / "summary_metrics.json").write_text(json.dumps(summary_export, indent=2) + "\n")
    (out_dir / "ablation_results.json").write_text(json.dumps(ablation_data, indent=2) + "\n")

    # Save main_results.csv
    with (out_dir / "main_results.csv").open("w", newline="") as f:
        fields = [
            "dataset",
            "protocol",
            "num_subjects",
            "num_runs",
            "accuracy_mean",
            "accuracy_sd",
            "balanced_accuracy_mean",
            "balanced_accuracy_sd",
            "macro_precision_mean",
            "macro_precision_sd",
            "macro_recall_mean",
            "macro_recall_sd",
            "macro_f1_mean",
            "macro_f1_sd",
            "weighted_f1_mean",
            "weighted_f1_sd",
            "cohen_kappa_mean",
            "cohen_kappa_sd",
            "mcc_mean",
            "mcc_sd",
            "roc_auc_macro_ovr_mean",
            "roc_auc_macro_ovr_sd",
            "roc_auc_weighted_ovr_mean",
            "roc_auc_weighted_ovr_sd",
            "total_params",
            "quantum_params",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for b in main_data["benchmarks"]:
            m = b["metrics"]
            w.writerow(
                {
                    "dataset": b["dataset"],
                    "protocol": b["protocol"],
                    "num_subjects": b["num_subjects"],
                    "num_runs": b["num_runs"],
                    "accuracy_mean": m["accuracy"]["mean"],
                    "accuracy_sd": m["accuracy"]["sd"],
                    "balanced_accuracy_mean": m["balanced_accuracy"]["mean"],
                    "balanced_accuracy_sd": m["balanced_accuracy"]["sd"],
                    "macro_precision_mean": m["macro_precision"]["mean"],
                    "macro_precision_sd": m["macro_precision"]["sd"],
                    "macro_recall_mean": m["macro_recall"]["mean"],
                    "macro_recall_sd": m["macro_recall"]["sd"],
                    "macro_f1_mean": m["macro_f1"]["mean"],
                    "macro_f1_sd": m["macro_f1"]["sd"],
                    "weighted_f1_mean": m["weighted_f1"]["mean"],
                    "weighted_f1_sd": m["weighted_f1"]["sd"],
                    "cohen_kappa_mean": m["cohen_kappa"]["mean"],
                    "cohen_kappa_sd": m["cohen_kappa"]["sd"],
                    "mcc_mean": m["matthews_corrcoef"]["mean"],
                    "mcc_sd": m["matthews_corrcoef"]["sd"],
                    "roc_auc_macro_ovr_mean": m["roc_auc_macro_ovr"]["mean"],
                    "roc_auc_macro_ovr_sd": m["roc_auc_macro_ovr"]["sd"],
                    "roc_auc_weighted_ovr_mean": m["roc_auc_weighted_ovr"]["mean"],
                    "roc_auc_weighted_ovr_sd": m["roc_auc_weighted_ovr"]["sd"],
                    "total_params": b["parameters"]["total"],
                    "quantum_params": b["parameters"]["quantum"],
                }
            )

    # Save per_subject_results.csv
    with (out_dir / "per_subject_results.csv").open("w", newline="") as f:
        fields = [
            "dataset",
            "protocol",
            "fold",
            "subject",
            "seed",
            "best_epoch",
            "target_train_samples",
            "target_test_samples",
            "accuracy",
            "balanced_accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "weighted_f1",
            "roc_auc_macro_ovr",
            "roc_auc_weighted_ovr",
            "cohen_kappa",
            "matthews_corrcoef",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in main_data["per_run"]:
            w.writerow({k: row[k] for k in fields})

    # Save ablation_results.csv
    with (out_dir / "ablation_results.csv").open("w", newline="") as f:
        fields = [
            "dataset",
            "protocol",
            "variant_id",
            "name",
            "accuracy_mean",
            "accuracy_sd",
            "macro_f1_mean",
            "macro_f1_sd",
            "balanced_accuracy_mean",
            "balanced_accuracy_sd",
            "delta_acc_pp",
            "delta_acc_ci_low",
            "delta_acc_ci_high",
            "delta_macro_f1_pp",
            "delta_macro_f1_ci_low",
            "delta_macro_f1_ci_high",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in ablation_data["results"]:
            da = r["delta_acc_pp"] or {}
            df = r["delta_macro_f1_pp"] or {}
            w.writerow(
                {
                    "dataset": r["dataset"],
                    "protocol": r["protocol"],
                    "variant_id": r["variant_id"],
                    "name": r["name"],
                    "accuracy_mean": r["accuracy_mean"],
                    "accuracy_sd": r["accuracy_sd"],
                    "macro_f1_mean": r["macro_f1_mean"],
                    "macro_f1_sd": r["macro_f1_sd"],
                    "balanced_accuracy_mean": r["balanced_accuracy_mean"],
                    "balanced_accuracy_sd": r["balanced_accuracy_sd"],
                    "delta_acc_pp": da.get("delta", ""),
                    "delta_acc_ci_low": da.get("ci_low", ""),
                    "delta_acc_ci_high": da.get("ci_high", ""),
                    "delta_macro_f1_pp": df.get("delta", ""),
                    "delta_macro_f1_ci_low": df.get("ci_low", ""),
                    "delta_macro_f1_ci_high": df.get("ci_high", ""),
                }
            )

    print(
        f"Exported {len(main_data['benchmarks'])} main benchmarks ({main_data['per_run_count']} runs) "
        f"and {len(ablation_data['results'])} ablation entries to {out_dir}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export verified metrics and ablation tables.")
    parser.add_argument("--report", default="../report.MD")
    parser.add_argument("--ablation", default="../report_ablation.md")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    export_all(Path(args.report), Path(args.ablation), Path(args.out))


if __name__ == "__main__":
    main()
