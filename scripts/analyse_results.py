#!/usr/bin/env python3
"""
analyse_results.py
==================
Aggregate per-label AP and headline metrics across seeds, then print a
table grouped by (protocol, method) and a delta table showing gains/losses
of each method relative to BCE baseline.

Usage
-----
  # all results in the default output folder
  python scripts/analyse_results.py

  # specific folder
  python scripts/analyse_results.py --results_dir path/to/results

  # filter to specific protocols
  python scripts/analyse_results.py --protocols 1 3

Output
------
  TABLE 1 — Mean per-label AP (%) and headline mAP ± std across seeds
  TABLE 2 — Delta vs BCE baseline (positive = better)

Requires: numpy, tabulate  (pip install tabulate)
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

try:
    from tabulate import tabulate
    HAS_TABULATE = True
except ImportError:
    HAS_TABULATE = False

LABELS = ["building", "car", "tree", "water", "pavement", "ship"]

# Human-readable target-domain name per protocol (= split).
PROTOCOL_TARGET = {
    1: "UCM",
    2: "AID",
    3: "DFC15",
}

# Display order within each protocol
METHOD_ORDER = ["bce", "mixstyle", "efdmix", "csu", "swad", "ld_mixstyle"]


def find_result_files(results_dir):
    """Walk results_dir and return all test_metrics.json paths."""
    paths = []
    for root, _, files in os.walk(results_dir):
        for f in files:
            if f == "test_metrics.json":
                paths.append(os.path.join(root, f))
    return sorted(paths)


def load_records(paths):
    records = []
    for p in paths:
        try:
            with open(p) as f:
                d = json.load(f)
            if "sensitivity" in p:
                d.update({"method":d["method"]+p.split(d["method"])[-1]})
            # skip within-domain oracle runs for the main table
            records.append(d)
        except Exception as e:
            print(f"  [warn] could not read {p}: {e}", file=sys.stderr)
    return records


def group_records(records, protocols=None):
    """Group by (protocol, method, within_domain)."""
    groups = defaultdict(list)
    for r in records:
        proto  = r.get("protocol", "?")
        method = r.get("method",   "?").lower()
        wd     = r.get("within_domain", False)
        if protocols and proto not in protocols:
            continue
        groups[(proto, method, wd)].append(r)
    return groups


def aggregate(record_list):
    """Return dict of mean ± std over seeds for all metrics + per-label AP."""
    mAP_vals = [r["metrics"]["mAP"]  * 100 for r in record_list]
    CF1_vals = [r["metrics"]["CF1"]  * 100 for r in record_list]
    OF1_vals = [r["metrics"]["OF1"]  * 100 for r in record_list]

    per_label = []
    for r in record_list:
        ap_list = r["metrics"].get("per_label_AP", [])
        if ap_list:
            per_label.append([v * 100 for v in ap_list])

    result = {
        "n":    len(record_list),
        "mAP":  (np.mean(mAP_vals), np.std(mAP_vals)),
        "CF1":  (np.mean(CF1_vals), np.std(CF1_vals)),
        "OF1":  (np.mean(OF1_vals), np.std(OF1_vals)),
    }
    if per_label:
        arr = np.array(per_label)          # (n_seeds, L)
        result["per_label_mean"] = arr.mean(axis=0)
        result["per_label_std"]  = arr.std(axis=0)
    else:
        result["per_label_mean"] = np.full(len(LABELS), float("nan"))
        result["per_label_std"]  = np.full(len(LABELS), float("nan"))
    return result


def fmt(mu, sd, bold=False):
    s = f"{mu:.1f}±{sd:.1f}"
    return f"**{s}**" if bold else s


def print_table(agg_groups, protocols, protocol_target):
    """TABLE 1 — full per-label breakdown."""
    for proto in sorted(protocols):
        print(f"\n{'='*80}")
        target = protocol_target.get(proto, f"protocol-{proto}")
        print(f"  PROTOCOL {proto}  (target: {target})")
        print(f"{'='*80}")

        # Collect rows, non-oracle first then oracle
        rows_main, rows_oracle = [], []
        seen_methods = set()
        order = METHOD_ORDER + [
            m for (p, m, wd) in agg_groups
            if p == proto and not wd and m not in METHOD_ORDER
        ]
        for method in order:
            key_main   = (proto, method, False)
            key_oracle = (proto, method, True)
            if key_main in agg_groups and key_main not in seen_methods:
                seen_methods.add(key_main)
                a = agg_groups[key_main]
                rows_main.append((method, a))
            if key_oracle in agg_groups:
                rows_oracle.append((f"{method} (oracle)", agg_groups[key_oracle]))

        all_rows = rows_main + rows_oracle

        if not all_rows:
            print("  [no data for this protocol]")
            continue

        # Find best mAP among non-oracle rows for bolding
        best_map = max(
            a["mAP"][0] for m, a in rows_main
        ) if rows_main else -1

        headers = ["Method", "N"] + LABELS + ["mAP", "CF1", "OF1"]
        table   = []
        for method, a in all_rows:
            is_best = abs(a["mAP"][0] - best_map) < 0.05 and "(oracle)" not in method
            row = [method, a["n"]]
            for i, lbl in enumerate(LABELS):
                mu = a["per_label_mean"][i]
                sd = a["per_label_std"][i]
                row.append(f"{mu:.1f}" if not np.isnan(mu) else "N/A")
            row.append(fmt(*a["mAP"], bold=is_best))
            row.append(fmt(*a["CF1"]))
            row.append(fmt(*a["OF1"]))
            table.append(row)

        if HAS_TABULATE:
            print(tabulate(table, headers=headers, tablefmt="simple"))
        else:
            print("  " + "  ".join(f"{h:>10}" for h in headers))
            for row in table:
                print("  " + "  ".join(f"{str(v):>10}" for v in row))


def print_delta_table(agg_groups, protocols):
    """TABLE 2 — per-label AP delta relative to BCE."""
    print(f"\n{'='*80}")
    print("  DELTA vs BCE BASELINE (mAP and per-label AP, percentage points)")
    print(f"{'='*80}")

    headers = ["Method", "Proto"] + LABELS + ["ΔmAP"]
    table   = []
    for proto in sorted(protocols):
        base_key = (proto, "bce", False)
        if base_key not in agg_groups:
            continue
        base = agg_groups[base_key]
        base_map = base["mAP"][0]
        base_lbl = base["per_label_mean"]

        order = METHOD_ORDER + [
            m for (p, m, wd) in agg_groups
            if p == proto and not wd and m not in METHOD_ORDER
        ]
        for method in order:
            if method == "bce":
                continue
            key = (proto, method, False)
            if key not in agg_groups:
                continue
            a    = agg_groups[key]
            dlbl = a["per_label_mean"] - base_lbl
            dmap = a["mAP"][0] - base_map

            def sign(v):
                if np.isnan(v):
                    return "N/A"
                return f"{v:+.1f}"

            row = [method, proto]
            for i in range(len(LABELS)):
                row.append(sign(dlbl[i]))
            row.append(sign(dmap))
            table.append(row)

    if HAS_TABULATE:
        print(tabulate(table, headers=headers, tablefmt="simple"))
    else:
        print("  " + "  ".join(f"{h:>10}" for h in headers))
        for row in table:
            print("  " + "  ".join(f"{str(v):>10}" for v in row))
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results",
                        help="Root folder containing seed subdirectories")
    parser.add_argument("--protocols", type=int, nargs="+", default=None,
                        help="Protocol numbers to include (e.g. --protocols 1 3). "
                             "Defaults to 1 2 3.")
    args = parser.parse_args()
    protocols = args.protocols if args.protocols is not None else [1, 2, 3]

    if not os.path.isdir(args.results_dir):
        print(f"[error] results_dir not found: {args.results_dir}")
        sys.exit(1)

    paths   = find_result_files(args.results_dir)
    if not paths:
        print(f"[error] no test_metrics.json files found under {args.results_dir}")
        sys.exit(1)
    print(f"Found {len(paths)} result file(s).")

    records = load_records(paths)
    groups  = group_records(records, protocols=set(protocols))
    agg     = {k: aggregate(v) for k, v in groups.items()}

    print_table(agg, protocols, PROTOCOL_TARGET)
    print_delta_table(agg, protocols)


if __name__ == "__main__":
    main()