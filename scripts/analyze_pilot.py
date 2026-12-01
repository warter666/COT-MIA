"""Score a pilot JSONL: AUC per feature + bootstrap CI.

Usage:
    python scripts/analyze_pilot.py outputs/pilot/pilot_cot_300.jsonl
"""
from __future__ import annotations

import json
import random
import statistics
import sys


def auc(scores: list[float], labels: list[int]) -> float:
    """Rank-based AUC with tie handling."""
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1

    pos = [r for r, l in zip(ranks, labels) if l == 1]
    neg = [r for r, l in zip(ranks, labels) if l == 0]
    if not pos or not neg:
        return float("nan")
    return (sum(pos) - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def bootstrap_ci(scores, labels, n=1000, seed=0):
    rng = random.Random(seed)
    idx = list(range(len(scores)))
    vals = []
    for _ in range(n):
        pick = [rng.choice(idx) for _ in idx]
        a = auc([scores[i] for i in pick], [labels[i] for i in pick])
        if a == a:
            vals.append(a)
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals))]


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else "outputs/pilot/pilot_cot_300.jsonl"
    rows = [json.loads(line) for line in open(path)]
    rows = [r for r in rows if r["trace_len"] > 0]  # traces only
    labels = [1 if r["mem"] == "yes" else 0 for r in rows]
    print(f"{path}  n={len(rows)}  members={sum(labels)}")

    features = {
        "trace_len": [r["trace_len"] for r in rows],
        "answer_len": [r["answer_len"] for r in rows],
        "-overlap(T,A)": [-r["overlap"] for r in rows],
        "specific_in_trace": [r["specific_in_trace"] for r in rows],
        "trace_minus_answer_len": [r["trace_len"] - r["answer_len"] for r in rows],
        "trace_minus_specific": [r["specific_in_trace"] - r["specific_in_answer"] for r in rows],
    }

    print(f"\n{'feature':26} {'AUC':>6} {'95% CI':>18}")
    for name, vals in features.items():
        a = auc(vals, labels)
        lo, hi = bootstrap_ci(vals, labels)
        print(f"{name:26} {a:>6.3f}   [{lo:.3f}, {hi:.3f}]")

    # The confound to call out: length alone already separates the classes.
    print("\n注意：trace_len / answer_len 的 AUC 若接近 1，说明当前 random non-member")
    print("      设置下，长度就能几乎完全分开两类 —— 这是 H2 混淆，必须换 hard negative。")

    mem = [r for r in rows if r["mem"] == "yes"]
    print(f"\nmember 内: trace_len vs specific_in_trace 相关 = "
          f"{statistics.correlation([r['trace_len'] for r in mem], [r['specific_in_trace'] for r in mem]):.3f}")
    print(f"member 内: trace-only gain 均值 = "
          f"{statistics.mean(r['specific_in_trace'] - r['specific_in_answer'] for r in mem):.2f}")


if __name__ == "__main__":
    main()
