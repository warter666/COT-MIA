"""Mutable experiment module for COT-MIA (analogous to Karpathy's `train.py`).

ONLY THIS FILE should be edited during autoresearch iterations.
Rules (enforced by `program.md`):
  - Never import or alter `prepare.py` internals or read `retrieved` / `doc_id` as attack features.
  - All scorers operate strictly on `(question, answer, trace, candidate_doc_text)`.
  - Report standardized metrics on `--split val` for `results.tsv` logging.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

from prepare import (
    ROOT,
    assign_doc_split,
    evaluate_mia,
    load_dataset_splits,
    normalize_record,
    redact_answer_entities,
    tokenize,
)

# Lexical cues inspired by TraceMIA (EMNLP 2026): remember-like vs guessing-like phrasing.
REMEMBER_CUES = frozenset(
    "explicitly states directly confirms specifies clearly notes mentions reports "
    "according precisely shows demonstrates".split()
)
GUESS_CUES = frozenset(
    "unclear ambiguous maybe perhaps might could possibly infer assume cannot "
    "insufficient missing unrelated verify unsure seems".split()
)


def _overlap(a: set[str], b: set[str]) -> float:
    return (len(a & b) / len(a)) if a else 0.0


def score_answer_overlap(rec: dict, doc_text: str) -> float:
    """Answer-side baseline: fraction of candidate doc content words echoed in answer."""
    doc_toks = set(tokenize(doc_text))
    ans_toks = set(tokenize(rec["answer"]))
    return len(doc_toks & ans_toks) / max(len(doc_toks), 1)


def score_length_h2(rec: dict, _doc_text: str) -> float:
    """Pure H2 volume baseline: negative trace length (pilot showed non-members hedge longer)."""
    return -float(rec["trace_len"])


def score_tracemia_lexical(rec: dict, _doc_text: str) -> float:
    """TraceMIA-style lexical dichotomy: remember-like minus guessing-like cue density."""
    words = [w.strip(".,:;!?()[]{}\"'").lower() for w in rec["trace"].split()]
    if not words:
        return 0.0
    rem = sum(1 for w in words if w in REMEMBER_CUES)
    gue = sum(1 for w in words if w in GUESS_CUES)
    return (rem - gue) / len(words)


def score_trace_residual_h1(rec: dict, doc_text: str) -> float:
    """H1 answer-free trace attribution: candidate doc tokens in trace but NOT in answer."""
    doc_toks = set(tokenize(doc_text))
    ans_toks = set(tokenize(rec["answer"]))
    trace_toks = set(tokenize(rec["trace"]))
    residual_trace = trace_toks - ans_toks
    return len(doc_toks & residual_trace) / max(len(doc_toks), 1)


def score_combined_answer_free(rec: dict, doc_text: str) -> float:
    """Combine H1 answer-free attribution with TraceMIA lexical certainty cues."""
    return 0.8 * score_trace_residual_h1(rec, doc_text) + 0.2 * score_tracemia_lexical(rec, doc_text)


SCORERS: dict[str, Callable[[dict, str], float]] = {
    "answer_baseline": score_answer_overlap,
    "length_h2": score_length_h2,
    "tracemia_lexical": score_tracemia_lexical,
    "trace_residual_h1": score_trace_residual_h1,
    "combined_answer_free": score_combined_answer_free,
}


def apply_regime(rows: list[dict], corpus: dict[str, dict], regime: str) -> list[dict]:
    """Simulate Answer-Silent regimes on cached traces when evaluating output-side redaction."""
    if regime == "raw":
        return rows
    if regime == "answer_redacted":
        out = []
        for r in rows:
            cand = corpus.get(r["doc_id"], {}).get("text", "")
            out.append({**r, "answer": redact_answer_entities(r["answer"], cand)})
        return out
    raise ValueError(f"Unknown regime {regime!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run COT-MIA evaluation experiment.")
    parser.add_argument("--input", default="outputs/pilot/pilot_cot_300.jsonl")
    parser.add_argument("--dataset", default="nfcorpus", choices=["nfcorpus", "trec-covid"])
    parser.add_argument("--split", default="val", choices=["val", "test", "all"])
    parser.add_argument("--regime", default="raw", choices=["raw", "answer_redacted"])
    parser.add_argument("--condition", default="all", help="Filter by row['condition'] if present (e.g. cot, answer_silent_strict).")
    parser.add_argument("--scorer", default="all")
    parser.add_argument("--agg", default="mean", choices=["mean", "max"])
    args = parser.parse_args()

    bundle = load_dataset_splits(args.dataset, pair_near_neighbors=False)
    corpus = bundle["corpus"]

    raw_rows = [normalize_record(json.loads(line)) for line in open(ROOT / args.input)]
    if args.condition != "all":
        raw_rows = [r for r in raw_rows if r.get("condition") == args.condition]
    rows = raw_rows if args.condition == "answer_only" else [r for r in raw_rows if r["trace_len"] > 0]
    if args.split != "all":
        rows = [r for r in rows if assign_doc_split(r["doc_id"]) == args.split]
    rows = apply_regime(rows, corpus, args.regime)

    if not rows:
        raise SystemExit(f"No matching rows (condition={args.condition}, split={args.split}).")

    ans_scores = [score_answer_overlap(r, corpus.get(r["doc_id"], {}).get("text", "")) for r in rows]
    ans_metrics = evaluate_mia(rows, ans_scores, agg=args.agg)

    names = list(SCORERS) if args.scorer == "all" else [args.scorer]
    print(f"input={args.input} condition={args.condition} split={args.split} regime={args.regime} rows={len(rows)}")
    print(f"{'scorer':22} {'doc_tpr@5':>9} {'doc_auc':>8} {'ci_95':>17} {'dTPR_ans':>9} {'len_res_auc':>11}")
    for name in names:
        fn = SCORERS[name]
        sc = [fn(r, corpus.get(r["doc_id"], {}).get("text", "")) for r in rows]
        m = evaluate_mia(rows, sc, agg=args.agg)
        dtpr = m["doc_tpr_5fpr"] - ans_metrics["doc_tpr_5fpr"]
        ci = f"[{m['doc_auc_ci_lo']:.3f},{m['doc_auc_ci_hi']:.3f}]"
        print(
            f"{name:22} {m['doc_tpr_5fpr']:>9.4f} {m['doc_auc']:>8.4f} "
            f"{ci:>17} {dtpr:>+9.4f} {m['len_res_auc']:>11.4f}"
        )


if __name__ == "__main__":
    main()
