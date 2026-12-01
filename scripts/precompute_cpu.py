"""CPU-only precomputation of anonymized retrieval contexts and near-neighbor diagnostics.

Saves lightweight base query caches (`outputs/cpu_cache/base_<dataset>_<split>.jsonl`)
so Colab GPU runtimes skip BM25 pairing/retrieval and jump straight to vLLM generation.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prepare import format_anonymized_contexts, load_dataset_splits, load_questions  # noqa: E402


def build_cache(dataset: str, split: str, n_docs_per_arm: int, n_queries: int, top_k: int) -> Path:
    bundle = load_dataset_splits(dataset, pair_near_neighbors=True)
    corpus = bundle["corpus"]
    retriever = bundle["retriever"]
    sp = bundle["splits"][split]

    mem_ids = sp["mem"][:n_docs_per_arm]
    non_ids = sp["non_mem"][:n_docs_per_arm]
    mem_set = set(sp["mem"])

    out_dir = ROOT / "outputs" / "cpu_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"base_{dataset}_{split}_n{n_docs_per_arm}.jsonl"

    rows = []
    mem_self_hits, non_twin_hits, non_any_mem_hits = [], [], []
    for pair_idx, (m_id, nm_id) in enumerate(zip(mem_ids, non_ids)):
        for doc_id, arm, twin_id in ((m_id, "yes", nm_id), (nm_id, "no", m_id)):
            qs = load_questions(corpus[doc_id])[:n_queries]
            for q_idx, q in enumerate(qs):
                hits = retriever.topk(q, k=top_k)
                ctx_ids = [h[0] for h in hits]
                ctx_str = format_anonymized_contexts(ctx_ids, corpus)
                self_ret = doc_id in ctx_ids
                twin_col = twin_id in ctx_ids
                if arm == "yes":
                    mem_self_hits.append(1 if self_ret else 0)
                else:
                    non_twin_hits.append(1 if twin_col else 0)
                    non_any_mem_hits.append(1 if any(c in mem_set for c in ctx_ids) else 0)
                rows.append({
                    "pair_idx": pair_idx,
                    "doc_id": doc_id,
                    "twin_id": twin_id,
                    "arm": arm,
                    "q_idx": q_idx,
                    "question": q,
                    "retrieved": ctx_ids,
                    "retrieved_scores": [h[1] for h in hits],
                    "self_retrieved": self_ret,
                    "twin_collision": twin_col,
                    "contexts_str": ctx_str,
                })

    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"saved {out_path.relative_to(ROOT)} | rows={len(rows)} "
        f"mem_self_ret={statistics.mean(mem_self_hits):.3f} "
        f"non_twin_col={statistics.mean(non_twin_hits):.3f} "
        f"non_any_mem={statistics.mean(non_any_mem_hits):.3f}"
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["nfcorpus", "trec-covid"])
    parser.add_argument("--splits", nargs="+", default=["val"])
    parser.add_argument("--n-docs", type=int, default=50)
    parser.add_argument("--n-queries", type=int, default=3)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    for ds in args.datasets:
        for sp in args.splits:
            build_cache(ds, sp, args.n_docs, args.n_queries, args.top_k)


if __name__ == "__main__":
    main()
