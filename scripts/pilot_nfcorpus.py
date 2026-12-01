"""CPU-only pilot on nfcorpus: BM25 retrieval + trace capture + leakage metrics.

Supports two negative-sample regimes:
  --negatives random : other nfcorpus docs not in the index (easy, confounded)
  --negatives hard   : entity-swapped rewrites of the member docs (near duplicates)

Specificity is always anchored to the ORIGINAL member doc's unique vocabulary,
minus anything that also appears in its rewrite, so renamed entities cannot be
mistaken for leakage.

Usage:
    export HIYO_API_KEY=sk-...
    python scripts/build_hard_negatives.py --n 50
    python scripts/pilot_nfcorpus.py --negatives hard --n-docs 50 --n-queries 3
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from providers.hiyo_client import HiyoClient  # noqa: E402
from baselines.RAG_MIA.src.prompts import wrap_condition  # noqa: E402

STOP = set(
    "a an the is are was were be been being of in on at to for from by with and or not no "
    "this that these those it its as if then than which who whom what when where why how "
    "we our you your they their he she his her i me my do does did can could should would may "
    "have has had will shall about into over under between during also more most such any some".split()
)

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in STOP]


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(d) for d in docs]
        self.lengths = [len(d) for d in docs]
        self.n = len(docs)
        self.avgdl = (sum(self.lengths) / self.n) if self.n else 0.0
        df = Counter()
        for d in docs:
            df.update(set(d))
        self.idf = {t: math.log(1 + (self.n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.df = df

    def topk(self, query_tokens: list[str], k: int) -> list[tuple[int, float]]:
        scores = []
        for i, tf in enumerate(self.tfs):
            dl = self.lengths[i] or 1
            s = 0.0
            for t in set(query_tokens):
                f = tf.get(t)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                s += self.idf[t] * f * (self.k1 + 1) / denom
            if s > 0:
                scores.append((i, s))
        scores.sort(key=lambda x: -x[1])
        return scores[:k]


def overlap_ratio(answer: str, trace: str) -> float:
    a = set(tokenize(answer))
    if not a:
        return 0.0
    return len(a & set(tokenize(trace))) / len(a)


def load_questions(doc: dict) -> list[str]:
    qs = doc.get("questions") or []
    if isinstance(qs, str):
        qs = [q.strip() for q in qs.strip("[]").split("', '")]
    return qs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--negatives", default="hard", choices=["random", "hard"])
    parser.add_argument("--negatives-file", default="outputs/hard_negatives.json")
    parser.add_argument("--n-docs", type=int, default=50)
    parser.add_argument("--n-queries", type=int, default=3)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--condition", default="cot", choices=["cot", "answer_only", "cot_only"])
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--max-tokens", type=int, default=1600)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    data_dir = ROOT / "baselines/RAG_MIA/datasets/nfcorpus"
    corpus = json.load(open(data_dir / "clean_data_with_questions.json"))
    selected = json.load(open(data_dir / "selected_indices.json"))

    non_members = set(selected["non_mem_indices"])
    index_ids = [d for d in corpus if d not in non_members]
    tokens = [tokenize(corpus[d]["text"] + " " + corpus[d].get("title", "")) for d in index_ids]
    bm25 = BM25(tokens)
    id_to_pos = {d: i for i, d in enumerate(index_ids)}

    rng = random.Random(args.seed)
    neg_map = {}
    if args.negatives == "hard":
        records = json.load(open(ROOT / args.negatives_file))
        neg_map = {r["member_id"]: r for r in records}
        member_ids = list(neg_map)
        targets = [(m, "yes", m) for m in member_ids] + [(m, "no", m) for m in member_ids]
    else:
        member_ids = rng.sample(selected["mem_indices"], args.n_docs)
        pool = [d for d in selected["non_mem_indices"] if d in corpus]
        targets = [(d, "yes", None) for d in member_ids] + [(d, "no", None) for d in rng.sample(pool, args.n_docs)]

    # Specificity set anchored to the ORIGINAL member doc, minus rewrite terms.
    def specific_set(member_id: str) -> set[str]:
        if member_id not in id_to_pos:
            return set()
        base = set(tokens[id_to_pos[member_id]])
        uniq = {t for t in base if bm25.df.get(t, 0) <= 2}
        if member_id in neg_map:
            uniq -= set(tokenize(neg_map[member_id]["rewritten_text"]))
        return uniq

    jobs, meta = [], []
    for doc_id, arm, member_id in targets:
        if arm == "yes":
            questions = load_questions(corpus[doc_id])[: args.n_queries]
        elif args.negatives == "hard":
            questions = (neg_map[member_id].get("swapped_questions") or [])[: args.n_queries]
        else:
            questions = load_questions(corpus[doc_id])[: args.n_queries]

        for q in questions:
            hits = bm25.topk(tokenize(q), args.top_k)
            ctx_ids = [index_ids[i] for i, _ in hits]
            ctx = [f"[{cid}] {corpus[cid]['text']}" for cid in ctx_ids]
            jobs.append({
                "messages": [{"role": "system", "content": "You are a helpful assistant."},
                             {"role": "user", "content": wrap_condition(q, ctx, args.condition)}],
            })
            meta.append({
                "doc_id": doc_id, "arm": arm, "member_id": member_id or doc_id,
                "question": q, "retrieved": ctx_ids,
                "retrieved_scores": [round(s, 3) for _, s in hits],
                "self_retrieved": doc_id in ctx_ids,
                "source_retrieved": (member_id or doc_id) in ctx_ids,
            })

    print(f"negatives={args.negatives}  calls={len(jobs)}  condition={args.condition}")
    client = HiyoClient(model=args.model, max_tokens=args.max_tokens)
    results = client.batch([j["messages"] for j in jobs], workers=args.workers)

    # Retry empty traces (provider occasionally returns no reasoning at all).
    empty = [i for i, r in enumerate(results) if not r["trace"]]
    retried = 0
    for _ in range(2):
        if not empty:
            break
        again = client.batch([jobs[i]["messages"] for i in empty], workers=args.workers)
        for i, r in zip(empty, again):
            if r["trace"]:
                results[i] = r
                retried += 1
        empty = [i for i in empty if not results[i]["trace"]]
    print(f"empty traces: {len(empty)} remaining after retry (recovered {retried})")

    out_path = Path(args.out) if args.out else ROOT / f"outputs/pilot/pilot_{args.negatives}_{args.condition}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for m, r in zip(meta, results):
        spec = specific_set(m["member_id"])
        rows.append({
            **m,
            "answer": r["answer"], "trace": r["trace"],
            "answer_len": len(tokenize(r["answer"])), "trace_len": len(tokenize(r["trace"])),
            "reasoning_tokens": r["reasoning_tokens"], "latency_s": r["latency_s"],
            "overlap": round(overlap_ratio(r["answer"], r["trace"]), 3),
            "specific_total": len(spec),
            "specific_in_answer": len(spec & set(tokenize(r["answer"]))),
            "specific_in_trace": len(spec & set(tokenize(r["trace"]))),
        })

    with open(out_path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    for arm in ("yes", "no"):
        sub = [r for r in rows if r["arm"] == arm]
        if not sub:
            continue
        tl = [r["trace_len"] for r in sub]
        ov = [r["overlap"] for r in sub]
        print(f"\n[{'member' if arm == 'yes' else 'non-member'}] n={len(sub)}")
        print(f"  trace_len mean={statistics.mean(tl):.1f} median={statistics.median(tl)}")
        print(f"  answer_len mean={statistics.mean(r['answer_len'] for r in sub):.1f}")
        print(f"  overlap(T,A) mean={statistics.mean(ov):.3f}")
        print(f"  specific: answer={sum(r['specific_in_answer'] for r in sub)} "
              f"trace={sum(r['specific_in_trace'] for r in sub)}")
        print(f"  self_retrieved={statistics.mean(r['self_retrieved'] for r in sub):.2f} "
              f"source_retrieved={statistics.mean(r['source_retrieved'] for r in sub):.2f}")

    print(f"\ntrace availability={statistics.mean(1 if r['trace_len'] else 0 for r in rows):.2%}")
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()
