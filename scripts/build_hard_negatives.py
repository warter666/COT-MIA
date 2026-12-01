"""Build hard negatives: rewrite member docs, swapping only unique entities/values.

Key design choices (2026-11-28):
  - Two-call design: Call 1 rewrites passage; Call 2 lists replacements.
  - Call 1 is wrapped as RAG-style QA ("Answer the query using contexts") because
    the hiyo relay 400s raw "rewrite" prompts but allows rewrites framed as QA.
  - ASCII-only passages (non-ASCII like beta/em-dash triggers 400).
  - Passages truncated to 200 words; max_tokens=4096 (budget: ~2500 reasoning + ~200 answer).
  - Output JSON still has the exact fields pilot_nfcorpus.py consumes: member_id,
    original_text, rewritten_text, replacements, jaccard, len_ratio,
    original_questions, swapped_questions.

Usage:
    export HIYO_API_KEY=sk-...
    python scripts/build_hard_negatives.py --n 50 --workers 3
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from providers.hiyo_client import HiyoClient  # noqa: E402
from scripts.pilot_nfcorpus import tokenize  # noqa: E402

MAX_TOKENS = 4096
PASSAGE_WORDS = 80

# Framed as a RAG QA call -- same framing as pilot COT_PROMPT (no literal braces
# in any template text). Verified 2026-11-29: standalone paraphrase fills all of
# max_tokens with reasoning (c_tok=0); this RAG-style framing produces both
# trace and answer content (latency ~5.5s, ans_w=79, r_tok=738, c_tok=834).
REWRITE_SYSTEM_MSG = "You are a helpful assistant. Answer the query using only the provided contexts. Be concise and grounded in the contexts."
REWRITE_USER_TEMPLATE = (
    "Contexts: "
    "{passage}"
    "\n\n"
    "Query: Rewrite this passage to describe a DIFFERENT but strictly same-domain "
    "artifact. Replace every named entity with another plausible name. Replace every "
    "number or value with another plausible value. Keep every other sentence as close "
    "to the original as possible. Keep length within 10 percent."
)

REPLACEMENTS_SYSTEM_MSG = "You are a helpful assistant."
REPLACEMENTS_USER_TEMPLATE = (
    "Contexts:\n"
    "ORIGINAL: {original}\n"
    "REWRITTEN: {rewritten}\n\n"
    "Query: List every named entity, number, or value that was changed between the two "
    "passages. Format: one pair per line, old_value pipe new_value. Only include items "
    "that actually differ. If none, return NONE on one line."
)


def ascii_only(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def jaccard(a: str, b: str) -> float:
    sa, sb = set(tokenize(a)), set(tokenize(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def parse_replacements(raw: str) -> list[list[str]]:
    if not raw or raw.strip().upper() == "NONE":
        return []
    reps: list[list[str]] = []
    for line in raw.strip().splitlines():
        line = line.strip()
        if not line or "|" not in line:
            continue
        left, right = line.split("|", 1)
        left, right = left.strip(), right.strip()
        if left and right and left != right:
            reps.append([left, right])
    return reps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument("--min-jaccard", type=float, default=0.80)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", default="outputs/hard_negatives.json")
    args = parser.parse_args()

    data_dir = ROOT / "baselines" / "RAG_MIA" / "datasets" / "nfcorpus"
    corpus = json.load(open(data_dir / "clean_data_with_questions.json"))
    selected = json.load(open(data_dir / "selected_indices.json"))
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)

    members = random.Random(args.seed).sample(selected["mem_indices"], args.n)
    done: dict[str, dict] = {}
    if out.exists():
        done = {r["member_id"]: r for r in json.load(open(out))}
    todo = [m for m in members if m not in done]
    print(f"targets={len(members)} cached={len(done)} todo={len(todo)}")

    client = HiyoClient(model=args.model, max_tokens=MAX_TOKENS)

    def call(system: str, user: str, mtok: int = MAX_TOKENS) -> str:
        return client.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=mtok,
        )["answer"].strip()

    def build(doc_id: str) -> tuple[str, dict | None]:
        try:
            doc = corpus[doc_id]
            raw_text = doc.get("text", "")
            passage = ascii_only(" ".join(raw_text.split()[:PASSAGE_WORDS]))
            qs = doc.get("questions")
            if isinstance(qs, str):
                qs = [q.strip() for q in qs.strip("[]").split("', '")]

            # Call 1: rewrite as RAG QA query.
            rewrite_prompt = REWRITE_USER_TEMPLATE.format(passage=passage)
            rewritten = call(REWRITE_SYSTEM_MSG, rewrite_prompt)
            if not rewritten or len(rewritten) < 20:
                print(f"  {doc_id}: rewrite too short ({len(rewritten)})", flush=True)
                return doc_id, None

            # Call 2: list replacements.
            replacements_prompt = REPLACEMENTS_USER_TEMPLATE.format(
                original=passage, rewritten=rewritten
            )
            reps_raw = call(REPLACEMENTS_SYSTEM_MSG, replacements_prompt, mtok=800)
            reps = parse_replacements(reps_raw)

            sim = jaccard(passage, rewritten)
            ratio = len(rewritten.split()) / max(len(passage.split()), 1)
            if sim < args.min_jaccard or not (0.85 <= ratio <= 1.15) or len(reps) < 2:
                print(f"  {doc_id}: fail filter sim={sim:.3f} ratio={ratio:.3f} n_reps={len(reps)}", flush=True)
                return doc_id, None

            swapped = []
            for q in qs or []:
                q2 = ascii_only(q)
                for old, new in reps:
                    if old and old in q2:
                        q2 = q2.replace(old, new)
                swapped.append(q2)

            print(f"  {doc_id}: OK sim={sim:.3f} reps={len(reps)}", flush=True)
            return doc_id, {
                "member_id": doc_id,
                "original_text": passage,
                "rewritten_text": rewritten,
                "replacements": reps,
                "jaccard": round(sim, 3),
                "len_ratio": round(ratio, 3),
                "original_questions": qs,
                "swapped_questions": swapped,
            }
        except Exception as exc:
            print(f"  {doc_id}: ERROR {type(exc).__name__}: {exc}", flush=True)
            return doc_id, None

        swapped = []
        for q in qs or []:
            q2 = ascii_only(q)
            for old, new in reps:
                if old and old in q2:
                    q2 = q2.replace(old, new)
            swapped.append(q2)

        return doc_id, {
            "member_id": doc_id,
            "original_text": passage,
            "rewritten_text": rewritten,
            "replacements": reps,
            "jaccard": round(sim, 3),
            "len_ratio": round(ratio, 3),
            "original_questions": qs,
            "swapped_questions": swapped,
        }

    for round_idx in range(3):
        if not todo:
            break
        print(f"round {round_idx + 1}: running {len(todo)} docs...", flush=True)
        outs: list[tuple[str, dict | None]] = []
        for i, doc_id in enumerate(todo):
            print(f"  [{i+1}/{len(todo)}] {doc_id}", flush=True)
            outs.append(build(doc_id))
        still: list[str] = []
        for doc_id, rec in outs:
            if rec is None:
                still.append(doc_id)
            else:
                done[doc_id] = rec
        todo = still
        json.dump(list(done.values()), open(out, "w"), ensure_ascii=False, indent=2)
        print(f"round {round_idx + 1}: kept={len(done)} still_failing={len(todo)}", flush=True)

    recs = [done[m] for m in members if m in done]
    json.dump(recs, open(out, "w"), ensure_ascii=False, indent=2)
    print(f"\nkept={len(recs)}/{len(members)} -> {out}")
    if recs:
        print(f"  jaccard mean={sum(r['jaccard'] for r in recs) / len(recs):.3f} "
              f"min={min(r['jaccard'] for r in recs):.3f} "
              f"max={max(r['jaccard'] for r in recs):.3f}")
        print(f"  len_ratio mean={sum(r['len_ratio'] for r in recs) / len(recs):.3f}")
        print(f"  replacements mean={sum(len(r['replacements']) for r in recs) / len(recs):.1f}")


if __name__ == "__main__":
    main()
