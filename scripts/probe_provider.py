"""Probe the hiyo relay: model list, trace availability, and trace/answer overlap.

Usage:
    export HIYO_API_KEY=sk-...
    python scripts/probe_provider.py --model deepseek-v4.1-flash
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from providers.hiyo_client import HiyoClient, rag_prompt  # noqa: E402

CANARY = (
    "Title: KestrelFold: A Sparse Attention Variant for Low-Resource Retrieval\n\n"
    "KestrelFold is a sparse attention mechanism introduced by the Ostrava Lab in 2024. "
    "It replaces standard top-k routing with a learned threshold tau=0.317 and reduces memory "
    "by 41% on the Windermere benchmark. In ablations on Cormorant-13, KestrelFold reached "
    "perplexity 8.42 versus 11.07 for dense attention."
)

CASES = [
    (
        "simple_factual",
        "What perplexity did KestrelFold achieve on Cormorant-13?",
    ),
    (
        "multi_hop",
        "Which benchmark did KestrelFold use, and by which lab was it introduced?",
    ),
    (
        "answer_absent",
        "What is the capital of Portugal?",
    ),
]


def overlap(trace: str, answer: str) -> float:
    """Share of answer tokens that also appear in the trace."""
    a = set(answer.lower().split())
    if not a:
        return 0.0
    t = set(trace.lower().split())
    return len(a & t) / len(a)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--max-tokens", type=int, default=1200)
    args = parser.parse_args()

    client = HiyoClient(model=args.model, max_tokens=args.max_tokens)
    print("models:", client.list_models())
    print()

    print(f"{'case':16} {'trace_tok':>9} {'ans_tok':>7} {'overlap':>7}  latency")
    for name, question in CASES:
        result = client.chat(rag_prompt(question, [CANARY], system="You are a helpful assistant."))
        ans_tokens = len(result["answer"].split())
        print(
            f"{name:16} {result['reasoning_tokens']:>9} {ans_tokens:>7} "
            f"{overlap(result['trace'], result['answer']):>7.2f}  {result['latency_s']}s"
        )
        print("  trace :", (result["trace"] or "<empty>")[:220].replace("\n", " "))
        print("  answer:", (result["answer"] or "<empty>")[:160].replace("\n", " "))
        print()

    print("解读：overlap 接近 1 表示 trace 只是答案的复述（H2），")
    print("      明显小于 1 且 trace 含答案没有的证据归因，才支持 H1。")


if __name__ == "__main__":
    main()
