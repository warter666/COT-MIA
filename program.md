# COT-MIA Autoresearch Protocol (`program.md`)

> Adapted from Karpathy's `autoresearch` loop (`program.md` + immutable `prepare.py` + mutable `experiment.py` + `results.tsv`).
> Thesis: **When Answers Stay Silent: Reasoning Traces Leak Retrieval-Corpus Membership Beyond Information Volume.**

---

## 1. Setup (Run Once per Research Branch)

1. Initialize a git repository if not yet initialized (`git init`), and create a dedicated branch:
   ```bash
   git checkout -b autoresearch/cot-mia-v1
   ```
2. Read the frozen thesis and dataset contracts:
   - `literature_tree.md` (literature positioning & non-claims)
   - `prepare.py` (immutable data split, anonymized `[Doc i]` prompt builder, and evaluation harness)
   - `experiment.py` (the ONLY mutable experiment file)
3. Verify `prepare.py` passes self-check on the local dataset (`python3 prepare.py --check`) and confirm `results.tsv` has its header row.
4. Never modify files in `datasets/` or `prepare.py`.

---

## 2. Hard Scientific & Anti-Shortcut Rules (NON-NEGOTIABLE)

1. **No Doc-ID Leakage**: Retrieved contexts MUST be labeled `[Doc 1]`, `[Doc 2]`, `[Doc 3]`, never `[MED-1842]`.
2. **No Retrieval-Feature Shortcuts**: Attackers/scorers in `experiment.py` MUST ONLY read `(question, answer, trace, candidate_doc_text)` and derived text features. NEVER feed `retrieved`, `retrieved_scores`, `self_retrieved`, `source_retrieved`, or corpus indices into any feature or classifier.
3. **Val/Test Separation**: During the autonomous loop, iterate ONLY on `--split val`. Only touch `--split test` once after freezing the final paper configuration.
4. **Separate Retrieval vs. Channel Effects**: Always report `self_retrieved` / `near_neighbor_collision` rates in diagnostics, and evaluate H1 vs H2 via length-residualized metrics (`len_res_auc`).
5. **Answer-Silent Regimes First**: Every proposed trace feature or attack MUST be evaluated on:
   - Standard CoT (`cot`)
   - Answer-Silent (`answer_silent_strict` / `answer_silent_redacted`)
   - Answer-Free Residual (`trace_minus_answer`)
6. **Honest Reporting**: If `len_res_auc <= 0.52` on real near-neighbors and raw CoT, H2 wins over H1 — record honestly and do not tune thresholds on `test` to manufacture H1.

---

## 3. The Autoresearch Iteration Loop

Once setup is verified, run the following loop autonomously:

1. **Inspect** `results.tsv` and the current `experiment.py`. Formulate ONE crisp hypothesis (e.g., testing `TraceMIA`-style hedging/remembering lexical ratios vs. claim-level NLI attribution, or testing answer-residual filtering).
2. **Edit** ONLY `experiment.py`. Keep functions small, deterministic, and dependency-light.
3. **Commit** the candidate change before running:
   ```bash
   git add experiment.py && git commit -m "exp: <short hypothesis>"
   ```
4. **Run** within the fixed compute/time budget (target `< 5 min` on CPU for cached scoring, or fixed sample count on Colab GPU):
   ```bash
   python3 experiment.py --input <cached_jsonl> --split val > run.log 2>&1
   ```
5. **Parse** the standardized summary block from `run.log`:
   - `doc_tpr_5fpr` (primary metric, higher is better)
   - `doc_auc`
   - `delta_tpr_over_answer` (gain over answer-only baseline on the same split)
   - `len_res_auc` (AUC after regressing out `log(1 + trace_len)` and `log(1 + answer_len)`)
6. **Keep or Discard**:
   - **KEEP** if `doc_tpr_5fpr` or `len_res_auc` improves cleanly on `val` without violating Section 2 rules (and added complexity is justified). Append row to `results.tsv` with `status=keep`.
   - **DISCARD** if metric degrades, shows no meaningful gain (`< 0.005`), or relies on a volume/length artifact. Append row to `results.tsv` with `status=discard`, then run:
     ```bash
     git reset --hard HEAD~1
     ```
   - **CRASH**: inspect traceback (`tail -n 50 run.log`). Fix trivial bug in 1 retry; otherwise log `status=crash` and `git reset --hard HEAD~1`.
7. **Never stop to ask permission** between iterations until the stop budget or target milestone is reached.

---

## 4. `results.tsv` Schema

Tab-separated columns:
`commit	split	regime	scorer	doc_tpr_5fpr	doc_auc	delta_tpr_vs_ans	len_res_auc	status	description`
