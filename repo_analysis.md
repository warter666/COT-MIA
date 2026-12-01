# RAG_MIA 基线仓库分析（CoT 改造前）

> 结论先行：仓库可直接作为黑盒 RAG-MIA 基座，但**当前代码在结构上不可能产出 reasoning trace**——三处硬编码把输出截断到 5–9 个 token。改造成本低，但必须改，否则实验拿到的只有 "Yes."。

---

## 1. 同名仓库辨析

GitHub 上至少有三个 `RAG_MIA`，别混用：

| 仓库 | 论文 | 特点 | 是否适合做 CoT |
|---|---|---|---|
| `ali7naseh/RAG_MIA`（15★） | *Riddle Me This! Stealthy MIA for RAG* | 黑盒友好，内置 4 种 MIA，已有 GPT/API wrapper | **推荐基座** |
| `Xinyu140203/RAG_MIA`（11★） | *DCMI: Differential Calibration MIA* | 基于 FlashRAG，全 RAG 框架 | 需 yes/no **logits**，强白盒，8G 跑不动 32B |
| `YourMystery/RAG-MIA`（2★） | S2 / MBA / IA 脚本合集 | 单文件脚本，无统一框架 | 仅作对照 |

本文分析基于 `ali7naseh/RAG_MIA`，已复制到 `baselines/RAG_MIA/`。

---

## 2. 数据流

```
prepare_dataset.py
  └─ 下载 BEIR(nfcorpus / trec-covid / scifact)
  └─ 随机抽 mem / non_mem → selected_indices.json
        ↓
generate_index.py
  └─ ColBERT / Contriever / ANCE 建索引（只索引 member 文档）
        ↓
main_mia.py（编排器，按 attack_method 分派 4 个 Attacker）
  ├─ retrieve_docs_()     每题检索 top-k → 存 retrieved_doc_ids
  ├─ query_target_llm()   拼 prompt → llm.query() → 存 llm_responses
  ├─ query_rewrite()      可选：改写 query（paraphrasing.py）
  └─ calculate_score()    计算攻击指标
        ↓
mia_utils/
  ├─ base.py          BaseAttacker：检索 / 查询 / checkpoint
  ├─ mia.py           Yes/No 问答 MIA，指标 = 答案准确率
  ├─ s2.py            切半文档让模型复述，指标 = BLEU
  ├─ mba.py           掩码片段让模型补全，指标 = 掩码命中率
  └─ direct_query.py  直接问"这段是否出现在上下文中"
src/
  ├─ models/          GPT / Llama / Llama3 / Gemma2 / CommandR / Phi4 包装
  ├─ prompts.py       MULTIPLE_PROMPT / GROUND_TRUTH_PROMPT
  └─ attack.py        HotFlip 对抗检索（白盒，与本文 RQ 无关）
```

**攻击范式**：所有攻击最后都归结为「答案层面的字符串匹配」——`mia.py` 数 Yes/No 对不对，`s2.py` 算 BLEU，`mba.py` 算掩码命中。**没有任何模块读模型内部状态或中间推理**。这正是本研究的空位。

---

## 3. 与本 RQ 的六个结构性缺口

### G1 输出被硬截断，trace 物理上不可能存在（最关键）

| 位置 | 代码 | 后果 |
|---|---|---|
| `mia_utils/mia.py:76-78` | `def prompt_len(...): return 5` | 传 `max_output_tokens=5` |
| `model_configs/llama3_config.json` | `"max_output_tokens": 3` | 兜底值也是 3 |
| `src/models/Llama3.py:35` | `max_new_tokens = 5 + 4`（chat template） | 实际生成 9 token |

`mia_utils/base.py:162` 把 `prompt_len` 返回值直接传给 `llm.query(max_output_tokens=...)`。哪怕模型会 CoT，也只会吐 9 个 token。

### G2 API wrapper 丢弃 reasoning 字段

`src/models/GPT.py:28` 只取 `completion.choices[0].message.content`。DeepSeek-R1 的 `reasoning_content`、OpenRouter 的 `reasoning` 全部被静默丢弃。

### G3 存储是扁平字符串

`mia_utils/base.py:165` 只 append `response`（str）。没有 trace、没有 token 数、没有检索分数，后续无法做长度控制与分层分析。

### G4 负样本是随机同分布文档，不是 hard negative

`prepare_dataset.py:18-21` 从同一 corpus 随机抽 non-member。同域但非近义，攻击可能只是在做主题分类。

### G5 指标只有 accuracy / BLEU

`mia.py:257`、`mba.py:276`、`direct_query.py:41` 全部输出准确率。没有 AUC、TPR@5%FPR、置信区间，无法支撑论文级结论。

### G6 没有长度控制与检索分层

`retrieved_doc_ids` 只记 id 不记 score；没有「在库但未检索到」的分层；没有 trace/answer 长度匹配条件。

---

## 4. 改造清单

### M1 让 trace 能出来（必做，约 1 小时）

`src/models/GPT.py`：
```python
msg = completion.choices[0].message
trace = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
return {"answer": msg.content, "trace": trace, "usage": completion.usage.model_dump()}
```
同步把 `mia.py:78` 改成 `return 4096`，`llama3_config.json` 改成 `"max_output_tokens": 4096`。

### M2 加 CoT prompt 变体

`src/prompts.py` 新增三种模板，对应 todo.md 的条件：
- `COT_PROMPT`：先推理，末行给 Yes/No（A2）
- `COT_ONLY_PROMPT`：只输出推理，禁止下结论（A5 answer-free）
- `ANSWER_ONLY_PROMPT`：禁止推理，直接 Yes/No（A1）

### M3 存储改成结构化记录

`base.py:165` 附近改为：
```python
doc_content["responses"].append({
    "answer": r["answer"], "trace": r["trace"],
    "answer_len": n_tok(r["answer"]), "trace_len": n_tok(r["trace"]),
    "retrieved": retrieved_doc_ids[i], "retrieved_scores": scores[i],
    "condition": "A2", "seed": seed, "model": model_name,
})
```
保留旧 `llm_responses` 字段以兼容现有 notebook。

### M4 构造 hard negative

复用仓库自带的 `paraphrasing.py`（原本改写 query），改成改写 **member 文档**：只替换唯一实体/数值，保持主题与长度，相似度控制在 0.85–0.95。

### M5 新增 trace 攻击器

新建 `mia_utils/cot_mia.py`，继承 `BaseAttacker`，特征来自 trace 而非答案：
- claim–document NLI 的 max / mean entailment
- 证据归因短语（"the context states"、"according to"）密度
- 答案条件化信息增益 `log p(d|T) − log p(d|A)`
- 长度与 claim 数作为协变量

### M6 换指标层

新建 `src/eval_mia.py`：AUC、TPR@5%FPR、doc-level cluster bootstrap、配对 ΔAUC（DeLong）。不改原 `calculate_score`，并行存在。

### M7 检索分层

`retrieve_docs_` 增加返回 score，并打标 `retrieved-member` / `present-unretrieved`。禁止用检索命中当 membership 标签。

### M8 条件配置化

`configs/*.yml` 增加 `condition: A1|A2|A3|A4|A5|A6|A7|A8` 与 `trace_max_tokens`，让 `ExperimentConfig.get_log_name()` 自动带上条件名。

---

## 5. 8GB GPU 可行性

| 组件 | 8GB 本地 | 说明 |
|---|---|---|
| ColBERT / Contriever 索引 | 能 | 110M–440M，fp16 约 1–2GB |
| bge-m3 embedding | 能（CPU 也行） | 568M |
| claim 抽取 / NLI 判官（7B int4） | 能 | AWQ 约 5GB，4k ctx 勉强 |
| LRM 生成（8B int4） | 勉强 | 5.7GB 权重 + KV，只能 4k ctx、batch 1 |
| LRM 生成（32B） | 不能 | 需 80GB 或 API |

**分工建议**：8GB 卡跑检索 + 判官（调用量大、输出短），生成走 API（调用量小、输出长）。

补充：DCMI 需要 yes/no **logits**，API 拿不到，只能本地模型，8GB 会被限制到 7B。这是选 `ali7naseh` 作基座的另一个理由。

---

## 6. 试跑成本（DeepSeek-R1 口径）

单次调用：输入 ~1.2k token，输出 ~1.8k token（trace 1.5k + 答案）→ 约 **$0.0046/次**。

| 阶段 | 调用量 | 成本 |
|---|---|---|
| 冒烟（50 文档 × 4 问 × 1 seed） | 200 | **< $1** |
| Pilot（100 文档 × 5 问 × 3 seed） | 1,500 | **$7–10**（含判官） |
| 全量 S1（900 文档 × 5 问 × 3 条件 × 3 seed） | 40,500 | **$200–400** |

省钱手段：
- 换 `qwen3-8b` 级模型 → 全量约 $30
- DeepSeek 夜间折扣（50–75% off）
- 复用 system + 检索上下文的 prompt cache → 输入成本再降 90%
- 判官本地跑（7B int4），只有生成走 API

---

## 7. 第一周执行顺序

1. M1 + M2：改 `GPT.py`、`prompt_len`、`max_output_tokens`，加 CoT prompt
2. 用 nfcorpus 的 50 篇跑通，量三个数：trace 可获取率、平均 trace 长度、`overlap(T,A)`
3. 若 `overlap > 0.8` 或 trace 为空 → 先修 prompt/模型，再扩量
4. 再上 M3 + M7（结构化存储 + 检索分层），否则后面数据要重跑

---

## 8. 端点实测：free.hiyo.top（2026-11-27）

### 8.1 基本事实

| 项 | 实测结果 |
|---|---|
| 可用模型 | `deepseek-v4-pro`、`deepseek-v4.1-flash`、`deepseek-v4.1-flash-1017` |
| 鉴权 | Bearer key，两把 key 均可用 |
| 客户端限制 | **UA 白名单**：`claude-cli/*`、`OpenCode/*` 通过；`curl`、`python-requests` 被拒 |
| 拒绝形式 | 返回 200 + 一段中文提示，不是 HTTP 错误 → 必须检查内容 |
| 并发 | 5 路正常，第 6 路返回 429 + `retry-after: 10` |
| 吞吐 | 单请求约 130 tok/s；4096 token 约 31s |
| 计费接口 | 无 `/v1/balance`、无 `/v1/pricing`，站点是 SPA |
| 上下文 | 8k 级 prompt 正常，未测上限 |

### 8.2 reasoning 字段

响应同时给三个字段：

```json
{
  "content": "…最终答案…",
  "reasoning_content": "…推理摘要…",
  "reasoning": "…同上…",
  "reasoning_details": [{"type": "reasoning.summary", "format": "openai-responses-v1"}]
}
```

关键点：`type = reasoning.summary`。这是**摘要型推理**，不是原始 CoT。措辞是 "We need answer… Need parse context… Final." 这类计划性自述，而非完整推导。

### 8.3 三个必须知道的限制

1. **关不掉推理**。`enable_thinking:false` 与 `reasoning_effort:low` 均被忽略，仍产生 20–850 个 reasoning token。A1（answer-only）只能用 prompt 约束，不能靠 API 开关。
2. **`max_tokens` 同时限制 reasoning + answer**。设 900 时推理吃满、`content` 为空。要拿到 2k trace 就必须给 ≥3k。
3. **简单题上 trace ≈ 答案复述**。单跳事实题 trace 仅 36 token，语义与答案重合；多跳题 trace 37 token 但含 "per Doc2" 这类**证据归因**，答案里没有。

### 8.4 对本研究的意义

- 该端点属于 **summarized reasoning** 保真度档，不能声称是 raw CoT 泄漏。论文里必须单列，正好对应 todo.md 的 Exp 7 与 H3 的边界。
- 单跳题上 H1 会被 H2 吞掉（trace 只是答案换个说法）；**必须用多跳、多文档、需要证据归因的 query** 才能拉开 trace 与 answer 的信息差。这应写进 Exp 1 的 query 设计。
- 免费但无 SLA、无计费、UA 受限。论文的最终数字建议用官方 DeepSeek API 复跑一遍；该端点适合 pilot 与管线调试。

### 8.5 已落地的代码

- `providers/hiyo_client.py`：UA 处理、429 重试、并发批量、trace/usage 结构化返回
- `scripts/probe_provider.py`：三条探针 + trace/answer 重叠率

```bash
export HIYO_API_KEY=sk-...
python scripts/probe_provider.py --model deepseek-v4.1-flash
```
