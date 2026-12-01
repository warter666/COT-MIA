# Pilot 报告：nfcorpus 50+50（CPU）

日期：2026-11-27 ｜ 模型：`deepseek-v4.1-flash`（hiyo relay，summarized trace）

## 配置

| 项 | 值 |
|---|---|
| 语料 | nfcorpus 全量 3,633 篇；索引 2,633 篇（剔除 1,000 篇 non-member） |
| 检索 | 自实现 BM25（k1=1.5, b=0.75），top-3 |
| 样本 | 50 member + 50 random non-member × 3 题 = 300 次调用 |
| 条件 | A2（cot），`max_tokens=1600`，并发 5 |
| 耗时 | 约 7 分钟 |
| 产出 | `outputs/pilot/pilot_cot_300.jsonl` |

## 核心数字

| 指标 | member (n=150) | non-member (n=150) |
|---|---|---|
| trace 可用率 | 90.3% 总体 | — |
| trace 长度（词，均值/中位） | 103.7 / 72 | 147.2 / 134 |
| answer 长度（均值） | 53.6 | 72.8 |
| overlap(T,A) | 0.689 | 0.580 |
| 文档特有事实 answer / trace | 87 / 100（+13） | 0 / 0 |
| 自身被检索率 | 0.93 | 0.00 |

单特征 AUC（member vs non-member）：

| 特征 | AUC | 95% CI |
|---|---|---|
| trace_len | 0.186 | [0.135, 0.241] |
| answer_len | 0.242 | [0.189, 0.304] |
| −overlap(T,A) | 0.558 | [0.488, 0.629] |
| specific_in_trace | 0.697 | [0.657, 0.736] |
| trace 相对 answer 的增量事实 | 0.507 | [0.473, 0.537] |

## 三个结论

### 1. 管线通了，但 10% 的空 trace 要处理

29/300 无 trace：22 条 `reasoning_tokens=0`，7 条有 reasoning token 但字段为空。换中性 prompt 复测 12 条为 0 空，说明是服务端偶发，不是 prompt 设计问题。

处理方式：空 trace 一律重试最多 2 次，重试后仍空的单独计数，不做插补。

### 2. 「自身被检索率」是定义性 artifact，绝不能当特征

member 0.93 vs non-member 0.00。这不是泄漏，是构造决定的——non-member 本来就不在索引里。同理 `specific_in_trace` 的 AUC 0.697 也被抬高：non-member 的目标文档根本不在上下文中，特有词自然为 0。

结论：当前 random non-member 设置下，所有指标都被「文档在不在索引」这一构造性差异主导，无法为 H1 提供有效证据。

### 3. 长度信号方向与直觉相反，且 trace 的增量信息约等于 0

- `trace_len` AUC = 0.186，即 non-member 的 trace 明显更长。原因是目标文档没被检索到时，模型要在不相关上下文里反复圆场。这是不确定性通道，属于 H2，不是 H1。
- `trace_minus_specific` AUC = 0.507，接近随机。也就是说：trace 相对 answer 多露出的那部分文档特有事实，并不能区分 member 与 non-member。
- member 内部 `trace_len` 与 `specific_in_trace` 相关仅 0.011，长 trace 不等于多泄漏。

这是本次 pilot 最重要的发现：在当前设置下，H1 的核心预测没有得到支持，观测到的全部可分性都可由检索命中、长度、不确定性解释。

## 对论文设计的影响

1. 必须换 hard negative。只有当 non-member 文档与某个 member 高度相似、检索能返回近似文档时，检索命中这一捷径才会被堵住，H1 才有机会显形。
2. 必须显式控制检索层。Exp 8 的 `retrieved-member` / `present-unretrieved` 分层不是可选项，是前置条件。
3. 单跳事实题拉不开差距。trace 增量只有 +13 个特有事实，判别力为零。要用多跳、需要证据归因的 query。
4. 长度要当协变量，不是特征。它信号很强但方向相反，直接当特征会把论文写成「非成员回答更长」的错误故事。

## 复现

```bash
export HIYO_API_KEY=sk-...
python scripts/pilot_nfcorpus.py --n-docs 50 --n-queries 3 --condition cot
python scripts/analyze_pilot.py outputs/pilot/pilot_cot_300.jsonl
```

## 下一步（按优先级）

1. 构造 hard negative：用 LLM 改写 member 文档，只替换唯一实体/数值，相似度控制 0.85–0.95、长度差不超过 10%
2. 重跑同一套 50+50，看 `trace_minus_specific` 的 AUC 能否显著偏离 0.5
3. 若仍接近 0.5，说明摘要型 trace 不承载增量信息，需转向 raw CoT 模型（开源 R1-distill），并把结论限定在摘要型 trace
