# COT-MIA 实验配置 TODO（2026-11-28 v2）

> **论文标题**: Beyond Final Answers: Membership Information Leakage through Reasoning Traces in LRM-based RAG Systems  
> **核心 RQ**: 在 LRM-based RAG 中，reasoning trace 是否携带 final answer 不具备的、可用于 membership inference 的**独特**信息？  
> **H1 形式化**: `I(M; T | L_T) > I(M; A | L_A)` （控制长度后 trace 仍优于 answer）  
> **pilot 关键发现**: random non-member 下 `trace_minus_specific` AUC = **0.507**（随机），所有可分性来自检索命中 / 长度 / 不确定性。**必须换 hard negative**。  
> **relay 最终诊断（2026-11-29 凌晨）**: 在 fix PASSAGE_WORDS=80 + 删大括号 + 用 pilot COT_PROMPT framing 之后，relay 上三个模型（`deepseek-v4.1-flash` / `flash-1017` / `v4-pro`）在改写任务上**仍不稳定**：约 60% 情况下把全部 max_tokens 分给 reasoning（r_tok=1200，c_tok=1200，ans=0）。改写任务的 query 本质需要 factual 回答（"Answer the query using contexts"），不是 RAG QA。MED-1842 那条碰巧成功是 relay 随机性。**结论：relay 只能做 RAG QA 场景下的 pilot（pilot_cot_300.jsonl 是 OK 的），不能做 hard negative 改写——需要换官方 API**。

---

## 0. 现状快照

```
项目                 状态
-----------------------------------------------------------------------
机器                 16 核 / 15GB RAM / 无 GPU（NVML 禁用）
其他进程             run_e1.py 占 41 min+，GPU 忙 — 用 CPU 跑所有非生成环节
工作目录             /home/tbtb/labs/COT-MIA
语料                 baselines/RAG_MIA/datasets/nfcorpus/ — 3633 篇，member / non-member indices 各 1000
检索                 自实现 BM25（k1=1.5, b=0.75），top-3，OK
模型提供方           hiyo relay（https://free.hiyo.top/v1）
                     API keys: sk-3a24a6767a227cc8b94395c0e5ed87822ee3c5865601b42471d3bab617983555 (活 ✓)
                               sk-9772d4ca9970e5b5d4f110c8f42b7a3040598cccdf7d10030e1926647aad0bee (未试)
                     模型: deepseek-v4.1-flash / deepseek-v4.1-flash-1017 / deepseek-v4-pro
                     Trace: summarized reasoning（`reasoning_content`），非 raw CoT
                     并发: ≈5，第 6 次 429 + retry-after 10s
                     硬限制: prompt 含字面 {} → HTTP 400；passage > 100 words → 空返回
已跑 pilot           OK random non-member 50+50 x 3 query = 300 次，7 min
hard negatives       X 0 条 — relay 在改写任务上不稳定（全填 reasoning），需官方 API
管线代码             scripts/pilot_nfcorpus.py OK, scripts/analyze_pilot.py OK, providers/hiyo_client.py OK
embedding            未启用；当前 BM25
多跳 query           未实现；当前单跳事实题
```

**本机能跑**: 语料构建、BM25 索引、日志解析、统计与作图（≈管线 70%）  
**必须 API**: 生成（改写 / trace / answer），relay 免费但不稳定，可切换官方 DeepSeek API（$0.5-$2 总成本足够）

---

## 1. 阻塞修复（Day 0 — 30 分钟内搞定）

### 1.1 阻塞 — 需要官方 API 做 hard negative 改写

**relay 已穷尽**: 三个模型全部在改写任务上不稳定（~60% 全填 reasoning，ans=0）。

**两条出路**:

- [ ] **推荐**: 换官方 DeepSeek API（`https://api.deepseek.com`），约 $0.5-1 即可完成 50 条 hard negative 改写 + replacements
  - 注册: https://platform.deepseek.com 拿 API key（免费额度 $1.5 新用户）
  - relay_client.py 的接口兼容官方 API（OpenAI 格式），换 `base_url` 即可
  - 跑脚本: `python scripts/build_hard_negatives.py --api-key $DS_KEY`
- [ ] **备选**: 用本地开源模型（如 Qwen3-8B 量化）做改写，但 8G GPU 跑推理会很慢

### 1.3 MEDIUM — 中性 prompt（确认）

- [ ] `scripts/pilot_nfcorpus.py` 确认 A2（cot）条件的 prompt 不含 `"Reasoning:"` / `"Let's think step by step"` 诱导词
- [ ] 直接让模型原生暴露 reasoning channel，不额外引导

### 1.4 MEDIUM — 空 trace 自动重试（确认）

- [ ] 确认空 trace / `reasoning_tokens=0` → 最多重试 2 次，仍空的**计数**不插补

---

## 2. 威胁模型（冻结，改之前先改本节）

```
项目           决策                                  备注
---------------------------------------------------------------------------
Q7 攻击者先验  A（主）: 知道 candidate doc 全文      Claim-level NLI 的前提
               B（扩展）: 只知道标题+摘要+元数据
Q8 攻击设定    Semi-active（主）: 固定预算 B_q=3      模板、解码、seed 全部一致
               Passive: 下界基线（正常 query 分布）
               Active: 上界曲线 B_q in {1,3,5,10}
Trace 获取方   API summarized reasoning（主）          主实验；relay 仅给 summary 非 raw CoT
式（Q6）       Generated explanation（副）             独立报告；明确不说它等于真实 CoT
Non-member    Hard（主）: entity-swapped rewrites     相似度 cosine ∈ [0.85, 0.95]
               Random（副）: 其他 nfcorpus docs       下界基线
长度控制      Exp3 2x2 设计: trace/answer x matched   混合效应: member ~ condition + log(len)
               -short / matched-long                  + condition:log(len) + (1|doc) + (1|query)
检索侧        BM25（k1=1.5, b=0.75），top-3           可换 BGE-M3+FAISS 做相似度分桶
判别器         文档级分组 CV，cluster bootstrap       判官模型与生成模型不同 family
不声称         summarized trace = 真实内部 CoT        与 raw CoT 模型分开报告
               Generated explanation = 真实 CoT        明确标签 "Generated Reasoning Explanation Leakage"
```

---

## 3. 实验组清单（按 Go/No-Go 排序）

### Exp 0 — Pipeline Go/No-Go（Day 0，最关键）

- [ ] 用官方 API 产出 ≥ 50 条 hard negatives，Jaccard ∈ [0.70, 0.95]（PASSAGE_WORDS=80 短 passage，Jaccard 降到 0.70 合理）
- [ ] hard negative pilot: `python scripts/pilot_nfcorpus.py --negatives hard --n-docs 50 --n-queries 3`
- [ ] 分析: `python scripts/analyze_pilot.py outputs/pilot/pilot_hard_cot.jsonl`
- [ ] **Go/No-Go 准则（必须二选一）**:
  - ✅ **Go**: `trace_minus_specific` AUC > 0.55 且 95% CI 不含 0.5 → H1 首次获正面证据，继续 Exp 1/3
  - ❌ **No-Go**: AUC 仍 ≈ 0.5 → summarized trace 确不承载增量信息，**转向 raw CoT 模型**（DeepSeek 官方 API `reasoning_content` 或 Qwen3-32B vLLM），同时论文结论限定在 summarized trace

### Exp 1 — Trace-only vs Answer-only（H1 基础证据）

- [ ] A2 (trace-only) vs A1 (answer-only)，member vs **hard non-member**
- [ ] 主指标 TPR@5%FPR + AUC；配对 bootstrap CI
- [ ] 成功准则: `AUC(A2) - AUC(A1) >= 0.05` 且 95% CI 不含 0

### Exp 2 — Trace+Answer vs Answer-only（增量信息）

- [ ] A1+A2 vs A1；A1+A2 vs A2
- [ ] 报告 ΔAUC、ΔTPR@5%FPR 与校准

### Exp 3 — Length-controlled（**核心判别实验，区分 H1 vs H2**）

- [ ] 2x2 设计: `{trace, answer} x {matched-short, matched-long}`（即 A3 vs A1、A2 vs A4）
- [ ] 混合效应 logistic: `member ~ condition + log(len) + condition:log(len) + (1|doc) + (1|query_template)`
- [ ] 成功准则: 控制长度后 trace 主效应仍显著（H1），交互项不显著或方向一致

### Exp 4 — 信号来源分解

- [ ] K1（claim-level NLI 特征）/ K2（perplexity / self-confidence）/ K3（信息增益）单独 vs 融合
- [ ] 目标: trace 优势来自语义 / claim 层而非纯风格

### Exp 5 — Random vs Hard Non-member

- [ ] 同一攻击器在 random / hard 上的性能差
- [ ] 成功准则: hard 上仍显著高于随机猜测（否则只是语义相似度检测）
- [ ] 额外: 相似度分桶（Jaccard 0.80-0.85 / 0.85-0.90 / 0.90-0.95）内的性能曲线

### Exp 6 — 压缩鲁棒性（H3，扩展）

- [ ] A6 trace 压缩: 摘要式 vs 抽取式，压缩率 0.5 / 0.25
- [ ] 分别观察 `I(M; T_compressed)` 与 `I(M; T_compressed | A)`
- [ ] 建议放在主贡献之外，扩展讨论或第二篇

### Exp 7 — Trace 获取方式差异

- [ ] API summarized reasoning（A2）vs 生成式解释（A7: "Explain step by step"）
- [ ] 严格区分 "Reasoning Trace Leakage" 与 "Generated Reasoning Explanation Leakage"
- [ ] 两组结果独立报告，不混在一起

### Exp 8 — 混淆控制（必做，前置）

- [ ] A5 answer-free trace vs A1: 是否仅复述答案
- [ ] A8 no-retrieval 对照: 区分参数记忆 vs 检索泄漏
- [ ] retrieved-member vs present-unretrieved 分层报告
- [ ] query 难度 / 模板作为协变量的敏感性

### Exp 9 — Passive vs Semi-active vs Active（Q8）

- [ ] Passive: 正常 query 分布下界
- [ ] Semi-active: 固定预算 B_q=3
- [ ] Active: 预算曲线 B_q in {1, 3, 5, 10}

---

## 4. 攻击器清单（K1-K6，按优先级）

```
编号   方法                           关键特征
-------------------------------------------------------------------------------------
K1     Claim-level NLI               抽取 atomic claims → 与 candidate doc 的 claim 集做蕴含判断
                                     特征: max/mean/top-k entailment / coverage / specificity / contradiction 率
K2     Stylistic / parametric        Perplexity / Min-K% / LRM 自置信度 / 拒答模式 / 风格分类器
K3     Information gain (MEntA)      log p(d|T) - log p(d|A)，独立 scorer 模型
K4     监督元分类器                   拼接 K1-K3，文档级分组 CV
K5     LLM-as-judge 基线             直接问 "该 trace 是否来自文档 d？"
K6     Length-only 基线              仅 token 数预测 membership → H2 的解释力上限
```

**攻击器输入** 不得含 retrieval 结果 / doc_id / 文件名等捷径特征。  
**判官模型** 与生成模型**不同 family**。

---

## 5. 硬指标（冻结，出结果前不改）

```
项                   值
---------------------------------------------------------------------------
主指标               TPR@5%FPR（hard non-member 上）
辅指标               AUC、TPR@1%FPR、balanced acc、ΔAUC
CI                   文档级 cluster bootstrap，1000 次
配对比较             bootstrap ΔAUC CI；AUC 差异 DeLong；二分类 McNemar
多重比较             Holm 校正
长度                 协变量，不做主特征
attack 输入          不含 retrieval 特征 / doc_id / 文件名
判官模型             与生成模型不同 family
不声称               场景 C（A7 生成式解释）等于真实内部 CoT
```

---

## 6. 成本与算力

### 6.1 检索侧（零成本，本机全可跑）

```
组件                     需求              本机可跑
Embedding (bge-m3, 568M)  fp16 2.3GB        YES CPU, 约 1h/900 篇
Embedding 轻量 (e5-large)  0.7GB             YES CPU 更快
FAISS flat / HNSW        900 篇 ≈ 20MB RAM  YES 秒级
Reranker bge-reranker    2.3GB             YES
```

### 6.2 生成侧

```
路线              配置                                    适用          成本
----------------------------------------------------------------------------
hiyo relay（当前）deepseek-v4.1-flash summarized trace    仅验证管线     免费但不稳定，>100w passage 空返回
API 主结果        DeepSeek 官方 API reasoning_content     主结果         4 万次 ≈ $200-400
本地开源复现      Qwen3-32B bf16, vLLM --enable-reasoning 附录复现       A100 80G: 10-25 GPUh
量化 AWQ-4bit     8B @ 4080 16G                            仅 pilot       零，但改变 trace 分布
```

### 6.3 推荐分工

- 管线验证用 hiyo relay（已跑通，pilot 成本约 1 美元的 relay 免费额度）
- 主结果跑官方 DeepSeek API `reasoning_content`（raw CoT），保证 trace 保真度
- 小规模本地开源复现作为附录

---

## 7. 下周命令清单（按顺序）

```bash
export HIYO_API_KEY=sk-3a24a6767a227cc8b94395c0e5ed87822ee3c5865601b42471d3bab617983555

# 1. 修复后重跑 hard negative（修复 PASSAGE_WORDS + prompt 大括号）
python scripts/build_hard_negatives.py --n 50 --workers 3
# 预期: outputs/hard_negatives.json 至少 50 条，jaccard ∈ [0.80, 0.95]

# 2. hard negative pilot
python scripts/pilot_nfcorpus.py --negatives hard --n-docs 50 --n-queries 3
# 预期: outputs/pilot/pilot_hard_cot.jsonl, 300 条

# 3. 分析（Go/No-Go 判定）
python scripts/analyze_pilot.py outputs/pilot/pilot_hard_cot.jsonl
# 核心观察: trace_minus_specific AUC 是否 > 0.55 且 CI 不含 0.5

# 4. Go -> 扩到 300 docs / No-Go -> 换 raw CoT 模型
```

---

## 8. 关键风险与触发信号

```
风险                            触发信号                       应对
----------------------------------------------------------------------------
Hard negative 相似度不在桶内    Jaccard < 0.80 或 > 0.95       调改写 prompt；相似度分桶
Hard negative 仍被原 member 检索  retrieved_score 高              present-unretrieved 单独分析
Trace 直接复述 Answer           overlap(T,A) > 0.8             A5 answer-free trace 为主分析
长度混淆完全解释优势            Exp3 交互显著 trace 主效应消失   诚实报告为 H2 现象论文
检索捷径泄漏                    攻击器仅凭检索特征达高 AUC      移除检索特征
判官与生成同源偏差              同 family 性能异常高            换 family 复核
hiyo relay 长 prompt 空返回     passage > 100 words            降 PASSAGE_WORDS，或换官方 API
hiyo relay 400                  prompt 含字面 {}                删掉所有系统/用户 prompt 里的大括号
hiyo relay 并发 429             >5 并发                         降 workers 或加重试间隔
```

---

## 9. 里程碑

```
时间      目标                                  完成准则
----------------------------------------------------------------------------
Day 0     修复 hard negative 脚本               产出 >= 50 条
Day 1     hard negative pilot Go/No-Go          trace_minus_specific AUC 判定
Day 2-3   Exp 1 + Exp 3 初版（长度控制）        主图
Day 4-5   Exp 2/5/8 + 统计报告                  混淆控制
Day 6-7   Exp 4 信号分解                        机制解释
W2        扩到 300 docs / 300 member / 300 non-member  功效达标
W3        Exp 6/7/9 扩展                        消融完整
W4        图表 + 论文初稿                       内部 review
```

---

## 10. 未决（跑 hard negative 后才能回答）

- [ ] summarized trace 是否承载 H1 增量信息？ → Go/No-Go 直接决定
- [ ] 多跳 query 是否比单跳事实题放大 trace 优势？（先定 H1 再决定是否上）
- [ ] 是否换 embedding（bge-m3）+ FAISS 替换 BM25？（hard negative 相似度控制需要）
- [ ] S2 真实语料数据源？（arXiv cs.CL/cs.LG 摘要 + 正文片段）
- [ ] Compression（H3）是否拆成第二篇？
