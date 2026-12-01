# COT-MIA 文献树与贡献修正

> 日期：2026-11-27　状态：基于摘要层核验的调研（未精读全文的条目已标注）
>
> 研究简报：围绕"LRM-based RAG 中 reasoning trace 是否携带 final answer 之外的检索库成员信息"，梳理 MIA 基础与批评、RAG 泄漏（成员推断 / 内容抽取 / 防御）、推理轨迹隐私与可观测性、LRM-RAG 部署形态四条脉络，构建 novelty tree 与 challenge–insight tree，并据此修正论文贡献。

---

## 一、文献树（Literature Tree）

四个分支按"它们对本文分别回答什么问题"划分：A 回答"成员推断这件事本身可不可信"；B 回答"RAG 里已经泄漏了什么、怎么防"；C 回答"推理轨迹作为泄漏通道和观测对象有什么已知性质"；D 回答"LRM-RAG 是不是一个真实存在的部署类"。

### A. 成员推断：基础、强攻击与批评

| 工作 | 核心发现（摘要层） | 对本文的意义 |
|---|---|---|
| Shokri et al. (2017) 成员推断攻击开山 | shadow model 训练攻击分类器 | 问题定义的源头：成员 = 是否在训练集 |
| Carlini et al. (2022) LiRA | 以 likelihood ratio 为基础的强攻击，是后续所有"真基线"的参照 | 本文自造攻击器必须对标 LiRA 思路：有 member / non-member 两个参考分布 |
| Duan et al. (COLM 2024) Do MIA Work on LLMs? | 现有 MIA 在 LLM 上只比随机略好，min_k% 等简单信号可比复杂方法 | 审稿人会用它质疑"RAG-MIA 的高 AUC 是否只是数据集太容易"；hard negative 的真实性决定结论可信度 |
| Hayes et al. (NeurIPS 2025) 探索 LLM 强 MIA 的上限 | 系统评估多种强攻击的可检测边界 | 本文报告 TPR@低 FPR 时应对照其口径 |
| Zhang, Das, Kamath, Tramèr (2024) Position: MIA Cannot Prove… | 单样本成员判定在证据意义上不可作为"证明" | 本文的威胁模型应落到"审计/取证辅助"而非"单条判定即证明" |
| Maini et al. (NeurIPS 2024) LLM Dataset Inference | 把判定单位从样本改为数据集，提高可检测性 | 支持"doc-level 聚合多 query"的设计 |

### B. RAG 中的隐私泄漏：三条子线

#### B1. 检索库成员推断（与本文最近的红海）

| 工作 | 观测通道 | 核心发现（摘要层） | 与本文的差异轴 |
|---|---|---|---|
| Anderson, Amit, Goldsteen (2024) Is My Data in Your Retrieval Database? | answer | 直接问/语义相似度即可判断文档是否在库 | 通道：仅 answer；无长度控制 |
| Liu, Zhang, Long (WWW 2025) Mask-based MIA | answer | mask 填空式查询的恢复率差异 | 通道：answer；查询模板化 |
| Li et al. (2024) Generating Is Believing | answer | 基于生成文本与原文一致性的判定 | 通道：answer |
| Zeng et al. (ACL 2025) S-RAG | answer | 审计框架，检测个人数据是否被未授权使用 | 目标：个人数据审计；通道 answer |
| Naseh et al. (CCS 2025) Riddle Me This | answer | 隐蔽式成员推断，避免模板查询被检测 | 通道 answer；强调隐蔽性 |
| Nguyen et al. (USENIX Security 2026) MEntA | answer + 蕴含打分 | 5 次查询 AUC 最高 0.991，比既有方法高至 0.42 AUC，成本降至 1/65 | **本文 K1 的思路已被它占住**；它只看 answer，不看 trace |
| Guan et al. (2026) E-MIA | answer | 考试式黑盒查询 | 通道 answer |
| Tan et al. (2026) CIG-MIA | answer / logits | 注入候选文档后的信息增益：gray-box 0.99、black-box 0.93（NQ） | **本文 K3 的思路已被它占住**；它用信息增益，不用 trace |

小结：B1 的攻击精度已被推到 0.99 量级，**"提出更强攻击"这条贡献路径已关闭**。B1 全部只看 answer，这既是本文的切入口，也意味着本文必须回答"既然 answer 已经能到 0.99，trace 还有什么用"。

#### B2. RAG 内容抽取（危害层级高于成员推断）

| 工作 | 核心发现（摘要层） | 对本文的意义 |
|---|---|---|
| Zeng et al. (ACL Findings 2024) The Good and The Bad | 系统揭示 RAG 中隐私文本可被抽取、也可经参数知识间接泄漏 | "成员"与"内容"两层危害的区分源头 |
| Hu et al. (2025) MARAGE | 多模型可迁移的 RAG 数据抽取攻击 | 本文不与抽取攻击比"抽了多少"，但要说明 trace 是否使抽取更容易 |
| Wang et al. (2025) Silent Leaks | 良性查询下的隐式知识抽取 | 同上 |
| Chen, Wang, Zhang, Gu (2025) Fine-Grained Privacy Extraction | 利用 RAG 与标准 LLM 的知识不对称，细粒度识别来自知识库的句子 | 其"知识不对称"思路可借来做 trace 的归因特征 |

#### B3. 防御

| 工作 | 防御层面 | 对本文的意义 |
|---|---|---|
| Ammann et al. (2025) Securing RAG | 风险评估 + 缓解框架 | 防御分类参照 |
| He et al. PRESS | embedding 空间偏移 | 检索侧防御 |
| Wang, Xu, Huang, Shu (2025) Privacy-Aware Decoding (PAD) | 解码阶段（logit clipping + 置信筛选 + 高斯噪声 + RDP 审计） | **answer 级防御的典型**——本文要论证仅保护 final answer 解码对 trace 通道无效 |
| Zhao et al. (2025/2026) Multi-Agent Semantic Rewriting | 离线多智能体语义重写（`foursoils/Privacy-Preserving-RAG`） | 检索上下文侧净化防御对照，可检验改写后 trace 是否仍有统计/风格残余 |
| Zhou, Feng, Yang (2025) Provably Secure RAG | 理论保证 | 本文不比理论，但要在 threat model 里引用其假设 |

### C. 推理轨迹：泄漏通道、可观测性与忠实性

| 工作 | 对象 | 核心发现（摘要层/机制核验） | 与本文的关系 |
|---|---|---|---|
| Hu, Shang, Luo, Tao, Zhang (WWW 2026) BlackSpectrum | **训练数据**成员 | 构建语义隐空间的 recall-inference 轴（recall-like vs inference-like）；暴露 trace 使准确率最高 +23.8%、AUC +29.9%、TPR@5%FPR 近乎翻倍（arXivReasoning / BookReasoning） | **最近邻居①**。差异轴：泄漏源（参数记忆 vs 检索上下文）、机制（语义轴 vs 归因/改写）、验证设计（未控长度与 answer 沉默态） |
| Zhang, Wu, Liu, et al. (EMNLP 2026) TraceMIA | **训练数据**成员 | 发现 LRM trace 存在可解释词汇二分（remember-like vs guessing-like 线索词频），无需黑盒潜空间映射即可审计 | **最近邻居②（新增必引）**。直接给出 K2 风格的词汇/不确定性基线；本文需检验其线索在 RAG 下是反映 H1（归因）还是 H2（未命中猜测） |
| Green, Gubri, Puerto, Yun, Oh (EMNLP 2025) Leaky Thoughts | **上下文中的用户数据** | 发布 `AirGapAgent-R`；test-time compute 越多，final answer 更谨慎，但 trace 越冗长且敏感信息泄漏越多 | 两点：① 它是**抽取**而非成员推断；② “answer 更谨慎但 trace 越漏”直接支持本文 *When Answers Stay Silent* 的通道不对称性，且提醒必须隔离 H2 长度效应 |
| Lu, Tsai, Tsai, Popa, Yu (EMNLP 2026) Hidden Thoughts Are Not Secret | 隐藏 trace 的模型 | 提出 REP（Reasoning Exposure Prompting），用 shadow 示范诱导模型吐出可见推理内容 | 说明“隐藏/summary-only”部署不等于 trace 通道关闭，支撑将 summarized trace 纳入主实验 |
| Zhang, Morris, Shmatikov (2026) How to Steal Reasoning Without Reasoning Traces | 隐藏/摘要 trace | 提出 Trace Inversion（arXiv:2603.07267），仅凭 prompt + answer + 可选 summary 即可反演高保真合成轨迹 | 说明即使只暴露 answer + summary，推理信息也存在结构性可重建风险 |
| Panfilov et al. (2026) Stealing Reasoning Traces | 商业 API | 从 API 偷取隐藏 trace | 同上，trace 可见性的边界在变化 |
| Qu et al. (2026) EchoCoT | 隐藏 CoT | 抽取隐藏 CoT | 同上 |
| Baker et al. (2025); Korbak et al. (2025) CoT Monitorability | 安全监控 | CoT 可监控性是"脆弱的机会"，产业有保留 raw CoT 的动机 | **本文动机的支撑**：出于安全监控，raw trace 不会被完全收回，因此 trace 通道会长期存在 |
| Turpin et al. (NeurIPS 2023); Arcuschin et al. (2025) CoT 忠实性 | 解释忠实度 | CoT 常不忠实于实际计算路径 | 双刃：不忠实削弱"trace 反映内部推理"的说法，但**不影响**本文——本文只关心 trace 文本本身携带的可观测信号 |

### D. LRM-based RAG 的部署形态

| 工作 | 核心发现（摘要层） | 对本文的意义 |
|---|---|---|
| Li et al. (EMNLP 2025) Search-o1 | agentic search 增强的大推理模型 | 证明"推理模型 + 检索"已是主流范式，不是本文臆造的场景 |
| Song et al. (2025) R1-Searcher | RL 激励搜索能力 | 同上 |
| Xiong et al. (2025) RAG-Gym | 推理-搜索 agent 的过程监督 | 同上；且说明检索结果会被写入推理过程 |

---

## 二、Novelty Tree

根节点是本文要占的格子。树按三条分类轴展开：**泄漏源 → 观测通道 → 验证设计**。每一层标出已被占的叶子和空格。

```
成员/隐私信息泄漏
│
├─ 泄漏源 = 训练数据（参数记忆）
│   ├─ 通道 = logits/likelihood ……………………… Shokri'17, Carlini'22 (LiRA), Hayes'25
│   ├─ 通道 = answer 文本 …………………………… Duan'24 (min_k% 等)
│   └─ 通道 = reasoning trace …………………… BlackSpectrum (WWW'26), TraceMIA (EMNLP'26)  ◄ 已占
│       └─ 验证设计：未控制长度 / 未剔除 answer 复述 …………………… ◄ 空格①
│
├─ 泄漏源 = 上下文中的用户数据（agent 场景）
│   └─ 通道 = reasoning trace，抽取式 ………… Leaky Thoughts (EMNLP'25)  ◄ 已占（抽取，非成员）
│
├─ 泄漏源 = 检索库（RAG corpus）
│   ├─ 通道 = answer 文本 …………………………… Anderson'24, Mask (WWW'25), S-RAG (ACL'25),
│   │                                              Riddle (CCS'25), E-MIA'26,
│   │                                              MEntA (USENIX Sec'26), CIG-MIA'26  ◄ 已占，且精度 ~0.99
│   ├─ 通道 = logits / 注入信息增益 ……………… CIG-MIA'26  ◄ 已占
│   └─ 通道 = reasoning trace ………………………… 【检索未见直接重合工作】 ◄ 空格②（本文的格子）
│       ├─ 子轴：raw trace vs summarized trace ……………………………………… ◄ 空格③
│       └─ 子轴：answer 不泄漏的 regime（过滤 / 未检索到 / 只给摘要）……… ◄ 空格④
│
└─ 横切：MIA 结论的可信度
    └─ 单样本不可证明 → doc-level / 数据集级推断 … Zhang & Tramèr'24, Maini'24  ◄ 已占，本文借用
```

**空格②是本文的位置，但单靠它不够新。** 空格②本身只是"把 BlackSpectrum 的通道换到 RAG"，审稿人会判为 A+B。真正能立住的是②+①+④的组合：

- ① 补上 BlackSpectrum 没做的长度受控识别，使"trace > answer"从一个现象升级为一个**排除了体积解释的机制结论**；
- ④ 把"trace 比 answer 多泄漏"落到 answer 本来就不泄漏的 regime 里，这才是标题 *Beyond Final Answers* 的真实含义；
- ③ 顺应对齐产业趋势（o 系列、Gemini 只给 summary），并借 Hidden Thoughts 的结论说明 summary 不是安全边界。

### 与最近邻居的差异轴对照

| 邻居 | 泄漏源 | 观测通道 | 机制假设 | 验证设计 | 本文多出的轴 |
|---|---|---|---|---|---|
| BlackSpectrum (WWW'26) | 训练数据 | trace | recall-like vs inference-like（隐空间轴） | trace vs answer，未控长度 | 泄漏源换成检索上下文；机制换成归因/改写；加长度与 answer-free 控制 |
| TraceMIA (EMNLP'26) | 训练数据 | trace | remember-like vs guessing-like 词汇线索词频 | 词汇线索词频审计 | 从训练记忆换到 RAG 语料；检验词汇线索究竟反映 H1 还是 H2 未命中猜测 |
| Leaky Thoughts (EMNLP'25) | 上下文用户数据 | trace | 推理越多、复述越多 | 抽取率随 budget 变化 | 从"抽取"改为"成员"；并正面检验其"越多越漏"是否只是体积效应 |
| MEntA (USENIX Sec'26) | 检索库 | answer + 蕴含 | 文档与回答的蕴含强度 | 5 次查询 | 通道换成 trace；它作为 answer-side 最强 baseline |
| CIG-MIA (2026) | 检索库 | answer / logits | 注入候选文档的信息增益 | gray/black-box | 不注入文档，只看自然检索下的 trace |
| Hidden Thoughts (EMNLP'26) | 隐藏 trace 的模型 | 诱导出的可见 trace | 示范诱导 | 相似度 | 它研究"能否取出 trace"，本文研究"取出后是否泄漏成员" |

---

## 三、Challenge–Insight Tree

根节点是修正后的核心主张。每个 challenge 来自文献或上轮评审，insight 是化解它的具体做法，叶子落到实验。

```
核心主张（修正版）
│  在 LRM-RAG 中，trace 相对 answer 的成员信号增量不是 token 体积效应，
│  而是来自 trace 对检索上下文的归因 / 改写 / 关联过程；
│  因此在 answer 不泄漏的 regime 下，增量依然存在。
│
├─ C1 新颖性：trace > answer 已被 BlackSpectrum 证明；RAG-MIA 精度已 ~0.99
│   └─ Insight：贡献从"发现泄漏"改为"识别机制 + 界定 regime"
│       ├─ 把 BlackSpectrum / MEntA / CIG-MIA 列为 baseline
│       └─ Exp：同一语料上跑 answer-side 最强攻击，报告 trace 带来的 ΔTPR@5%FPR
│
├─ C2 体积混淆：Leaky Thoughts 的"推理越多泄漏越多"本身就是对 H2 的支持
│   └─ Insight：把 diversity 从 volume 中剥离，是本文的科学价值所在
│       ├─ A5 改为 claim 级 answer-free 残差：删除所有被 answer 蕴含的 claim
│       ├─ 匹配变量改为"残差 claim 数"而非 token 数，避免截断造成的自然度混淆
│       └─ Exp：A3 vs A1 / A2 vs A4 + 混合效应模型；H2 赢也是对 BlackSpectrum 的修正
│
├─ C3 部署动机：raw trace 可见性在收缩
│   └─ Insight：CoT monitorability 文献说明 raw trace 不会被完全收回；
│       summary-only 部署正是本文最该覆盖的 regime
│       ├─ A6（summarized trace）从扩展升级为主实验
│       └─ Exp：raw / summary / answer 三通道在同一语料上的泄漏曲线
│
├─ C4 MIA 可信度批评：单样本判定不可证明；高 AUC 可能只是数据集太容易
│   └─ Insight：报告单位改为 doc-level 聚合，负样本改为真实近邻
│       ├─ 每文档多 query 聚合后再评估；主指标 doc-level TPR@5%FPR
│       ├─ hard negative 用真实近邻（同作者 / 同主题 / 同文档不同版本），弃 LLM 改写体
│       └─ Exp：hard vs random 的性能差作为"不是语义相似度检测"的证据
│
├─ C5 RAG 特有伪影：hard negative 的查询会检索到它的 member 孪生体
│   └─ Insight：检索行为本身是分层变量，不是要消除的噪声
│       ├─ 记录每个候选文档的 top-1 检索结果，按 retrieved / unretrieved 分层报告
│       └─ Exp：present-unretrieved 子集上 trace 是否仍有信号（纯关联泄漏）
│
├─ C6 canary 语料与 H1 机制互斥：无参数先验 → trace 只能复述上下文
│   └─ Insight：S2 真实语料升为主语料，S1 降为机制对照
│       └─ Exp：S1 上预期 ΔAUC≈0（上下文泄漏的干净识别），S2 上检验 H1
│
├─ C7 危害层级：攻击者已知全文时，成员确认的危害低于内容抽取
│   └─ Insight：危害落点是"answer 级防御被 trace 绕过"
│       ├─ 在 Privacy-Aware Decoding / answer 过滤下比较 answer 与 trace 的残余泄漏
│       └─ Exp：一个轻量防御实验，替代原计划没有的 mitigation 节
│
└─ C8 规模：9 个实验 + 3 个假设 + 6 个攻击器
    └─ Insight：砍到一篇分析论文的体量
        ├─ 保留：Exp1、Exp3、Exp5、Exp8 + summarized-trace + 一个防御实验
        └─ 推迟：H3 压缩、Exp7 获取方式差异、Exp9 预算曲线
```

---

## 四、修正后的贡献

### 标题与 RQ

- 暂定标题：**When Answers Stay Silent: Reasoning Traces Leak Retrieval-Corpus Membership Beyond Information Volume**
- RQ：在 LRM-RAG 中，当 final answer 不携带（或被禁止携带）检索库成员信号时，reasoning trace 是否、以及通过什么机制仍然携带该信号？

### 三条贡献

1. **机制与识别设计。** 把"trace 比 answer 多泄漏"拆成两个竞争解释——信息多样性（H1）与信息体积（H2）——并给出可证伪的操作化：answer-free 残差 claim 信号 + 残差 claim 数匹配 + 混合效应模型。这是 BlackSpectrum 与 Leaky Thoughts 都未做的因果识别。

2. **regime 化的实证发现。** 在 answer 不泄漏的三个 regime（answer 过滤 / 文档在库未检索到 / 仅暴露 summarized trace）下，报告 trace 相对 answer 的增量信号；与 MEntA、CIG-MIA、BlackSpectrum 在同语料上对比；并把信号分解为"上下文归因 / 改写"与"参数关联"两部分（S1 vs S2 的差异即为其证据）。

3. **防御含义。** 证明 answer 级隐私防御对 trace 通道不足；评估 trace 级 summary 与 redaction 对成员信号的抑制效果，给出"哪一层防御才能覆盖哪一类 regime"的结论。

### 明确不声称

- 不声称提出比 MEntA / CIG-MIA 更强的攻击；
- 不声称单条判定可作为审计证据（只报告 doc-level 聚合性能）；
- 不声称可见 trace 等于模型真实内部推理（受 CoT 忠实性文献限制，本文只关心文本信号）；
- 不声称结论覆盖隐藏 trace 的商业系统（Hidden Thoughts 说明可诱导，但不在本文范围）。

### 对 `todo.md` 的映射变更

| 项目 | 原计划 | 修正 |
|---|---|---|
| D3 论文定位 | 未决 | analysis paper；攻击器只服务于验证现象 |
| D4 主语料 | S1 优先 | S2 为主，S1 为机制对照 |
| H1 操作化 | \(I(M;T\mid L_T)>I(M;A\mid L_A)\) | answer-free 残差 claim 信号 > 0，且不随残差 claim 数变化 |
| A5 遮挡方式 | n-gram / embedding 重叠 | claim 级蕴含删除 |
| A6 压缩 trace | 扩展（H3） | summarized trace 升为主实验的 regime 之一；压缩比研究推迟 |
| K1–K6 | 自造攻击器 | 保留作特征族，但必须并列 MEntA / CIG-MIA / BlackSpectrum 作 baseline |
| Hard negative | LLM 受控改写 | 真实近邻文档；记录 top-1 检索结果 |
| Exp7 / Exp9 | 扩展 | 推迟；Exp9 的地盘已被 MEntA 覆盖 |
| 防御 | 无 | 新增一个 answer 级防御 vs trace 残余泄漏的实验 |

---

## 五、参考文献（已核验存在性与摘要层引述）

- Shokri R, Stronati M, Song C, Shmatikov V. Membership Inference Attacks Against Machine Learning Models. IEEE S&P 2017. https://arxiv.org/abs/1610.05820
- Carlini N, Chien S, Nasr M, Song S, Terzis A, Tramèr F. Membership Inference Attacks From First Principles. IEEE S&P 2022. https://arxiv.org/abs/2112.03570
- Duan M, Suri A, Mireshghallah N, et al. Do Membership Inference Attacks Work on Large Language Models? COLM 2024. https://arxiv.org/abs/2402.07841
- Hayes J, Shumailov I, Choquette-Choo C A, et al. Exploring the Limits of Strong Membership Inference Attacks on Large Language Models. NeurIPS 2025. https://papers.neurips.cc/paper_files/paper/2025/file/7f0f3a1d358f8a902b1c4b15a6848d71-Paper-Conference.pdf
- Zhang J, Das D, Kamath G, Tramèr F. Position: Membership Inference Attacks Cannot Prove that a Model Was Trained On Your Data. 2024. https://arxiv.org/abs/2409.19798
- Maini P, Jia H, Papernot N, Dziedzic A. LLM Dataset Inference: Did you train on my dataset? NeurIPS 2024. https://papers.nips.cc/paper_files/paper/2024/file/e01519b47118e2f51aa643151350c905-Paper-Conference.pdf
- Anderson M, Amit G, Goldsteen A. Is My Data in Your Retrieval Database? Membership Inference Attacks Against Retrieval Augmented Generation. 2024. https://arxiv.org/abs/2405.20446
- Liu M, Zhang S, Long C. Mask-based Membership Inference Attacks for Retrieval-Augmented Generation. WWW 2025. https://arxiv.org/abs/2410.20142
- Li Y, Liu G, Wang C, Yang Y. Generating Is Believing: Membership Inference Attacks Against Retrieval-Augmented Generation. 2024. https://arxiv.org/abs/2406.19234
- Zeng Z, Liu J, Chiang M, He J, Zhang Z. S-RAG: A Novel Audit Framework for Detecting Unauthorized Use of Personal Data in RAG Systems. ACL 2025. https://aclanthology.org/2025.acl-long.512.pdf
- Naseh A, Peng Y, Suri A, Chaudhari H, Oprea A, Houmansadr A. Riddle Me This! Stealthy Membership Inference for Retrieval-Augmented Generation. ACM CCS 2025. https://dl.acm.org/doi/pdf/10.1145/3719027.3744840
- Nguyen N L B, Ma W, Vo V, et al. Five Queries Are Enough: Query-Efficient and Surrogate-Free Membership Inference Attacks on RAG via Entailment (MEntA). USENIX Security 2026. https://arxiv.org/abs/2605.24312
- Guan Z, Zhuo S, Li Z, et al. E-MIA: Exam-Style Black-Box Membership Inference Attacks against RAG Systems. 2026. https://arxiv.org/abs/2605.00955
- Tan X, Huo C, Wang C, et al. CIG-MIA: Context-Induced Information Gain Membership Inference Attacks against Retrieval-Augmented Generation. 2026. https://arxiv.org/abs/2609.14649
- Zeng S, Zhang J, He P, et al. The Good and The Bad: Exploring Privacy Issues in Retrieval-Augmented Generation (RAG). ACL Findings 2024. https://aclanthology.org/2024.findings-acl.267/
- Hu X, Liu E, Wang W, Guo X, Lie D. MARAGE: Transferable Multi-Model Adversarial Attack for Retrieval-Augmented Generation Data Extraction. 2025. https://arxiv.org/abs/2502.04360
- Wang Y, Qu W, Jiang Y, et al. Silent Leaks: Implicit Knowledge Extraction Attack on RAG Systems through Benign Queries. 2025. https://arxiv.org/abs/2505.15420
- Chen Y, Wang Y, Zhang H, Gu T. Fine-Grained Privacy Extraction from Retrieval-Augmented Generation Systems via Knowledge Asymmetry Exploitation. 2025. https://arxiv.org/abs/2507.23229
- Ammann L, Ott S, Landolt C R, Lehmberg M P. Securing RAG: A Risk Assessment and Mitigation Framework. 2025. https://arxiv.org/abs/2505.08728
- Wang H, Xu X, Huang B, Shu K. Privacy-Aware Decoding: Mitigating Privacy Leakage of Large Language Models in Retrieval-Augmented Generation. 2025. https://arxiv.org/abs/2508.03098
- Zhao Y, Zhang T, Xing H, Wong D F, Li J, Fang T. Privacy-Preserving RAG via Multi-Agent Semantic Rewriting: Achieving Confidentiality Without Compromising Contextual Fidelity. Information Processing and Management (arXiv 2025/2026).
- Zhou P, Feng Y, Yang Z. Provably Secure Retrieval-Augmented Generation. 2025. https://arxiv.org/abs/2508.01084
- Hu R, Shang Y-M, Luo W, Tao Y, Zhang X. When Reasoning Leaks Membership: Membership Inference Attack on Black-box Large Reasoning Models (BlackSpectrum). WWW 2026. https://arxiv.org/abs/2601.13607
- Zhang B, Wu Y, Liu N, Zhang J, Luo Z, Cao Y, Bai X, Geng G, Wang Z. TraceMIA: Interpretable Membership Inference Attack via Lexical Patterns in Reasoning Traces. EMNLP 2026.
- Green T, Gubri M, Puerto H, Yun S, Oh S J. Leaky Thoughts: Large Reasoning Models Are Not Private Thinkers. EMNLP 2025. https://arxiv.org/abs/2506.15674
- Lu Y-A, Tsai C-Y, Tsai Y-L, Popa R A, Yu C-M. Hidden Thoughts Are Not Secret: Reasoning Trace Exposure in LLMs. EMNLP 2026. https://arxiv.org/abs/2606.00642
- Zhang T, Morris J X, Shmatikov V. How to Steal Reasoning Without Reasoning Traces (Trace Inversion). 2026. https://arxiv.org/abs/2603.07267
- Panfilov A, Schmotz D, Shumailov I, et al. Stealing Reasoning Traces from Proprietary LLM APIs. 2026. https://arxiv.org/abs/2608.09867
- Qu Y, Yang Z, Cui C, et al. EchoCoT: Extracting Hidden Chain-of-Thought from Large Reasoning Models. 2026. https://arxiv.org/abs/2608.20055
- Baker B, Huizinga J, Gao L, et al. Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation. 2025. https://arxiv.org/abs/2503.11926
- Korbak T, Balesni M, Barnes E, et al. Chain of Thought Monitorability: A New and Fragile Opportunity for AI Safety. 2025. https://arxiv.org/abs/2507.11473
- Turpin M, Michael J, Perez E, Bowman S R. Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting. NeurIPS 2023. https://papers.neurips.cc/paper_files/paper/2023/file/ed3fea9033a80fea1376299fa7863f4a-Paper-Conference.pdf
- Arcuschin I, Janiak J, Krzyżanowski R, et al. Chain-of-Thought Reasoning in the Wild Is Not Always Faithful. 2025. https://arxiv.org/abs/2503.08679
- Li X, Dong G, Jin J, et al. Search-o1: Agentic Search-Enhanced Large Reasoning Models. EMNLP 2025. https://aclanthology.org/2025.emnlp-main.276/
- Song H, Jiang J, Min Y, et al. R1-Searcher: Incentivizing the Search Capability in LLMs via Reinforcement Learning. 2025. https://arxiv.org/abs/2503.05592
- Xiong G, Jin Q, Wang X, et al. RAG-Gym: Optimizing Reasoning and Search Agents with Process Supervision. 2025. https://arxiv.org/abs/2502.13957

### 检索局限

- 以上核验止于摘要层；BlackSpectrum 的方法细节（数据集、模型、长度处理）与 MEntA 的 query 构造需精读后再定 baseline 复现方案。
- "LRM-RAG × trace × 成员推断"在本次关键词组合下未检索到直接重合工作，不等于不存在；建议补搜 "agentic RAG privacy", "thinking trace membership", "reasoning RAG leakage" 三个变体并设文献提醒。
