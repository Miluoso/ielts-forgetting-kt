# 错句复发预测 · 完整实现手册

> 这份文档的目标：**任何人照着它，从一台空机器开始，能把作品①从零复现出来，并且能解释每一个数字是怎么来的。**
> 不是宣传材料。包含所有失败实验、所有踩过的坑、所有不敢夸大的地方。

---

## 0. 这套文档怎么读

三条路径，按你的目的选：

| 你的目的 | 读什么 | 预计时间 |
|---|---|---|
| **我要复现**（跑出同样的数字） | `05_工程与复盘.md` 第 3 节 → 按顺序跑脚本 | 40 分钟（含训练） |
| **我要讲清楚**（面试/答辩） | `01_问题与调研.md` + `04_分析与应用.md` 第 5 节 | 1 小时 |
| **我要理解原理**（手搓模型） | `02_数据与特征.md` + `03_模型与注意力.md` | 3 小时 |

如果只能读一章，读 `03_模型与注意力.md` 第 7–8 节。那是整个作品技术含量最集中的地方，也是唯一一个"看起来能跑但实际会悄悄退化"的地方。

---

## 1. 文档地图

| 文件 | 内容 | 关键产出 |
|---|---|---|
| `00_INDEX.md` | 导读、数字索引、名词速查 | 你正在读的这页 |
| `01_问题与调研.md` | 问题定义、名词体系、文献与数据集调研、五环架构 | Q1–Q4 判定标准；8 个候选数据集的取舍矩阵 |
| `02_数据与特征.md` | 数据加载、三个清洗决策、13 个特征的公式与陷阱、向量化技巧 | `loaders.py` / `features.py` 逐段解读 |
| `03_模型与注意力.md` | 基线、Simpson 悖论、消融、解析式注意力、真 AKT、注意力专题 | AKT 张量形状追踪表、3 个实现陷阱、50 行最小实现 |
| `04_分析与应用.md` | 知识点异质性、策略模拟、11 类处方、demo 设计 | "难度 ≠ 遗忘速度"的完整证明链 |
| `05_工程与复盘.md` | 环境搭建、一键复现、数字出处对照、22 条问题记录、答辩预案 | 每个数字都能追溯到脚本 |

---

## 2. 全书数字索引（防造假对照表）

**规则：文档里出现的每个数字，必须能在下表找到出处。找不到的，就是编的。**

### 2.1 数据规模

| 数字 | 含义 | 出处文件 | 字段 |
|---|---|---|---|
| 12,854,226 | Duolingo 原始行数 | `data/processed/summary_duolingo.json` | `cleaning` 前推算 |
| 115,222 | 原始用户数 | 同上 | 加载日志 |
| 81 | 完全重复行 | `summary_duolingo.json` | `cleaning.dup_removed` |
| 3,409,952 | 同会话短时重复（delta<600s） | 同上 | `cleaning.short_gap_removed` |
| 890,478 | 部分正确（0<p_recall<1） | 同上 | `cleaning.partial_removed` |
| 8,553,715 | 清洗后行数 | 同上 | `rows_total` |
| 8,446,006 | 可建模行数 | 同上 | `rows_modelable` |
| 107,709 / 19,007 | 清洗后用户 / 知识点 | 同上 | `users` / `items` |
| 86,168 / 21,541 | 切分后**全部**训练/测试用户 | 同上 | `split.train_users` / `test_users` |
| **82,182 / 20,533** | 切分后**有可建模事件**的用户 | `train_duolingo.parquet` 实测 | `user_id.nunique()` |
| 6,788,424 / 1,657,582 | 训练行 / 测试行 | `summary_duolingo.json` | `split.*_rows` |
| 18,319 | 训练集知识点数（异质性分母） | `heterogeneity.json` | `items_total` |

> ⚠️ **易混点**：README 写 82,182 / 20,533，而 `summary_duolingo.json` 写 86,168 / 21,541。**两个都对**，分母不同：
> 前者只统计"有可建模事件（`n_reviews_before>0` 且 `elapsed_days>=0`）的用户"，后者统计切分后全体用户。
> 对外讲"21.5k 个没见过的用户"时用前者更严谨。

### 2.2 Q1 间隔效应

| 数字 | 含义 | 出处 |
|---|---|---|
| 0.0831 | 总体遗忘率（8.31%） | `summary_duolingo.json: forget_rate_overall` |
| 0.0722 → 0.1192 | 间隔 [0,0.25) 天 → [180,365) 天 的遗忘率 | 同上 `gap_curve` |
| 2.10 / 27.36 | 间隔中位数 / P90（天） | 同上 `median_gap_days` / `p90_gap_days` |

### 2.3 基线与消融

| 数字 | 含义 | 出处 |
|---|---|---|
| 0.6917 | 逻辑回归 AUC（5 特征） | `baseline_metrics.json: lr.test.auc` |
| 0.7212 | GBDT AUC（13 特征） | `baseline_metrics.json: gbdt.test.auc` |
| +0.5757 | LR 系数 `user_succ_rate_before` | `baseline_metrics.json: lr.coefs` |
| −0.0911 | LR 系数 `log_gap` | 同上 |
| 0.5399 | G1（仅间隔）GBDT AUC | `ablation.json` |
| +0.1322 | G3 时间窗的 ΔAUC（全表最大） | `ablation.json: gbdt_delta` |
| +0.0001 | G5 交互项的 ΔAUC（几乎为零） | `ablation.json` |

### 2.4 异质性与策略

| 数字 | 含义 | 出处 |
|---|---|---|
| 3,499 | 可估计斜率的知识点数（≥200 事件且长短间隔各够量） | `heterogeneity.json: items_estimated` |
| −3.99% / +2.41% / +10.13% | P5 / P50 / P95 的遗忘率增幅 | `heterogeneity.json: delta_forget_quantiles` |
| **14.12pp** | P95 − P05 跨度 | `heterogeneity.json: p95_minus_p05` |
| 78.2% | 增幅为正的知识点占比 | `share_positive` |
| +0.1057 | 斜率 vs 基础遗忘率 相关性 | `corr_slope_vs_base_forget` |
| 0.0743 / 0.0819 / 0.0760 / 0.0758 | 策略 A / B / C / 随机的命中率 | `strategy_simulation.json: strategies` |
| +0.0061 | B 相对随机的提升 | 同上 `lift_vs_random` |
| 1,473 | 同预算下 B 比随机多命中数 | `extra_forgetting_caught` |
| 0.3469 | oracle 上限（完美排序的命中率） | 复算脚本见 04 章 §2.7 |
| 2.3% | 模型捕获的可优化空间 | (0.0819−0.0758)/(0.3469−0.0758) |

### 2.5 AKT

| 数字 | 含义 | 出处 |
|---|---|---|
| 0.7045 / 0.7045 | Duolingo 上加注意力前/后 AUC | `attention_kt.json: auc` |
| **−0.0000** | ΔAUC（−4.41e-05） | `delta_auc_attention` |
| 1.66 / 1 / 1.01% | Duolingo 序列平均长 / 中位 / 长度≥8 占比 | 序列诊断（见 03 章 §7.6） |
| 274,331 / 4,148 / 139 | ASSISTments 交互 / 用户 / 知识点 | `akt_assistments.json` |
| **0.7342** | 最佳验证 AUC（epoch 11） | `akt_assistments.json: best_val_auc` |
| 0.7702 | AKT 论文报告值 | `paper_reference_auc` |
| −0.036 | 与论文差距 | 计算 |

---

## 3. 名词速查

### 3.1 记忆科学侧

| 名词 | 英文 | 一句话定义 | 在本项目哪里出现 |
|---|---|---|---|
| 间隔效应 | spacing effect | 复习间隔越长，遗忘概率越高；但适度拉长能提高长期保持 | Q1 全部分析 |
| 遗忘曲线 | forgetting curve | 记忆强度随时间指数衰减的经验规律（Ebbinghaus 1885） | `retrievability_proxy` |
| 可提取性 | retrievability, R | 此刻能否成功回忆的概率 | `retrievability_proxy` 特征 |
| 稳定性 | stability, S | 记忆衰减的时间常数，S 越大忘得越慢 | 同上（用历史平均间隔近似） |
| 难度 | difficulty, D | 这条内容本身有多难记（与 S 独立） | 知识点异质性分析 |
| FSRS | Free Spaced Repetition Scheduler | 开源间隔重复算法，DSR 三变量模型 | `retrievability_proxy` 的公式来源 |
| DSR | Difficulty-Stability-Retrievability | FSRS 的三变量分解 | 同上 |
| 间隔重复 | spaced repetition | 按计划间隔复习的学习法 | 整个课题背景 |
| 提取练习 | retrieval practice | 主动回忆比被动重读更有效 | 处方层的动作设计原则 |

### 3.2 建模侧

| 名词 | 英文 | 一句话定义 | 出现位置 |
|---|---|---|---|
| 知识追踪 | Knowledge Tracing, KT | 根据历史答题序列预测下一次答对概率 | 整个作品的方法论定位 |
| 单调注意力 | monotonic attention | 预测位置 i 只能关注 j≤i 的历史，不允许看未来 | AKT 核心机制 |
| 因果掩码 | causal mask | 用下三角矩阵把上三角的注意力分数置为 −inf | `08_akt_assistments.py` |
| 上下文感知嵌入 | context-aware embedding | 把"知识点"和"上次答对/答错"拼起来编码 | `AKT.interaction` |
| AKT | Context-Aware Attentive Knowledge Tracing | Ghosh et al., KDD 2020，本项目主模型 | `08_akt_assistments.py` |
| DAS3H | Difficulty, Ability, Student, Spacing, … | 带时间窗特征的逻辑模型，AUC 0.826（论文） | 文献依据 |
| Rasch 模型 | Rasch model | IRT 的单参数模型，用"难度 − 能力"解释答对概率 | AKT 论文里用到，**本项目未实现** |
| 序列建模 | sequence modelling | 用变长序列而非独立样本建模 | Duolingo 失败的原因 |
| 梯度提升树 | GBDT / HistGradientBoosting | 逐棵树拟合残差的集成模型 | 基线 |
| 逻辑回归 | Logistic Regression | 线性 + sigmoid，可读系数 | 基线 |

### 3.3 评估侧

| 名词 | 英文 | 一句话定义 | 陷阱 |
|---|---|---|---|
| AUC | Area Under ROC Curve | 随机取一正一负，正例得分更高的概率 | 类别极不平衡时会"看起来很好" |
| AP | Average Precision | PR 曲线下面积，对少数类更敏感 | 遗忘率仅 8%，AP 天然高，别单独吹 |
| precision@K | — | 选出的 K 个里"真正会遗忘"的比例 | 本项目用它做策略代理指标 |
| 消融 | ablation | 逐组加/删特征，量化每组的边际贡献 | 递进顺序会显著影响 Δ 的归因 |
| 跨用户切分 | user-level split | 训练/测试按用户分组，不共享用户 | 随机切行会造成泄漏 |
| 泄漏 | leakage | 训练时用了预测时拿不到的信息 | 最隐蔽、最致命 |
| Simpson 悖论 | Simpson's paradox | 分组内趋势与总体趋势方向相反 | 本项目 Q1 的核心发现 |
| 效应量 | effect size | 差异的绝对大小，不是显著性 | 本项目的 14.12pp |

---

## 4. 一句话版本（电梯陈述）

> 我用 1290 万条真实语言学习复习日志，训练了一个知识追踪模型来预测"某个知识点下次复习会不会忘"。
> 关键发现是：**「难」和「忘得快」是两件事**——知识点之间的遗忘速度差异达 14 个百分点，而它与知识点难度几乎无关（相关 0.11）。
> 所以在固定复习预算下，按遗忘风险排程比按难度排程和平均分配都更有效（+0.61pp），而"平均分配"甚至比随机更差。
> 我实现了 AKT 的单调注意力版本，AUC 0.7342（论文 0.7702），并把模型输出接成 11 类中式错误的具体复习处方。

---

**下一步** → `01_问题与调研.md`
