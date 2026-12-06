# 遗忘可预测吗 · 完整实现手册

> 这份文档的目标：**任何人照着它，从一台空机器开始，就能从零复现，并且能解释每一个数字是怎么来的。**
> 不是宣传材料。包含所有失败实验、所有踩过的坑、所有被自己数据推翻的假设。

---

## 0. 这套文档怎么读

四条路径，按你的目的选：

| 你的目的 | 读什么 | 预计时间 |
|---|---|---|
| **我只想知道结论** | 本页第 4 节 + `06_证伪与归因.md` | 10 分钟 |
| **我要复现**（跑出同样的数字） | `05_工程与复盘.md` 第 3 节 → 按顺序跑脚本 | 40 分钟（含训练） |
| **我要讲清楚**（面试/答辩） | `01_问题与调研.md` + `06_证伪与归因.md` | 1 小时 |
| **我要理解原理**（手搓模型） | `02_数据与特征.md` + `03_模型与注意力.md` | 3 小时 |

如果只能读一章，读 `06_证伪与归因.md`。这个项目真正的产出在那里：一个 0.7212 的 AUC 怎么被拆成「其实什么都没预测」。

---

## 1. 文档地图

| 文件 | 内容 | 关键产出 |
|---|---|---|
| `00_INDEX.md` | 导读、数字索引、名词速查 | 你正在读的这页 |
| `01_问题与调研.md` | 问题定义、名词体系、文献与数据集调研、五环架构 | H1–H3 三个假设的判定标准；8 个候选数据集的取舍矩阵 |
| `02_数据与特征.md` | 数据加载、三个清洗决策、13 个特征的公式与陷阱、向量化技巧 | `loaders.py` / `features.py` 逐段解读 |
| `03_模型与注意力.md` | 基线、Simpson 悖论、消融、解析式注意力、真 AKT、注意力专题 | AKT 张量形状追踪表、3 个实现陷阱、50 行最小实现 |
| `04_分析与应用.md` | 知识点异质性、策略模拟、11 类处方、demo 设计 | 处方层与策略模拟的完整过程 |
| `05_工程与复盘.md` | 环境搭建、一键复现、数字出处对照、22 条问题记录、答辩预案 | 每个数字都能追溯到脚本 |
| **`06_证伪与归因.md`** | **三个假设的检验过程、AUC 归因方法、类型级遗忘速度、边际收益曲线** | **本项目的主要结论与否定证据** |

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
| **82,182 / 20,533** | 切分后**有可建模事件**的用户 | `train_duolingo.parquet` 实测 | `user_id.nunique()` |
| 6,788,424 / 1,657,582 | 训练行 / 测试行 | `summary_duolingo.json` | `split.*_rows` |
| 19,279 | 唯一 lexeme 数（类型体系分母） | `results/error_typology.csv` | 行数 |

> ⚠️ **易混点**：README 写 82,182 / 20,533，而 `summary_duolingo.json` 写 86,168 / 21,541。**两个都对**，分母不同：
> 前者只统计"有可建模事件（`n_reviews_before>0` 且 `elapsed_days>=0`）的用户"，后者统计切分后全体用户。

### 2.2 AUC 归因（本项目最重要的一组数字）

| 数字 | 含义 | 出处 |
|---|---|---|
| **0.7212** | 全部 13 特征，跨用户切分 GBDT | `auc_decomposition_cv.json: auc.A_all12.auc` |
| **0.6833** | 仅 `user_succ_rate_before` 一个特征 | 同上 `auc.B_user_only.auc` |
| **94.7%** | 单特征达到全部的比例 | 0.6833 / 0.7212 |
| 0.7212 | 去掉用户级特征（**完全不掉**） | `auc.C_no_user.auc` |
| 0.6684 | 去掉用户级 + 时间窗 | `auc.D_no_user_window.auc` |
| 0.6284 | 再去掉条目全局难度 | `auc.E_no_user_window_itemdiff.auc` |
| 0.5691 | 只有间隔类特征 | `auc.G_timing_only.auc` |
| 0.6897 / 0.6901 | 随机切分下：仅用户特征 / 全部 5 特征 | `auc_decomposition.json: single_group_auc` |
| **0.5148 / 0.4982 / 0.4976** | 用户内 AUC：知识点历史正确率 / 复习次数 / 间隔 | `auc_decomposition.json: within_user_pairwise` |
| 13,478,691 | 用户内可比对样本数 | 同上 `n_pairs` |
| 25,993 | 参与用户内检验的用户数（`user_seen_before≥10`） | 同上 `n_users` |

### 2.3 类型级遗忘速度

| 数字 | 含义 | 出处 |
|---|---|---|
| −0.1803 | 副词遗忘斜率（最快） | `type_forgetting.json: ranking[0]` |
| −0.0784 | 情态助动词遗忘斜率（最慢） | 同上 `ranking[9]` |
| −0.1019 | 最快与最慢之差 | 同上 `spread_fastest_minus_slowest` |
| +0.721 / +0.697 | 英语 / 西语与全量排序的 Spearman ρ | `cross_language.en/es.spearman` |
| +0.086 / +0.476 | 德语 / 法语（不显著） | `cross_language.de/fr.spearman` |
| 13 | 语法类别数 | `typology_summary.json: categories` 长度 |
| 10 | 进入斜率分析的类别数（事件数 ≥ 3 万） | 脚本 `13_type_forgetting.py` 的 `MIN_EVENTS` |
| 6 | 能映射到雅思 11 类的类别数 | `typology_summary.json: ielts_mapping` 中 `can_map=true` |

### 2.4 边际收益

| 数字 | 含义 | 出处 |
|---|---|---|
| +0.70 ~ +1.37pp | 第 2 次练习的保留率增益（按间隔档） | `mastery_curve.json: marginal_gains` |
| +0.24pp / −0.00pp | 前 5 次平均增益 / 第 6 次之后平均 | 同上 `early_gain_pp` / `late_gain_pp` |
| 0.921 / 0.913 / 0.903 / 0.893 / 0.879 | 五个间隔档的保留率 | 同上 `grid[].cells[].R` |
| 4.7pp | 间隔 0.25 天 → 365 天的保留率降幅 | 0.927 − 0.880 |

### 2.5 基线与消融（原数字，附新解释）

| 数字 | 含义 | 出处 | 现在的解释 |
|---|---|---|---|
| 0.6917 | 逻辑回归 AUC（5 特征） | `baseline_metrics.json: lr.test.auc` | 主要由 `user_succ_rate_before` 支撑 |
| 0.7212 | GBDT AUC（13 特征） | `baseline_metrics.json: gbdt.test.auc` | 其中 94.7% 由单个用户级特征解释 |
| +0.5757 | LR 系数 `user_succ_rate_before` | `baseline_metrics.json: lr.coefs` | 这是「谁在学」，不是「什么会忘」 |
| −0.0911 | LR 系数 `log_gap` | 同上 | 负号即 Simpson 悖论 |
| 0.5399 | G1（仅间隔）GBDT AUC | `ablation.json` | 间隔单独几乎无预测力 |
| +0.1322 | G3 时间窗的 ΔAUC（全表最大） | `ablation.json: gbdt_delta` | **不是「时机」的功劳**：时间窗成功率 = 用户近期正确率，属用户水平信号，见 06 章 |
| +0.0001 | G5 交互项的 ΔAUC | `ablation.json` | 树模型自带交互，人工项冗余 |

### 2.6 异质性与策略

| 数字 | 含义 | 出处 |
|---|---|---|
| 3,499 | 可估计斜率的知识点数 | `heterogeneity.json: items_estimated` |
| **14.12pp** | P95 − P05 跨度 | `heterogeneity.json: p95_minus_p05` |
| +0.1057 | 斜率 vs 基础遗忘率 相关性 | `corr_slope_vs_base_forget` |
| 0.0743 / 0.0819 / 0.0760 / 0.0758 | 策略 A / B / C / 随机的命中率 | `strategy_simulation.json: strategies` |
| +0.0061 | B 相对随机的提升 | 同上 `lift_vs_random` |
| 1,473 | 同预算下 B 比随机多命中数 | `extra_forgetting_caught` |
| 0.3469 | oracle 上限 | 复算脚本见 04 章 §2.7 |
| **2.3%** | 模型捕获的可优化空间 | (0.0819−0.0758)/(0.3469−0.0758) |

### 2.7 AKT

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
| 间隔效应 | spacing effect | 复习间隔越长，遗忘概率越高；但适度拉长能提高长期保持 | 06 章 §2 |
| 遗忘曲线 | forgetting curve | 记忆强度随时间衰减的经验规律（Ebbinghaus 1885） | `retrievability_proxy` |
| 可提取性 | retrievability, R | 此刻能否成功回忆的概率 | `retrievability_proxy` 特征 |
| 稳定性 | stability, S | 记忆衰减的时间常数，S 越大忘得越慢 | 同上（用历史平均间隔近似） |
| 难度 | difficulty, D | 这条内容本身有多难记（与 S 独立） | 知识点异质性分析 |
| FSRS | Free Spaced Repetition Scheduler | 开源间隔重复算法，DSR 三变量模型 | `retrievability_proxy` 的公式来源 |
| 提取练习 | retrieval practice | 主动回忆比被动重读更有效 | 处方层的动作设计原则 |

### 3.2 建模侧

| 名词 | 英文 | 一句话定义 | 出现位置 |
|---|---|---|---|
| 知识追踪 | Knowledge Tracing, KT | 根据历史答题序列预测下一次答对概率 | 整个项目的方法论定位 |
| 单调注意力 | monotonic attention | 预测位置 i 只能关注 j≤i 的历史，不允许看未来 | AKT 核心机制 |
| 因果掩码 | causal mask | 用下三角矩阵把上三角的注意力分数置为 −inf | `08_akt_assistments.py` |
| AKT | Context-Aware Attentive Knowledge Tracing | Ghosh et al., KDD 2020，本项目主模型 | `08_akt_assistments.py` |
| DAS3H | Difficulty, Ability, Student, Spacing, … | 带时间窗特征的逻辑模型，AUC 0.826（论文） | H1/H2 的文献依据 |
| 形态标注 | morphological tagging | 给每个词标出词性、时态、格、数（Apertium 格式） | `error_typology.csv` 的来源 |
| 梯度提升树 | GBDT / HistGradientBoosting | 逐棵树拟合残差的集成模型 | 基线 |

### 3.3 评估侧

| 名词 | 英文 | 一句话定义 | 陷阱 |
|---|---|---|---|
| AUC | Area Under ROC Curve | 随机取一正一负，正例得分更高的概率 | 含用户级特征时会退化成「认出谁在学」 |
| **用户内 AUC** | within-user AUC | 只在同一用户的样本对内计算的分辨力 | 本项目用它揭穿了全局 AUC |
| AP | Average Precision | PR 曲线下面积，对少数类更敏感 | 遗忘率仅 8%，AP 天然高，别单独吹 |
| precision@K | — | 选出的 K 个里「真正会遗忘」的比例 | 本项目用它做策略代理指标 |
| **特征组减法** | feature-group ablation | 从全特征集逐组剔除，看 AUC 掉多少 | 比逐组加法更能暴露冗余 |
| 跨用户切分 | user-level split | 训练/测试按用户分组，不共享用户 | 随机切行会造成泄漏 |
| Simpson 悖论 | Simpson's paradox | 分组内趋势与总体趋势方向相反 | 本项目 03 章的核心发现 |
| 选择偏差 | selection bias | 样本进入数据的机制与结果相关 | 调度系统安排的间隔就属于这类 |

---

## 4. 一句话版本（电梯陈述）

> 我用 1,285 万条真实语言学习复习日志，检验了「能不能预测某条知识点会被忘记」。
>
> 结论是基本不能。表面上 AUC 0.7212 看着不错，但拆开发现：**94.7% 由一个特征解释——「这个学习者整体正确率」**。把「谁在学」的信息整体移除后，AUC 掉到 0.6284；只在同一用户内部比较，所有特征的分辨力都落在 0.50 附近（0.4976–0.5148），等于抛硬币。
>
> 三个假设逐个检验：类型差异存在但置信区间大面积重叠、跨语言一半不复现；间隔效应隔一年只有 4.7 个百分点；「模型预测准确」这个结论是 AUC 陷阱。
>
> 唯一站得住的是：**把一条错句练到第二次有 +0.7 到 +1.4 个百分点的增益，第三次之后归零**。
>
> 这不是方法失败，是数据形态失败——调度型日志没有「不复习」的对照组，且序列平均长度只有 1.66，两件事都让遗忘机制无法被识别。

---

**下一步** → `06_证伪与归因.md`
