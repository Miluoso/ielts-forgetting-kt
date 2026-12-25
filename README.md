<p align="center">
  <img src="docs/assets/banner.svg" alt="IELTS 错句复习调度" width="100%">
</p>

<p align="center">
  <img src="docs/assets/screenshots/01-today.png" alt="今日页：今天要救的句子" width="100%">
</p>

<p align="center">
  <b>把你自己写错的英语句子，变成每天 10 分钟、并且能被验证记住的复习。</b><br>
  给备考雅思、写得出英文句子但总在同一类地方出错的人。
</p>

<p align="center">
  <a href="https://miluoso.github.io/ielts-forgetting-kt/">在线体验</a> ·
  <a href="docs/26_用户手册.md">用户手册</a> ·
  <a href="docs/27_学习机制.md">学习机制</a> ·
  <a href="docs/28_部署.md">部署</a> ·
  <a href="docs/INDEX.md">文档索引</a> ·
  <a href="https://github.com/Miluoso/ielts-forgetting-kt">GitHub</a>
</p>

<p align="center">
  <a href="https://github.com/Miluoso/ielts-forgetting-kt/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/Miluoso/ielts-forgetting-kt/ci.yml?branch=main&label=CI&style=flat-square" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2f6b3a?style=flat-square" alt="License: MIT"></a>
  <a href="https://github.com/Miluoso/ielts-forgetting-kt/stargazers"><img src="https://img.shields.io/github/stars/Miluoso/ielts-forgetting-kt?style=flat-square&label=Stars&color=9a7b2f" alt="GitHub stars"></a>
  <img src="https://img.shields.io/badge/tests-297-4b6382?style=flat-square" alt="297 tests">
  <img src="https://img.shields.io/badge/FSRS--5-scheduler-2f6b3a?style=flat-square" alt="FSRS-5">
  <img src="https://img.shields.io/badge/local--first-no%20account-9a7b2f?style=flat-square" alt="Local-first, no account">
</p>

<p align="center">
  <a href="https://github.com/Miluoso/ielts-forgetting-kt/stargazers"><b>⭐ 如果它对你的复习有用，请点个 Star</b></a>，让更多备考的人看到它
</p>

**30 秒上手**（任选其一）：

```bash
python -m http.server 8899    # 本地打开 http://localhost:8899
```

或直接打开 [在线体验](https://miluoso.github.io/ielts-forgetting-kt/)。

## 1. 它是什么

- **给谁**：备考雅思、写得出英文句子但总在同一类地方出错的人；每天 10 分钟。
- **练什么**：你自己的错句。先看标准句，再遮住默写，逐词对照，按 0–3 评分。
- **怎么排**：FSRS-5 按评分与间隔计算下次时间；到期复习优先，未学条目不挤占到期队列。
- **听力**：10 句听辨体检（连读 / 弱读 / 吞音 / 同化缩读 / 生词）→ 5 条连读规则 → 部分听写；独立账本，不改复习排期。
- **看得见**：数据页有风险、校准、延迟回忆抽查、排期对照试验与反事实策略回放；复习揭示区的每条「为什么是它」都引用账本 event id，并由程序验真。
- **边界**：单页应用、无账号认证、无云同步；记录在本机 `localStorage`，可选的 FastAPI + SQLite 证据账本仅本机 loopback 使用。

## 2. 场景演示

### 2.1 雅思考生：今天先救哪几句

- **目标人群**：每天愿意练 10 分钟、已经写过一些英文句子的雅思考生。
- **步骤**：打开「今日」→ 点「开始学习 →」→ 按学习页顺序：① 到期复习 ② 新学（先看标准句 → 遮住默写 → 逐词对照）③ 抽查 ④ 听力 → 默写提交后按 0–3 评分。
- **画面**：

<table>
  <tr>
    <td width="50%"><img src="docs/assets/screenshots/01-today.png" alt="今日页：到期数量与入口"></td>
    <td width="50%"><img src="docs/assets/screenshots/02-learn.png" alt="学习页：今日顺序与主题格"></td>
  </tr>
</table>

- **首次成功结果**：今日页显示今天到期的句数（截图示例为 1）与四个入口；学习页顶部列出今天的四步顺序，下面按待学数量排出主题格（截图示例：待学 160 句）。

### 2.2 听力总听不清：先把声音拆开

- **目标人群**：单词认识、连起来听不清的考生（连读、弱读、吞音、同化缩读、生词读音）。
- **步骤**：今日 → 「练听力」→ 听辨体检 10 句 → 连读微课 5 条规则（点「听」）→ 部分听写：整句听，只填被遮住的 2–3 个词 → 提交后看连读标注与一句「为什么漏」。
- **画面**：

<p align="center"><img src="docs/assets/screenshots/03-listen.png" alt="听力页：听辨体检、连读微课、部分听写" width="90%"></p>

- **首次成功结果**：顶部显示本周口音（截图示例 en-AU，按周在 GB→AU→CA→IE 轮换）；三个卡片依次是体检、5 条规则、部分听写；体检后给出五类正确率与当前短板。

### 2.3 想确认「是不是真的记住了」：抽查、证据与回放

- **目标人群**：想看到量化证据的学习者，以及验证记忆机制的研究者。
- **步骤**：数据页 → 延迟回忆抽查（每天最多 3 条、7 天窗口、只测不教、不改排期）→ 设置里「导出抽查数据」→ 跑报告；想看策略差异时打开数据页「COUNTERFACTUAL REPLAY」或在本地跑 `python scripts/81_counterfactual.py`。
- **画面**：

<p align="center"><img src="docs/assets/screenshots/05-counterfactual.png" alt="数据页：反事实策略回放" width="90%"></p>

- **首次成功结果**：抽查写入独立日志与账本（不改 FSRS 状态）；`scripts/75_daily_report.py` 汇总回忆率、词命中率、预测校准与完成率；反事实面板按 10% / 25% / 40% 预算并排显示 5 种策略的命中率与 95% CI（截图：预算 10%，K = 1,233 次，12,329 行 / 3,682 用户）。

> ⭐ 三个场景里有你用得上的？[点个 Star](https://github.com/Miluoso/ielts-forgetting-kt/stargazers) 支持继续更新。

## 3. 快速开始

**在线**：https://miluoso.github.io/ielts-forgetting-kt/

**本地（零依赖，核心复习可用）**：

```bash
python -m http.server 8899
# 浏览器打开 http://localhost:8899
```

核心复习功能无后端即可使用；OCR、XLSX 与云端 AI 按各自依赖启用。

**把复习与抽查自动记入本机账本**：

```bash
python -m pip install -r requirements-server.txt
python scripts/76_serve_local.py
# 静态页 8899 + 账本接口 8765；判分、抽查与试验开关自动写入 server/evidence.sqlite3
python scripts/75_daily_report.py            # 汇总账本内全部学习者的 71/72/73 结果
```

**导出与回传**：设置 → `export backup` 导出全部本机数据；设置 → `导出抽查数据` 生成抽查文件（落在 Downloads），再跑 `python scripts/75_daily_report.py`；听力报告用 `python scripts/83_listen_report.py --file <备份.json>`。

跑起来了？欢迎回 [GitHub](https://github.com/Miluoso/ielts-forgetting-kt) [点个 Star](https://github.com/Miluoso/ielts-forgetting-kt/stargazers)；遇到问题直接开 [Issue](https://github.com/Miluoso/ielts-forgetting-kt/issues)。

## 4. 文档

| 文档 | 内容 |
|---|---|
| [docs/26_用户手册.md](docs/26_用户手册.md) | 每天 10 分钟怎么用：学习流、复习、听力、抽查、导出与报告 |
| [docs/27_学习机制.md](docs/27_学习机制.md) | FSRS-5 状态与评分映射、队列规则、抽查与对照试验、听力 7 处修订 |
| [docs/28_部署.md](docs/28_部署.md) | GitHub Pages、本地静态、本地账本、Docker、环境变量与数据位置 |
| [docs/INDEX.md](docs/INDEX.md) | 全部文档的状态、结论与阅读顺序 |
| [docs/24_审计摘要.md](docs/24_审计摘要.md) | 当前有效结果与已撤回记录一页摘要 |
| [docs/18_有效性验证决策简报.md](docs/18_有效性验证决策简报.md) | 10 分钟决策版：先做测量闭环，暂不投模型 |

文档读完，如果省了你的时间：[点个 Star](https://github.com/Miluoso/ielts-forgetting-kt/stargazers)，让这些材料更容易被找到。

## 5. 当前有效结果

> **预测模型性能：暂无当前有效数字。** 旧快照中的 AUC 已撤回（原因见 §7.2），不作为当前成绩。下表只列有产物出处、当前仍成立的数值；各数值已于 2026-12-21 在本仓库重跑脚本核对，产物与 `results/` 一致。

**描述性结果**：在 Duolingo 13M 复习日志（8,446,006 条可建模记录）上，四种衰减函数拟合的最优解是一条水平线（加权 RMSE 0.0104，保留率 0.9169）；聚合层面「间隔越久越容易忘」主要来自卡片难度混杂——同一张卡片内间隔中位 0.07 → 5.07 天（约 70 倍）只下降 1.28pp，熟练度层间差 10.2pp 是层内间隔效应（最大 4.7pp）的 2.2 倍。

| 指标 | 数值 | 条件 / 数据集 | 95% CI | 来源 |
|---|---|---|---|---|
| 数据规模 | 原始 12,854,226 行 → 清洗 8,553,715 → 可建模 8,446,006；有可建模事件的学习者 82,182 / 20,533（训练 / 测试） | Duolingo HLR 13M，清洗规则见 [docs/02](docs/02_数据与特征.md) §2–3 | —（总体计数） | 自跑：`scripts/01_preprocess.py` → `results/summary_duolingo.json` |
| 衰减函数拟合 | 常数线加权 RMSE **0.0104**（保留率 0.9169）；对数 0.0310、幂律 0.0328、指数 0.0740、艾宾浩斯 0.7673 | 21 个入拟合分桶（候选 25 段，每桶 ≥500 条，桶内中位间隔 0.011–401 天），样本加权 | 不适用（拟合优度） | 自跑：`scripts/31_forgetting_fit.py` → `results/forgetting_fit.json`；2026-12-21 复跑一致 |
| 卡片内配对 | 1,698,883 对；短间隔 0.9211（中位 0.07 天）vs 长间隔 0.9084（中位 5.07 天），差 **−1.28pp** | 同一 (学习者, 知识点) 组内取最短与最长间隔 | 未计算 | 自跑：`scripts/32_gap_within_item.py` → `results/gap_within_item.json`；2026-12-21 复跑一致 |
| 熟练度分层 | 层间差 **10.2pp**（≤6h 档）；层内间隔效应最大 4.7pp（95–100% 层），比值 2.2× | 3,499 个知识点（≥200 事件），熟练度用留一法定义 | 未计算 | 自跑：`scripts/33_forgetting_layers.py` → `results/forgetting_layers.json`、`results/heterogeneity.json`；2026-12-21 复跑一致 |
| 单条预测（learner-disjoint / calendar-time） | 无当前有效 AUC / Brier / ECE | 需在修正协议与独立测试集上重训，见 [docs/16](docs/16_研究重算与自有IELTS数据验证执行手册.md) | — | 待重训 |
| 真实 IELTS 错句复习效果 | 未验证 | 匿名日志模板与小样本时序评估脚本已准备；尚无真实日志 | — | 未测 |

**引用对照（非自跑）**：艾宾浩斯教科书曲线 `exp(-t/1.25)`（1 天后保留约 45%，Ebbinghaus 1885）；AKT 原论文在 ASSISTments 报告 AUC 0.7702（Ghosh et al., KDD 2020）。本仓库的 AKT-inspired 变体在 ASSISTments 的历史最佳验证 AUC 为 0.7342，属旧快照，不列入有效结果。

## 6. 方法与数据

### 6.1 数据来源与规模

规范数据源是 Harvard Dataverse 的 Duolingo Half-Life Regression 数据集（[DOI 10.7910/DVN/N8XJME](https://doi.org/10.7910/DVN/N8XJME)，Settles & Meeder 2016）。`scripts/00_download.py` 校验发布版本、文件 ID、源校验和与解压 CSV 的 SHA-256，并写出本地 provenance manifest。数据覆盖 2013 年前后的公开学习记录：12,854,226 行原始 trace，清洗后 8,553,715 行，可建模 8,446,006 行。

下载器先要求 API 条款确认，确认前不会发出 Dataverse API 请求；随后读取元数据，但仍需另行审阅具体发布版本的 dataset Terms 才会下载。两个开关是操作者自我确认，不代表助手代为接受，详见 [DATA_POLICY.md](DATA_POLICY.md) 与 [docs/16](docs/16_研究重算与自有IELTS数据验证执行手册.md)。

标签 `p_recall` 是「该会话内该词答对的比例」，不是单次延迟回忆；按 0.5 二值化会把部分正确的会话记为记住，稀释遗忘率（[docs/02](docs/02_数据与特征.md) §2）。

### 6.2 分析口径

- **描述性分析**：间隔 → 保留率分桶后，用常数线、对数、幂律、指数四种形式加权拟合（`scripts/31`）；再做组内配对（`scripts/32`）与熟练度分层（`scripts/33`），控制卡片难度混杂。
- **预测建模**：第一版为 13 特征 LR / GBDT（`scripts/03_baseline.py`）；第二版为按学习者分组的序列模型（`src/akt_model.py` 是 AKT-inspired 单头因果注意力变体，不是 canonical AKT）。
- **时间外推**：calendar-time v1 切分预先冻结——validation cutoff `2013-03-08T00:00:00Z`，final-test `2013-03-10T00:00:00Z` 至 `2013-03-13T00:00:00Z`，不得事后移动（[docs/16](docs/16_研究重算与自有IELTS数据验证执行手册.md)）。
- **冷启动诊断**：`scripts/54_temporal_model_ladder.py` 在时间外推 final-test 中按历史事件数报告 1–10、11–25、26–50、51–100、101+ 五档预测质量，并与 L0 总体发生率基线做同事件配对比较；这是预测可靠性诊断，不是固定节奏 vs 模型排序的因果 A/B。真实数据未跑，尚无冷启动性能数字。
- **冷启动策略试点**：`scripts/57_cold_start_policy_trial.py` 已提供前 100 次条目级区组随机分配、7 天延迟回忆结果评估与区组随机化检验；这是探索性 learner-item 试点，不等于整套产品的 learner-level A/B。模型策略必须先冻结并通过独立离线验证；真实试验尚未执行。方案见 [docs/17](docs/17_前100次固定节奏与模型排序随机化试点.md)。
- **IELTS 小样本复测**：`scripts/56_ielts_pilot_eval.py` 读取匿名日志模板，要求事先冻结 UTC cutoff，使用严格 past-only 特征，对 L0 发生率基线和 L1 逻辑回归报告 AUC / Brier / ECE 与学习者聚类区间。真实日志尚未提供，因此当前没有 N 或实测成绩（细节见 [docs/16](docs/16_研究重算与自有IELTS数据验证执行手册.md)）。
- **产品**：单页 HTML/CSS/JS 四栏应用，排期内核 FSRS-5；数据页提供延迟回忆抽查（`probe`）：每天最多 3 条、只测不教、不写入复习记录也不改变排期，结果写入独立抽查日志与账本；`scripts/71_retention_report.py` 汇总回忆率、词命中率、预测校准与抽查完成率；设置面板「导出抽查数据」生成只含编号、时间、0/1 与命中词数的 JSON，`scripts/74_ingest_probe_export.py` 可幂等导入账本。设置面板提供排期对照试验开关（默认关闭，键 `kt_trial_v1`），开启后新条目按 `user_id|条目文本键|seed` 哈希 50/50 分到固定间隔（1/3/7/14 天）或当前队列，由 `scripts/73_trial_eval.py` 评估并输出 MDE。可选 FastAPI / SQLite 证据账本仅本地 loopback 使用，无账号认证，`user_id` 只是分区键。账本查询见 `analyses/sql_capability.sql`（窗口函数序列分析、JSON 提取、条件聚合、EXPLAIN 索引验证），与 Python 路径的等价对照见 `results/sql_vs_python.md`；FSRS 状态转移仍在 Python。

### 6.3 合规与版权

分级与依据写在 [DATA_POLICY.md](DATA_POLICY.md)，隐私边界见 [PRIVACY.md](PRIVACY.md)。

| 内容 | 版权 / 条款 | 是否入库 |
|---|---|---|
| Duolingo HLR 原始数据、逐事件文件、manifest、模型权重 | 以 DOI 记录当前版本的 Terms 为准；本项目不判定具体许可 | 不入库（`.gitignore`） |
| `results/` 聚合指标、`figures/` 统计图、`results/error_typology.csv`（仅 lexeme 哈希与语法类别，无学习者字段） | 公开数据衍生的聚合产物 | 入库 |
| 雅思真题（剑 10–21）、Band 9 范文、中式表达对照库原文 | 受版权保护或作者自有 | 绝不入库 |
| 本地学习记录 | 文本只留 SHA-256 前 16 位指纹，`user_id` 为假名化键 | 本地 SQLite，不入库 |

## 7. 评估与证伪

### 7.1 指标与区间

- **区分度**：ROC-AUC（全局）与**学习者内 AUC**（同一学习者内部比较正负预测排序，须区分 pair-weighted 与 learner-macro 两种聚合）。全局 AUC 会把「不同学习者之间的水平差」与「同一学习者内部的排序」混在一起，第一版的失败正来自这里。
- **概率质量**：Brier、log-loss、ECE 与可靠性分箱，分箱须连同样本量和实测命中率解释。全局 AUC 也已加入 exact tie-aware learner-cluster percentile bootstrap 95% CI；bootstrap 对整位学习者重采样，不把事件行视为独立样本。
- **区间**：以学习者为 cluster 重采样；模型间比较只在完全相同的测试事件行上做 paired bootstrap。事件行不能当独立样本。

### 7.2 证伪与撤回记录

| 结论 | 结果 | 教训 |
|---|---|---|
| 13 特征 GBDT 全局 AUC 0.7212（第一版） | 单特征 `user_succ_rate_before` 已达 0.6833（94.7%）；学习者内 AUC 0.4976–0.5148 ≈ 抛硬币；2026-12-21 按学习者分组交叉拟合复跑一致 | 全局 AUC 主要度量「谁在学」，不是「哪条会忘」 |
| 序列单元取 (学习者, 知识点) | 平均序列长度 1.66（中位 1.0，仅 39.7% 位置有同 item 历史），模型失效；改按学习者分组后平均长度 82.6、P90 205，90.05% 位置有同 skill 历史，序列建模才可用 | 序列定义比模型结构更决定成败 |
| **已撤回**：旧快照全局 AUC 0.7027、学习者内 AUC 0.6062（AKT-inspired 变体） | 撤回原因：checkpoint 由测试集选定；模型阶梯用全训练标签拟合 item prior 后回填训练行（审计见 docs/11 §8–9，2026-12-17；2026-12-21 撤回为当前结果） | 非独立测试证据；新协议见 [docs/16](docs/16_研究重算与自有IELTS数据验证执行手册.md) |
| **已撤回**：间隔注入是否有效的旧对照（0.7027 vs 关闭间隔 0.7025） | 同属旧快照；新协议下需重训 L4 后再测，当前无结论 | 旧快照不足以判定 H2 成立与否 |
| 静态特征加时间窗是主要增量（ΔAUC +0.1322） | 逐组剔除后归零：时间窗成功率与学习者级特征高度冗余 | 加法消融看不出的冗余，逐组减法会暴露 |
| 聚合曲线显示明显遗忘 | 组内配对后仅 −1.28pp；层间差 10.2pp（≤6h 档，其余档 8.8–12.6pp）是层内效应上限 4.7pp 的 2.2 倍 | 调度型日志里间隔与难度绑定，聚合效应主要是混杂 |
| 排期收益（命中率口径） | 换用「30 天后平均可提取性 R」重测：规模 50 条 / 每天 5 条时 +13.2pp；规模 1000 条 / 每天 5 条时仅 +0.3pp；「按到期才复习」在 500 条时低于随机 0.157 | 指标选错会让结论差一个数量级 |
| `p_recall > 0.5` 视为记住 | 该标签是会话内聚合正确率，`p_recall = 0.9` 仍可能答错 1 次 | 标签定义先于建模 |

## 8. 研究复现

### 8.1 复现研究结果

```bash
# 先亲自阅读并接受 Dataverse API/General Terms，并阅读 Privacy Policy 与 Community Norms
python scripts/00_download.py --confirm-dataverse-api-terms
# 再亲自查看并接受准确发布版本的数据集 Terms，固定数字版本后下载
python scripts/00_download.py --version <numeric-version> \
  --confirm-dataverse-api-terms --accept-dataset-terms
python scripts/01_preprocess.py
python scripts/31_forgetting_fit.py                        # → results/forgetting_fit.json
python scripts/32_gap_within_item.py                       # → results/gap_within_item.json
python scripts/33_forgetting_layers.py                     # → figures/forgetting_by_mastery.png
python scripts/52_verify_readme.py                         # 复核历史归档中每个数字的出处
python scripts/70_sql_demos.py                             # SQL 能力演示与 Python 等价对照
python scripts/71_retention_report.py                      # 延迟回忆抽查：回忆率、校准与覆盖率
python scripts/72_calibrate_fsrs.py                        # FSRS 权重校准：留出段 Brier/log-loss/ECE/AUC
python scripts/73_trial_eval.py                            # 排期对照试验：两臂回忆率、差值、置换检验
python scripts/74_ingest_probe_export.py --file ~/Downloads/ielts-probe-<日期>.json  # 导入产品导出的抽查数据
python scripts/75_daily_report.py                         # 导入下载目录里的导出并汇总 71/72/73
python scripts/76_serve_local.py                          # 本地在线模式：静态页 8899 + 账本接口 8765
python scripts/80_verify_explanations.py                  # 证据解释验真（正例 + 阴性对照）
python scripts/81_counterfactual.py                       # 反事实策略回放 → results/counterfactual.json
python scripts/82_interference.py                         # 干扰排程准实验（协议见 docs/23）
python scripts/83_listen_report.py --file <备份.json>     # 听力模块报告
# 自有 IELTS 日志验证（请传入本地匿名 CSV，cutoff 必须预先冻结）
python scripts/56_ielts_pilot_eval.py data/local/ielts_review_log.csv \\
  --validation-cutoff <预先冻结的UTC验证截止时间> \\
  --test-cutoff <预先冻结的UTC测试截止时间>
```

预测模型重训（修正协议）、calendar-time 实验与 IELTS 小样本复测见 [docs/16](docs/16_研究重算与自有IELTS数据验证执行手册.md)；前 100 次策略试点见 [docs/17](docs/17_前100次固定节奏与模型排序随机化试点.md)；学习流顺序与「先看后写」的文献依据见 [docs/19](docs/19_学习流设计证据.md)；听力模块的设计依据、证据表与数据字典见 [docs/20](docs/20_听力模块与证据.md)；证据解释见 [docs/21](docs/21_证据解释与验真.md)；反事实回放见 [docs/22](docs/22_反事实沙盘与策略回放.md)。原始数据、逐事件文件与权重留在本地，不入库。

### 8.2 目录结构

```
assets/     单页应用源文件（app_v10_source.html、app.css、app.js）→ scripts/44_publish_app.py → index.html
src/        特征与 AKT-inspired 模型
scripts/    00–83 编号脚本：下载、清洗、EDA、基线、序列模型、审计、发布、报告
results/    聚合指标 JSON/CSV（历史产物，状态见 docs/INDEX.md）
figures/    聚合统计图
docs/       文档导航 docs/INDEX.md；用户手册/学习机制/部署 26–28；历史 docs/HISTORY.md；研究协议 docs/12、docs/16
tests/      297 项 unittest（CI 在 .github/workflows/ci.yml 运行）
archive/ models/ server/ tools/   本地模型产物、可选本地 API 与辅助工具
```

### 8.3 自动化检查

CI（`.github/workflows/ci.yml`）运行 297 项单元/跨层测试、`scripts/53_smoke.py`、`scripts/52_verify_readme.py` 与发布 HTML 一致性检查；2026-12-21 的提交在 Actions 上通过，实时状态见仓库 Actions 页。真实 iOS/Android、Safari/Firefox、读屏与人工视觉走查尚未完成。

## 9. 详细历史

全部历史研究数字、撤回记录、设计过程与完整产品说明归档在 [docs/HISTORY.md](docs/HISTORY.md)；对外一页摘要（当前有效结果 + 已撤回记录）见 [docs/24](docs/24_审计摘要.md)；文档状态总表与阅读顺序见 [docs/INDEX.md](docs/INDEX.md)。

如果这个项目帮到你：[点个 Star](https://github.com/Miluoso/ielts-forgetting-kt/stargazers) · [提 Issue](https://github.com/Miluoso/ielts-forgetting-kt/issues) · 参与贡献见 [CONTRIBUTING.md](CONTRIBUTING.md)。
