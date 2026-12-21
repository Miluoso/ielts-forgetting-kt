# 研究重算与自有 IELTS 数据验证执行手册

> 状态：**【当前有效】** 截至 2026-12-21 的重算与验证执行规范；执行尚未开始。

> 状态截至 2026-12-21：工程代码已合并；真实 Dataverse 数据下载、模型重训、时间外推运行、自有 IELTS 日志评估均尚未完成。本文把执行门槛、固定参数和数据格式写成可核对规范，不把待运行写成已完成。

## 1. Dataverse 下载与来源校验

唯一规范数据源：Harvard Dataverse DOI [10.7910/DVN/N8XJME](https://doi.org/10.7910/DVN/N8XJME)。仓库的 `scripts/00_download.py` 已实现版本元数据获取、源文件 checksum/size 验证、解压 CSV SHA-256 和 manifest。

**Dataverse 的 API 通用条款和该 DOI 数据集自己的 Terms 是两层不同的确认。** 使用者必须亲自阅读，不能由脚本或助手代替接受。

1. 在发起任何 Dataverse API 请求前，阅读并接受当前 [API Terms of Use](https://support.dataverse.harvard.edu/harvard-dataverse-api-terms-use) 与 [General Terms of Use](https://support.dataverse.harvard.edu/harvard-dataverse-general-terms-use)，并阅读 [Privacy Policy](https://support.dataverse.harvard.edu/harvard-dataverse-privacy-policy) 和 [Community Norms](https://dataverse.org/best-practices/dataverse-community-norms)。
2. 完成上述阅读后，运行下方第一条命令；它才会请求发布版本元数据，打印版本号、文件名、文件 ID、校验和及 API 可见的条款字段。由于尚未确认该数据集自己的 Terms，它会在下载前停止。
3. 打开 DOI 页面，阅读**准确数字发布版本**对应的 Terms / License / Terms of Access / Guestbook 要求，确认拟议用途被允许。之后用上一步显示的数字版本号固定版本，再运行第二条命令。

```bash
# 仅在亲自阅读并接受上面的 Dataverse API/通用条款，且阅读了隐私政策和社区规范后：
python scripts/00_download.py --confirm-dataverse-api-terms

# 仅在又亲自阅读并确认该数字发布版本的数据集 Terms 允许你的用途后：
python scripts/00_download.py --version <Dataverse发布版本号> \
  --confirm-dataverse-api-terms --accept-dataset-terms
python scripts/01_preprocess.py
```

两个 CLI flag 都是**操作者自我确认**，并非自动法律审查、许可证明或可转让授权。Manifest 会分别记录两层确认的 flag 与时间；不要替别人代勾选。

不要把原始数据、manifest、逐事件 parquet 或模型权重提交到 Git。正式训练前核对 manifest 中 DOI、数字发布版本、文件 ID、源 checksum、下载 SHA-256、解压 CSV SHA-256，以及 preprocessing summary 对相同来源的引用。来源链任一项失败，立即停止训练。

## 2. learner-disjoint L0–L4 重训

在完成下载与预处理后，先训练 AKT-inspired L4，再运行模型阶梯：

```bash
python scripts/20_akt_duolingo.py --epochs 10 --use-hist --skill-mode item --decay 1.0 --tag item_hist
python scripts/39_model_ladder.py
```

产物：`results/model_ladder.json`。L0–L3 使用当前修正后的用户分组交叉拟合特征；L4 只有当 AKT 产物通过当前严格协议校验时才会计入。若 L4 产物被标为 `not_comparable` 或 `not_evaluated`，必须如实呈现，不能拿旧 AKT JSON 补位。

结果报告必须包括：事件数、学习者数、正例率、全局 AUC、within-user AUC、Brier、log-loss、ECE 与可靠性分箱、learner-cluster bootstrap 95% CI。L1–L3 只在严格相同的测试事件行上做 paired bootstrap。L4 的样本映射若不相同，不得伪造 paired 增量区间。

## 3. calendar-time cutoff 已预先冻结（Duolingo L0–L3）

依据公开研究对该 DOI 数据时间覆盖的描述（2013-02-28 至 2013-03-12），本项目预先冻结如下 UTC 分区。该日期依据数据覆盖信息选择，而非模型分数；数字发布版本下载后必须核验实际覆盖。

| 分区 | UTC 时间范围 |
|---|---|
| Train | 2013-03-08 之前 |
| Validation | [2013-03-08, 2013-03-10) |
| Final test | [2013-03-10, 2013-03-13) |

机器可读冻结记录：[`calendar_time_protocol_v1.json`](calendar_time_protocol_v1.json)。

在查看模型分数前，先核验数字版本、UTC 时间覆盖和默认样本门槛。随后原样运行：

```bash
python scripts/54_temporal_model_ladder.py \
  --validation-cutoff 2013-03-08T00:00:00Z \
  --test-cutoff 2013-03-10T00:00:00Z \
  --test-end-cutoff 2013-03-13T00:00:00Z
```

默认门槛为 train / validation / test 各至少 1,000 个可评估事件、每窗至少 100 位学习者、每个分区均含正负标签。**任一门槛失败，就将 v1 记录为 not evaluable；不得看完成绩后移动 cutoff 或放宽同条目历史要求。** 若有充分的数据覆盖理由需要新日期，先提交新的 protocol v2，再训练。

该脚本评估 L0–L3，输出 `results/temporal_model_ladder.json`。当前没有日历时间 L4；不能把 learner-disjoint AKT 的 L4 结果移植成 temporal L4。时间外推必须分别报告 known / unseen learner cohort，且不得与 learner-disjoint 结果合成一个分数。

## 4. 自有 IELTS 日志：数据格式与最小可用分析

模板：[`ielts_review_log_template.csv`](ielts_review_log_template.csv)。一行表示一个学习者对一个错句/知识点的一次实际练习事件。

| 字段 | 要求 |
|---|---|
| `learner_id` | 随机生成的匿名代号，不放真实姓名、邮箱、学校或账号 |
| `item_id` | 稳定的错句/知识点 ID；同一知识点多次复习必须保持一致 |
| `event_ts_utc` | ISO-8601 UTC 时间，例如 `2026-12-21T08:30:00Z` |
| `outcome` | 客观作答是否正确：1 / 0；不能用主观自评分替代 |
| `review_grade` | FSRS 四档自评，可填 1–4；与客观正确率分开保存 |
| `exercise_mode` | 默写、挖空、单选、判断、闪卡等实际题型 |
| `error_category` | 项目现有错误分类；未知时留空，不临时增加类别 |
| `source` | 本地产品、手工录入等来源，便于追溯 |

不要上传含句子正文、姓名、学校、邮箱或其他身份信息的日志。评估脚本应从 `event_ts_utc` 和 `item_id` 重建严格 past-only 历史特征；不要信任 CSV 中预先计算的未来间隔、累计答对率或 mastery 字段。

**N=200–500 是小样本 pilot，不是强泛化证据。** 若数据只有一位学习者，只能做这个人的前瞻/时间外推评估；不能计算 learner-cluster bootstrap，也不能宣称模型泛化到其他学习者。此时只报告点估计，不用事件行 bootstrap 伪造置信区间。若有多位学习者，按学习者分组做时间切分与 learner-cluster bootstrap；无论哪种情况，都不能随机打散事件行。

只使用有客观正确/错误标签的记录评估 AUC、Brier、ECE 和 log-loss。如果日志只有“难 / 中 / 易”自评而没有实际作答结果，就不能把这些自评直接当作真实 recall 标签；需要先明确标签定义并补充可观察的作答结果。

### 4.1 可运行的 IELTS 小样本评估脚本

新增 `scripts/56_ielts_pilot_eval.py`，直接读取上面的匿名 CSV 模板。它只允许模板中的字段，拒绝未知列（例如姓名、邮箱、学校或句子正文）；只使用 `learner_id / item_id / event_ts_utc / outcome`，不会把复习自评分当成正确率标签。

脚本要求显式提供 validation 和 final-test 两个 UTC cutoff；不能在查看成绩后改变 cutoff。它调用项目共享的 `add_causal_temporal_features()` 构造同一时刻严格排除、只读过去事件的历史特征；只评估有同一学习者、同一条目先前记录的 repeat-item 事件。模型为训练期正例率 L0 与带标准化的逻辑回归 L1；L1 超参数固定，先在 validation 报告，再用 train+validation 重拟合，在 final-test 只评估一次。

示例命令的 cutoff 必须替换为**数据收集计划中事先冻结**的 UTC 日期：

```bash
python scripts/56_ielts_pilot_eval.py data/local/ielts_review_log.csv \
  --validation-cutoff <预先冻结的UTC验证截止时间> \
  --test-cutoff <预先冻结的UTC测试截止时间>
```

产物默认为 `results/ielts_pilot_metrics.json`，仅含聚合样本量、cutoff、数据 SHA-256、代码 SHA-256、模型指标和区间，不含 learner ID 或单条复习记录。报告的 N 是 final-test 中符合 repeat-item 目标定义的事件数，另行列出原始日志总行数。输出包括 global AUC 点估计、within-user AUC、Brier、log-loss、10-bin ECE、可靠性分箱，以及学习者聚类 bootstrap 95% 区间与 L1−L0 同事件配对差值。

**推断边界**：global AUC、within-user AUC 和校准指标均使用整学习者 percentile cluster bootstrap；global AUC 通过排序一次、按每次 cluster multiplicity 对正负事件做 tie-aware 加权 concordance 计算，不再用 learner-scalar 近似代替。全局 AUC 区间与 within-user AUC 区间含义不同，须并列报告。只有一个 learner 时，不估计任何跨学习者 cluster CI，只报告该人的点估计；不得用事件行 bootstrap 冒充学习者区间。N=200–500 仍属探索性 pilot，不是确认性学习效果实验。真实 IELTS CSV 尚未提供，因此当前没有 N、AUC、Brier 或 ECE 的真实结果。

## 5. 前 100 次交互：把阈值变成可检验假设

旧的“100 次后切换模型排序”不是已验证阈值。新增的 `scripts/54_temporal_model_ladder.py` 已在日历时间 final-test 中接入**预测层冷启动诊断**，按当前事件前已观察到的学习者历史事件数（`user_events_before + 1`）分为 1–10、11–25、26–50、51–100、101+ 五档。每档报告事件数、学习者数、已知/未见学习者数、正例率；对 L0 训练+验证总体正例率基线与 L1–L3 分别报告 AUC、within-user AUC、Brier、log-loss、ECE、可靠性分箱和学习者聚类 95% 区间，并在同一 final-test 事件行上计算模型相对 L0 的 paired 差值区间。冷启动分箱使用严格过去事件，不读取当前或未来标签。

运行后结果写入 `results/temporal_model_ladder.json:cold_start_history`。为控制分层评估成本，每档采用 500 次学习者聚类 bootstrap（95% percentile interval，固定种子）；整体 final-test 指标仍使用 1,000 次。空档或有效学习者不足时保留 `not_evaluated / not_estimated` 状态，不强行填数。

这只能回答“在公开 Duolingo 轨迹上，模型的预测与校准信号在多少历史事件后开始变得稳定”，不能证明模型排序策略会让学习者记得更久，也不等价于雅思产品里的注册/练习次数。Duolingo 的一条 learner-lexeme session 是一个观测事件，而不是应用用户的一次完整产品交互。

**固定节奏 vs 模型排序的策略效果仍未验证。** 观察性日志没有记录随机分配后的反事实结果，离线回放不能估计两种策略的因果差异。策略层要比较相同时间预算下的延迟保持、错句复发率与复习负担，必须另行设计学习者级随机对照；参与者研究须先完成适用伦理审查与知情同意。没有这些数据时，不能把“100 次”写成硬切换阈值。

在预测区间、校准和最小样本门槛通过前，产品采用固定节奏作为冷启动兜底，模型排序仅作为经验证的辅助信号。

## 5.1 前 100 次固定节奏 vs 模型排序策略试点

新增 [docs/17](17_前100次固定节奏与模型排序随机化试点.md)、[机器可读协议](cold_start_policy_protocol_v1.json)、roster / completed-log CSV 模板和 `scripts/57_cold_start_policy_trial.py`。

- `assign`：在每个 learner × 预定义 randomization block 内，将 learner-item 以固定 seed 平衡分配到 fixed schedule（1/3/7/14 天）或 frozen model ranking。
- `evaluate`：只接纳首次暴露位于前 100 次、每条目仅一次、延迟测验发生在最后一次复习后 6.5–7.5 天的 objective recall 记录；拒绝姓名、邮箱、句子正文等额外列；重算 seed 分配以发现人工改组。
- 主要分析：model-ranked − fixed-schedule 的 7 天延迟回忆率差及区组内双侧随机化检验。多学习者样本另报等权学习者差值与 learner-cluster bootstrap 95% CI；单学习者只作 within-person item-level 结果，不提供跨学习者 CI。
- 这是随机化的 learner-item 探索性比较，不等于整套产品部署到随机学习者的 A/B。相同材料、反馈和预先规定的总学习时间预算是启动试验的必要条件；模型策略必须先通过独立离线验证并冻结版本。

**状态：** 代码与方案已提交到分支；当前没有真实 roster、分组分配或延迟测验数据，不声称试验已执行。

## 6. 当前未完成项

- Dataverse 数据集 Terms 尚未由数据使用者确认；本轮未下载原始文件。
- 尚未使用核验后的真实数据运行 `01_preprocess.py`、`20_akt_duolingo.py`、`39_model_ladder.py` 或 `54_temporal_model_ladder.py`。
- 尚无当前有效的 Duolingo L0–L4 / calendar-time 指标和 bootstrap 区间。
- 尚未收到自有 IELTS 复习日志，目标域指标为空。
- 前 100 次交互的预测可靠性与策略效果尚未验证。

这些空缺不能由 CI 通过、模拟数据、旧结果快照或其他学习者群体的论文指标替代。
