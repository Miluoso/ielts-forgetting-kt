# results 索引

> **状态（2026-12-20）**：本目录中的模型与统计文件主要是历史实验快照。修正后的 learner-disjoint / calendar-time 协议尚未在已核验的原始数据上重训；尤其 `model_ladder.json`、`akt_*.json`、`baseline_metrics.json` 等旧结果不能作为当前有效 held-out 性能或模型排名。脚本名表示历史生成来源，不表示产物已由当前协议重算。

每个文件都能对应到一个脚本，删了可以重跑。命名规则：`<主题>.json`，
同一个主题的多个配置用后缀区分（`_mono` / `_item` / `_cat`）。

| 文件 | 生成脚本 | 这份数据说明什么 |
|---|---|---|
| `forgetting_fit.json` | `31_forgetting_fit.py` | 四种衰减函数拟合，常数线最优（加权 RMSE 0.0104） |
| `gap_within_item.json` | `32_gap_within_item.py` | 同卡片内间隔配对，169 万对，差 −1.28pp |
| `forgetting_layers.json` | `33_forgetting_layers.py` | 按熟练度分层，层间 10.2pp vs 层内 4.7pp |
| `forgetting_params.json` | `11_forgetting_params.py` | 分桶后的拟合参数明细 |
| `heterogeneity.json` / `heterogeneity_by_item.csv` | `05_heterogeneity.py` | 每条内容的遗忘异质性 |
| `type_forgetting.json` | `13_type_forgetting.py` | 按语法类型拆的遗忘率 |
| `mastery_curve.json` | `15_mastery_curve.py` | 熟练度分档的保留率曲线 |
| `empirical_risk_by_type.json` | `33_forgetting_layers.py` | 页面风险表的数据源（类别 × 次数 × 正确率） |
| `prescription_table.csv` | `06_prescribe.py` | 5 类处方（nature / interval / action / drill） |
| | | |
| `model_ladder.json` | `39_model_ladder.py` | 旧版五层模型 L0–L4 历史快照，L3−L2 AUC = −0.0003；受已审计的泄漏问题影响，不作为当前有效性能证据 |
| `hlr.json` | `38_hlr.py` | 半衰期回归 vs 常数预测，HLR 更差 0.0004 |
| `akt_duolingo_*.json` | `20_akt_duolingo.py` | AKT 各种配置（item / cat / gap / decay） |
| `akt_f1.json` | `37_f1.py` | F1 = 0.9567，与全判正例相同 |
| `ablation.json` / `ablation.csv` | `02_ablation.py` | 特征消融 |
| `baseline_metrics.json` | `03_baselines.py` | 传统基线（BKT / DKT / SAKT） |
| | | |
| `attention_pareto.json` | `43_attention_pareto.py` | 四档 decay 的精度–可解释性前沿 |
| `attention_utility.json` | `41_attention_utility.py` | 单档注意力效用（同知识点倍数） |
| `case_studies.json` / `.md` | `36_case_studies.py` | 三个真实预测案例 + 同知识点覆盖率 |
| `failure_analysis.json` | `40_failure_analysis.py` | 三张失败表（活跃度 / 召回 / 顺序扰动） |
| | | |
| `scheduling_value.json` | `47_scheduling_value.py` | 各排期策略 30 天后的平均可提取性 |
| `queue_threshold.json` | `49_queue_threshold.py` | 新内容基准值 0.4–1.0 扫描 |
| `strategy_simulation.json` / `.csv` | `09_strategy_sim.py` | 固定预算下的排程命中率 |
| | | |
| `auc_decomposition*.json` | `16_auc_decomposition.py` / `17_verify_auc_cv.py` | AUC 分解与交叉验证 |
| `calibration_check.json` | `24_calibration.py` | 校准曲线 |
| `grid_diagnosis.json` | `25_grid_diagnosis.py` | 分桶诊断 |
| `sequence_diagnosis.json` | `27_sequence_diagnosis.py` | 序列长度诊断 |
| `relative_importance.json` | `14_relative_importance.py` | 特征相对重要性 |
| `summary_duolingo.json` | `01_preprocess.py` | 清洗与切分汇总 |
| `typology_summary.json` | `12_error_typology.py` | 170 条语料的类型统计 |
| `error_classifier.json` | `28_error_classifier.py` | 错误分类器 LOO 0.4353（已放弃该路线） |
| `error_typology.csv` | `12_error_typology.py` | 语料明细（含 bad / good / 标签） |
| | | |
| `sample_revlog.csv` | `34_sample_revlog.py` | 演示用样例数据（12,329 条） |

## 命名约定

- `_mono` / `_mono03` / `_mono06` —— 注意力距离惩罚 decay = 1.0 / 0.3 / 0.6
- `_item` —— 按知识点建模；`_cat` —— 加语法类型嵌入
- `_hist` —— 带历史特征；`_nogap` —— 不带间隔特征
- `_big` —— 更大训练集

## 关于体积

`akt_attention_sample.npy`（156KB）是注意力采样的中间产物，不进仓库，重跑
`41_attention_utility.py` 会重新生成。`error_typology.csv` 和
`heterogeneity_by_item.csv` 是明细数据，保留是因为文档里引用了具体的类别数字。

## 消融与诊断的中间产物

| 文件 | 用途 |
|---|---|
| `akt_duolingo_final.json` | AKT 主结果（含历史、按条目建模） |
| `akt_duolingo_nogap.json` | 去掉历史间隔特征的对照组 |
| `akt_duolingo_item_hist.json` | 按条目 + 历史序列 |
| `akt_duolingo_item_hist_nogap.json` | 按条目 + 历史序列，去间隔 |
| `akt_duolingo_item_cat.json` | 按条目 + 类别 |
| `akt_duolingo_cat_hist.json` | 按类别 + 历史序列 |
| `akt_duolingo_mono.json` | 单调注意力，decay = 1.0 |
| `akt_duolingo_mono03.json` | 单调注意力，decay = 0.3 |
| `akt_duolingo_mono06.json` | 单调注意力，decay = 0.6 |
| `attention_kt.json` | 自实现注意力模型的对照结果 |
| `akt_assistments.json` | ASSISTments 数据集上的外部校验 |
| `auc_decomposition.json` | AUC 按层分解 |
| `auc_decomposition_cv.json` | 上述分解的交叉验证版本 |
| `case_studies.md` | 学习者个案（`case_studies.json` 的可读版） |
| `strategy_simulation.csv` | 四种排期策略的逐点结果（`strategy_simulation.json` 的表格版） |

其中 `akt_duolingo_mono*.json` 四档对应注意力 decay 0.0 / 0.3 / 0.6 / 1.0，
支撑「单调衰减精度最高但可解释性最弱」的权衡结论。
