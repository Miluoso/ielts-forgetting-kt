# results 索引

每个文件都能对应到一个脚本，删了可以重跑。命名规则：`<主题>.json`，
同一个主题的多个配置用后缀区分（`_mono` / `_item` / `_cat`）。

| 文件 | 生成脚本 | 这份数据说明什么 |
|---|---|---|
| `forgetting_fit.json` | `31_forgetting_fit.py` | 四种衰减函数拟合，常数线最优（加权 RMSE 0.0104） |
| `gap_within_item.json` | `32_gap_within_item.py` | 同卡片内间隔配对，169 万对，差 −1.28pp |
| `forgetting_layers.json` | `33_forgetting_layers.py` | 按熟练度分层，层间 10.2pp vs 层内 4.7pp |
| `forgetting_params.json` | `31_*` / `32_*` | 分桶后的拟合参数明细 |
| `heterogeneity.json` / `heterogeneity_by_item.csv` | `33_*` | 每条内容的遗忘异质性 |
| `type_forgetting.json` | `33_*` | 按语法类型拆的遗忘率 |
| `mastery_curve.json` | `33_*` | 熟练度分档的保留率曲线 |
| `empirical_risk_by_type.json` | `33_*` | 页面风险表的数据源（类别 × 次数 × 正确率） |
| `prescription_table.csv` | `33_*` | 5 类处方（nature / interval / action / drill） |
| | | |
| `model_ladder.json` | `39_model_ladder.py` | 五层模型 L0–L4，时间窗增量 −0.0001 |
| `hlr.json` | `38_hlr.py` | 半衰期回归 vs 常数预测，HLR 更差 0.0004 |
| `akt_duolingo_*.json` | `20_akt_duolingo.py` | AKT 各种配置（item / cat / gap / decay） |
| `akt_f1.json` | `37_f1.py` | F1 = 0.9567，与全判正例相同 |
| `ablation.json` / `ablation.csv` | `22_ablation.py` | 特征消融 |
| `baseline_metrics.json` | `21_baselines.py` | 传统基线（BKT / DKT / SAKT） |
| | | |
| `attention_pareto.json` | `43_attention_pareto.py` | 四档 decay 的精度–可解释性前沿 |
| `attention_utility.json` | `41_attention_utility.py` | 单档注意力效用（同知识点倍数） |
| `case_studies.json` / `.md` | `36_case_studies.py` | 三个真实预测案例 + 同知识点覆盖率 |
| `failure_analysis.json` | `40_failure_analysis.py` | 三张失败表（活跃度 / 召回 / 顺序扰动） |
| | | |
| `scheduling_value.json` | `47_scheduling_value.py` | 各排期策略 30 天后的平均可提取性 |
| `queue_threshold.json` | `49_queue_threshold.py` | 新内容基准值 0.4–1.0 扫描 |
| `strategy_simulation.json` / `.csv` | `30_strategy_sim.py` | 固定预算下的排程命中率（旧口径） |
| | | |
| `auc_decomposition*.json` | `23_*` | AUC 分解与交叉验证 |
| `calibration_check.json` | `24_*` | 校准曲线 |
| `grid_diagnosis.json` | `25_*` | 分桶诊断 |
| `sequence_diagnosis.json` | `26_*` | 序列长度诊断 |
| `relative_importance.json` | `22_*` | 特征相对重要性 |
| `summary_duolingo.json` | `20_*` | 训练汇总 |
| `typology_summary.json` | `34_*` | 170 条语料的类型统计 |
| `error_classifier.json` | `35_*` | 错误分类器 LOO 0.4353（已放弃该路线） |
| `error_typology.csv` | `34_*` | 语料明细（含 bad / good / 标签） |
| | | |
| `sample_revlog.csv` | `34_sample_revlog.py` | demo 用的样例数据（12,329 条） |

## 命名约定

- `_mono` / `_mono03` / `_mono06` —— 注意力距离惩罚 decay = 1.0 / 0.3 / 0.6
- `_item` —— 按知识点建模；`_cat` —— 加语法类型嵌入
- `_hist` —— 带历史特征；`_nogap` —— 不带间隔特征
- `_big` —— 更大训练集

## 关于体积

`akt_attention_sample.npy`（156KB）是注意力采样的中间产物，不进仓库，重跑
`41_attention_utility.py` 会重新生成。`error_typology.csv` 和
`heterogeneity_by_item.csv` 是明细数据，保留是因为文档里引用了具体的类别数字。
