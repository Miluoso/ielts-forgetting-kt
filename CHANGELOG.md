# Changelog

格式：日期 + 可追溯的条目，括号内为 commit（`git show <hash>` 可查）。更早的研究与产品记录见 [docs/HISTORY.md](docs/HISTORY.md)。

## 2026-12-24

### 新增

- 听力模块 v1：听辨体检（10 句 / 五类）、5 条连读微课、部分听写（每轮 5 句、优先短板、覆盖 ≥3 类）；口音按周轮换；独立账本 `kt_listen_v1`，不改复习排期（`928aa20`）
- 证据强制引用解释：`server/explain.py`、`GET /api/why`、复习区「为什么是它」，每条结论带 `cited_event_ids` 并由程序验真（`6f7d70e`）
- 反事实策略沙盘：`scripts/81_counterfactual.py`、数据页 `COUNTERFACTUAL REPLAY` 面板（`089c7b2`）
- 听力报告脚本 `scripts/83_listen_report.py`（`928aa20`）

### 研究 / 协议

- 干扰感知排程：协议 `docs/interference_protocol_v1.json` 与只读脚本 `scripts/82_interference.py`（`761ce45`）
- 一页审计摘要 `docs/24_审计摘要.md`；`scripts/52_verify_readme.py` 增加已撤回数字守卫（`e3346bc`）
- 听力 N-of-1 验证方案与记录模板 `docs/25`、`docs/listen_nof1_template.csv`（`f6f443e`）

### 文档

- README 首屏重排：界面截图、快速开始、文档入口、CI 与许可证徽章；研究章节顺延为 §5–§9
- 新增 `docs/26_用户手册.md`、`docs/27_学习机制.md`、`docs/28_部署.md`、`CONTRIBUTING.md`、`CITATION.cff` 与本文件
- `docs/assets/screenshots/` 增加 5 张界面截图
- 修复学习页「今天的顺序」数字换行与今日页单数文案（`LINE` / `LINES`）

## 2026-12-23

- 错句本与首字母提示（cued recall）（`578febf`）
- 学习流「先看后写」与今日顺序（`7bca9b6`，预览态修正 `f0e641f`）
- 本地在线模式一键启动：静态页 8899 + 账本接口 8765（`f7c8407`）
- 日常汇总脚本 75：扫描导出 → 导入账本 → 汇总 71/72/73（`d237848`）
- 抽查词命中率与完成率、试验臂稳定键与 MDE 标签、抽查数据导出与导入（`02b388d`）
- FSRS 权重校准脚本、产品内排期对照试验开关与评估脚本（`39cf080`）
- 延迟回忆抽查（probe）与回忆率报告脚本（`a7e55dd`）
- 有效性验证决策简报（`1ff811f`）

## 2026-12-21

- 证据账本 SQL 能力演示与 Python 等价对照（`ffcd5f0`）
- 冷启动诊断、AUC 区间、IELTS 小样本 evaluator、Dataverse 条款 preflight（`6da0632`、`5617807`、`f2b1d38`、`4944134`）
- README 口径重写与历史归档（`18dbb48`、`66410c2`、`f8e2150`）

## 更早

研究数字、撤回记录与早期产品迭代见 [docs/HISTORY.md](docs/HISTORY.md)。
