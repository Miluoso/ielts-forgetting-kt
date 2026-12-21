# SQL 与 Python 路径对照

样本：合成事件 24 条 / 5 个知识点 / 1 个学习者；临时库，运行后删除。
生成：`python scripts/70_sql_demos.py`；查询：`analyses/sql_capability.sql`。

| 对照项 | SQL | Python | 一致 |
|---|---|---|---|
| 事件分布（事件类型 × 严重度） | 4 组 | 4 组 | 是 |
| 成本看板（calls / tokens / usd） | 3 / 4000 / 0.0048 | 3 / 4000 / 0.0048 | 是 |
| 复习间隔序列（LAG，间隔天数） | 15 行 | 15 行 | 是 |
| 每个知识点最新状态（ROW_NUMBER top-1） | 5 行 | 5 行 | 是 |
| 累计复习次数（窗口帧） | 20 行 | 20 行 | 是 |
| JSON 提取 cat_seed | 12 行 | 12 行 | 是 |
| 按天成本趋势（unixepoch） | 2 天 | 2 天 | 是 |
| grade 分布透视（条件聚合） | 5 行 | 5 行 | 是 |
| SQL 间隔 → step() → 与 replay() 最终状态 | 5/5 一致 | 5 个知识点 | 是 |
| EXPLAIN QUERY PLAN 使用 ix_ev_user_item | 是 | — | 是 |

## EXPLAIN QUERY PLAN（replay_rows）

```text
4 0 0 SEARCH events USING INDEX ix_ev_user_item (user_id=? AND item_id=?)
```

结论：10/10 项一致；SQL 负责取数与序列聚合，FSRS 状态转移仍在 Python（`server/fsrs.py`）。
