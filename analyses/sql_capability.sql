-- ielts-forgetting-kt · SQL 能力清单
-- 目标库：server/evidence_bus.py 定义的 events / session_state / cost_ledger
-- 约定：ts 为毫秒时间戳（/86400000 → 天，/1000 → unix 秒）；payload 为 JSON 文本；
--       :uid 与 :item 为命名参数占位符，由 scripts/70_sql_demos.py 绑定。
-- 执行方式：python scripts/70_sql_demos.py（临时库合成数据，运行后删除）

-- @query: event_distribution
-- L1 复合分组 + 布尔求和：事件类型 × 严重度，memory_events 统计进入 FSRS 的事件数。
SELECT event_type,
       severity,
       COUNT(*) AS n,
       SUM(feeds_fsrs) AS memory_events
FROM events
WHERE user_id = :uid
GROUP BY event_type, severity
ORDER BY n DESC, event_type, severity;

-- @query: cost_summary
-- L1 成本看板：与 evidence_bus.cost_summary() 等价，原本就是 SQL。
SELECT COUNT(*) AS calls,
       COALESCE(SUM(tokens), 0) AS tokens,
       ROUND(COALESCE(SUM(usd), 0), 4) AS usd
FROM cost_ledger
WHERE user_id = :uid;

-- @query: rep_gap_days
-- L2 复习序列与间隔：CTE + ROW_NUMBER + LAG，一次扫描得出每次复习的间隔天数。
WITH seq AS (
  SELECT item_id,
         ts,
         grade,
         ROW_NUMBER() OVER (PARTITION BY item_id ORDER BY ts, id) AS rep_no,
         LAG(ts) OVER (PARTITION BY item_id ORDER BY ts, id) AS prev_ts
  FROM events
  WHERE user_id = :uid AND feeds_fsrs = 1
)
SELECT item_id,
       rep_no,
       grade,
       (ts - prev_ts) / 86400000.0 AS gap_days,
       ts
FROM seq
WHERE prev_ts IS NOT NULL
ORDER BY item_id, rep_no;

-- @query: latest_state
-- L2 每组最新整行：ROW_NUMBER 取 top-1，避免 GROUP BY + MAX(ts) 拿不到对应 grade。
WITH ranked AS (
  SELECT item_id,
         grade,
         ts,
         ROW_NUMBER() OVER (PARTITION BY item_id ORDER BY ts DESC, id DESC) AS rn
  FROM events
  WHERE user_id = :uid AND feeds_fsrs = 1
)
SELECT item_id, grade, ts
FROM ranked
WHERE rn = 1
ORDER BY item_id;

-- @query: cumulative_reps
-- L2 窗口帧累计：显式 ROWS BETWEEN，得出每次复习是第几次。
SELECT item_id,
       ts,
       grade,
       COUNT(*) OVER (
         PARTITION BY item_id ORDER BY ts, id
         ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
       ) AS cum_reps
FROM events
WHERE user_id = :uid AND feeds_fsrs = 1
ORDER BY item_id, ts, id;

-- @query: payload_cat_seed
-- L3 JSON 提取：从 payload 取 cat_seed，只返回存在的行。
SELECT item_id,
       event_type,
       json_extract(payload, '$.cat_seed') AS cat_seed,
       ts
FROM events
WHERE user_id = :uid
  AND json_extract(payload, '$.cat_seed') IS NOT NULL
ORDER BY ts DESC, id DESC
LIMIT 20;

-- @query: daily_cost
-- L3 时间函数：毫秒时间戳转 UTC 日期后按天聚合。
SELECT date(ts / 1000, 'unixepoch') AS day,
       COUNT(*) AS calls,
       ROUND(SUM(usd), 4) AS daily_usd
FROM cost_ledger
WHERE user_id = :uid
GROUP BY day
ORDER BY day;

-- @query: grade_pivot
-- L3 条件聚合：把 grade 0..3 的行转成四列。
SELECT item_id,
       SUM(CASE WHEN grade = 0 THEN 1 ELSE 0 END) AS again,
       SUM(CASE WHEN grade = 1 THEN 1 ELSE 0 END) AS hard,
       SUM(CASE WHEN grade = 2 THEN 1 ELSE 0 END) AS good,
       SUM(CASE WHEN grade = 3 THEN 1 ELSE 0 END) AS easy
FROM events
WHERE user_id = :uid AND feeds_fsrs = 1
GROUP BY item_id
ORDER BY item_id;

-- @query: replay_rows
-- 索引验证：与 evidence_bus.replay() 的取数 SQL 一致，EXPLAIN 应走 ix_ev_user_item。
SELECT grade, feeds_fsrs, ts, payload
FROM events
WHERE user_id = :uid AND item_id = :item AND feeds_fsrs = 1
ORDER BY ts, id;
