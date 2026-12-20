# 多 Agent 后端 · 雅思遗忘体检

## 一句话

前端四栏一个不改（设计是最高约束），后端加一层 supervisor→workers，让**任何环节判出的错都归一化成证据，进同一个遗忘账本**。功能多了，界面不脏。

## 最高约束（先读 DESIGN.md）

1. **设计闸门**：米白/深墨灰/暗金/陶土红、衬线数字、细线框、零多余阴影、无 emoji、四栏固定、去 AI 味。后端只返回 JSON，不碰任何界面。
2. **初心归位**：产品是"雅思遗忘体检"，每个 Agent 上线前必须回答——**它往证据总线写什么？** 答不上来的不做。功能归回遗忘曲线，不是让界面画曲线，而是让每个功能都往同一个账本写证据。

## 架构

```
四栏前端 (index.html，单页)
   │  apiSyncGrade / apiExplain / renderLedger  ← 可选桥接，离线自动降级
   ▼
FastAPI 网关 (server/app.py)
   │  TaskSpec / EvalReport / Event 三契约
   ▼
Supervisor (server/supervisor.py)  ── 步数上限 + 重复换策略 + 只读隔离
   ├─ Grader    判题官   → 写 grade / chinglish 事件（证据真伪）
   ├─ Critic    校验员   → 拦假阳性，必要时发 review_pass 撤销
   ├─ Recall    复习教练 → 变式题，写 variant_fail（防假掌握）
   ├─ Scheduler 排期器   → 读账本重建掌握度，FSRS-5 出今日队列
   ├─ Memory    记录官   → 唯一 Event 写入者；会话压缩≠记忆老化
   ├─ Explainer 讲解员   → 口语/中式表达错进证据总线（用户定调：有错就进）
   └─ Decide    决策门   → 置信度≥0.9 放行，低置信升级复核
   ▼
SQLite 事件库 (server/evidence.sqlite3)  ← 掌握度可由事件重放重建
```

## 三契约（server/contracts.py）

| 契约 | 作用 | 关键点 |
|---|---|---|
| `TaskSpec` | 路由产物 | 固定 schema + 约束快照，下游不脑补 |
| `EvalReport` | 判题评测单 | 带 confidence，低置信自动标 needs_review |
| `Event` | 证据总线货币 | `feeds_fsrs` 区分记忆证据/成本事件；`grade` 统一映射到 FSRS 0..3 |

**Event 是把一切归回遗忘曲线的关键**：判题错、口语错、中式表达错、变式失败，全归一化成 Event → FSRS 更新 D/S/R。成本事件只进看板，不改记忆。

## 启动

先安装后端依赖：

```bash
python -m pip install -r requirements-server.txt
```

```bash
cd ielts-forgetting-kt
python3 -m uvicorn server.app:app --host 127.0.0.1 --port 8765
# 另开一个终端跑前端
python3 -m http.server 8899
```

- 后端在线：评分会同步进证据总线，数据页 EVIDENCE LEDGER 显示证据数/Token/USD。
- 后端离线：直接双击 `index.html`，`file://` 下全部功能照常用本地 localStorage + FSRS，账本区显示 `local only`，不白屏、不报错。
- 使用可选本机 API 时，请通过上面的 `http://localhost:8899` 静态服务器打开页面。后端默认不允许 opaque `Origin: null`（`file://` 与 sandbox 页面共享此来源标识），避免不可信沙盒页面借用本机服务。
- 仅在完全信任页面且明确理解风险时，才通过 `LEARNING_API_EXTRA_ORIGINS=null` 显式放行 `file://`；CORS 不等同身份认证。

## Docker（可选）

本地开发机可用 Compose 启动可选证据后端：

```bash
docker compose up --build -d
curl http://127.0.0.1:8765/health
docker compose logs -f evidence-api
docker compose down
```

- Compose 只把端口绑定到主机 `127.0.0.1:8765`，不是公网部署配置。
- SQLite 文件保存在命名卷 `evidence-data`，容器重建不会自动删除账本。
- 停止容器不会删除数据；`docker compose down -v` 会删除命名卷，执行前先备份。
- 后端仍没有账号认证。请求中的 `user_id` 由客户端自行提供，只用于账本分区；任何能访问 API 的客户端都可以伪装成另一个 user_id。它不是多租户权限边界，也不是认证凭证。
- CORS 只限制浏览器脚本跨源读取，不阻止 curl、其他本机进程或能直连端口的客户端。不要把端口改成公网/不可信局域网监听；真正公网部署前必须补齐认证、授权、速率限制和数据保留策略。
- 也可通过 `EVIDENCE_DB_PATH` 指定本机后端 SQLite 文件路径。当前 SQLite schema 使用 `PRAGMA user_version=1`；启动时拒绝由更新版本代码创建的数据库，避免旧版本静默打开未来 schema。

### SQLite 在线备份

证据账本与浏览器 localStorage 的 JSON 备份是两套不同的数据。备份 SQLite 时使用 SQLite Online Backup API，可一致地包含已提交的 WAL 数据，并在替换目标文件前执行 `PRAGMA integrity_check`。

```bash
python scripts/60_backup_local_db.py --destination ./backups/evidence-$(date +%F).sqlite3
```

- 默认源数据库为 `server/evidence.sqlite3`；也可先设置 `EVIDENCE_DB_PATH` 指向实际数据库。
- 目标目录不存在时会自动创建；临时快照验证通过后才原子替换目标文件。
- 不要把备份提交到 Git；应放在受访问控制的本地备份位置，并按个人数据保留策略保护。
- 恢复前必须停止本地 API/backend，并使用显式确认参数；恢复程序会先校验源备份，再自动备份当前数据库，要求 schema 版本完全匹配，验证临时副本后才替换 live DB。

恢复示例（确认后端已停止后执行）：

```bash
python scripts/61_restore_local_db.py \
  --source ./backups/evidence.sqlite3 \
  --safety-backup ./backups/before-restore.sqlite3 \
  --confirm-backend-stopped
```

- 当前恢复命令仅支持相同 schema 版本的备份；跨版本恢复应先完成独立迁移，不允许强制覆盖。
- CI 使用临时数据库验证恢复与安全备份；真实机器上的停服、重启、恢复后核对仍需人工演练。

## 端点

| 方法 | 路径 | 作用 |
|---|---|---|
| GET | `/health` | 后端与 Agent 列表 |
| POST | `/api/grade` | 判题 → 决策门 → 证据总线 |
| POST | `/api/explain` | 口语讲解 → 错进证据总线 |
| POST | `/api/schedule` | 读账本重建掌握度 → 今日队列 |
| GET | `/api/mastery/{id}` | 事件重放重建掌握度（可审计） |
| GET | `/api/ledger` | 记录簿，可回看每条证据 |
| GET | `/api/cost` | Token/成本看板 |
| POST | `/api/emit` | 受控写入口（前端同步本地评分） |

## 测试

```bash
python3 -c "from server.supervisor import Supervisor; from server.contracts import TaskSpec; s=Supervisor(); print(s.run_grade(TaskSpec(task_type='grade',item_id=1,item_type='cloze'),'wrong','right'))"
```

端到端已验证：判错入账、判对不造假证据、口语错进遗忘曲线、排期判错条目优先、事件可重放、六档视口零溢出零 JS 错误、后端离线降级正常。

## 数据口径

- FSRS-5 19 权重与前端完全同源，未改内核（DESIGN.md §7）。
- 事件存本地 SQLite，不上传、不入库项目数据（`DATA_POLICY.md` 不变）。
- userId 维度支持隔离（E-40），单用户用默认值。
