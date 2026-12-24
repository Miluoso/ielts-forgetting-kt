# Contributing

欢迎提 issue 与 PR。改动前先读 [docs/26_用户手册.md](docs/26_用户手册.md)、[docs/27_学习机制.md](docs/27_学习机制.md) 与 [docs/INDEX.md](docs/INDEX.md)。

## 本地检查

```bash
python -m pip install -r requirements-server.txt -r requirements-test.txt
python -m unittest discover -s tests -v       # 297 项
python scripts/53_smoke.py
python scripts/52_verify_readme.py
python scripts/70_sql_demos.py --quiet
```

前端改完后必须重新生成已发布页面，并提交 `index.html`：

```bash
python scripts/44_publish_app.py
```

## 常见改动位置

| 想改什么 | 位置 |
|---|---|
| 复习/听力/数据页行为 | `assets/app.js`（逻辑）、`assets/app_v10_source.html`（结构）、`assets/app.css`（样式） |
| 账本接口与事件契约 | `server/app.py`、`server/contracts.py`、`server/evidence_bus.py` |
| 学习机制与听力规则 | `assets/app.js` 中的 `listen-pure` / `probe-pure` 块，以及 `server/explain.py` |
| 报告脚本 | `scripts/71–83`；输出到 `results/`，只保留最新产物 |
| 文档 | `docs/`，新文档同步更新 `docs/INDEX.md` 并写状态标注 |

## 约定

- 对外数字必须可核对：README / 文档中的数值要能由 `results/*.json` 或脚本复跑得到；改数字前先跑对应脚本，再跑 `scripts/52_verify_readme.py`。
- 已撤回的数字在 README 中必须与「撤回」同行，否则 `52_verify_readme.py` 退出码为 1。
- 不把原始数据、逐事件文件、模型权重、`server/evidence.sqlite3` 或任何本地日志提交进仓库。
- 新增研究：协议先冻结（`docs/*_protocol_v1.json`），分析脚本只读账本/数据集，输出 `results/<name>.json`；阈值与判定规则写进协议，不事后调参。
- 新功能配测试：纯函数放 `tests/` 直接断言，前端标记用源码断言，涉及账本的用临时 SQLite（`eb.DB_PATH` 指向临时目录）。
- Commit 信息用中文短句，前缀 `feat:` / `fix:` / `docs:` / `research:` / `test:`。

## PR 清单

- [ ] `python -m unittest discover -s tests -v` 全部通过
- [ ] `python scripts/53_smoke.py` 与 `python scripts/52_verify_readme.py` 通过
- [ ] 改了前端：已运行 `python scripts/44_publish_app.py` 且提交 `index.html`
- [ ] 新增/修改文档：已更新 `docs/INDEX.md` 与 README 的文档入口
- [ ] 没有提交本地数据、密钥或体积大的中间产物
