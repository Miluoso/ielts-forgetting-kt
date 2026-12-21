# IELTS 错句复习调度

把学习者自己的英语错句变成可追踪、可复习、可评估的学习单元。产品包含「今日 / 复习 / 资料 / 数据」四栏；研究部分检验遗忘预测、复习排期和模型是否真的能泛化。

**在线 Demo：** https://miluoso.github.io/ielts-forgetting-kt/

## 当前有效结果（2026-12-21）

> **当前有效模型性能数字：暂无。** 当前没有一组在已核验的最新数据、修正评估协议和独立 held-out 测试集上完成的真实重训结果。这里不以旧快照填空，也不把 CI 通过写成模型性能。

| 研究问题 | 当前可核验状态 | 当前结果 |
|---|---|---|
| learner-disjoint L0–L4 | 修正后的训练/评估代码已合并；原始数据未在当前环境重新核验；L4 依赖通过严格产物校验的新 AKT artifact | **待重训；无当前有效 AUC / Brier / ECE** |
| calendar-time / prequential | `scripts/54_temporal_model_ladder.py` 已实现 L0–L3 的因果特征、时间切分、校准与 learner-cluster bootstrap | **真实数据未运行；无当前有效时间外推数字** |
| IELTS 自有日志 | 尚未收到可分析的真实复习日志；模板见 [匿名日志 CSV](docs/ielts_review_log_template.csv)；Duolingo 不等价于 IELTS 错句复习 | **未测；不声称跨域验证** |
| 冷启动策略（前 100 次） | 现有低历史量结果只提示个性化排序可能不可靠；“100 次后切换”尚未做策略对照 | **未验证；不是已证实阈值** |
| 学习效果 | 尚无预注册、真实参与者的延迟迁移对照研究 | **未验证因果学习效果** |

当前研究门槛是：来源可验证、时间与用户切分冻结、目标标签定义固定、测试集只评估一次、按学习者聚类 bootstrap 报告 95% CI。正式结果至少列出样本量、学习者数、正例率、AUC、Brier、ECE、log-loss、校准分箱，以及模型间配对差值。learner-disjoint 与 calendar-time 必须分表呈现。

## 产品功能

| 页面 | 核心能力 |
|---|---|
| 今日 | 每日学习队列、优先复习建议、学习计时与本地记录 |
| 复习 | 整句默写、挖空、单选、判断、闪卡；统一写入复习事件 |
| 资料 | 内置词库、导入词条、收藏、标签、自定义词库与备份 |
| 数据 | 复发风险、可提取性、掌握度分布和证据账本 |

前端采用单页 HTML + CSS + JavaScript，保留已确认的暖纸白/深墨/暗金视觉体系、四栏导航和极简线稿小鱼。FSRS-5 是产品排期内核；可选 FastAPI / SQLite 服务仅用于本地证据账本，默认不应暴露到公网。

## 研究复现

### 1. 数据来源与条款

规范来源是 Harvard Dataverse 的 Duolingo HLR 数据集：[DOI 10.7910/DVN/N8XJME](https://doi.org/10.7910/DVN/N8XJME)。仓库中的下载器会检查发布版本、文件 ID、原始校验和、解压 CSV SHA-256，并写本地 provenance manifest。

**下载前，数据使用者必须亲自阅读 DOI 记录当前版本的 Terms。** 只有确认拟议研究用途符合该数据集条款后，才运行自我确认参数。该参数不是法律审查，也不代表商业许可或再分发授权。

```bash
python scripts/00_download.py
# 阅读数据集 Terms 并确认用途后，再执行：
python scripts/00_download.py --accept-dataset-terms
python scripts/01_preprocess.py
```

原始数据、逐事件文件、manifest 和模型权重留在本地，不提交 Git。

### 2. learner-disjoint L0–L4

```bash
python scripts/20_akt_duolingo.py --epochs 10 --use-hist --skill-mode item --decay 1.0 --tag item_hist
python scripts/39_model_ladder.py
```

L0–L3 是统计基线与梯度提升模型；L4 是 AKT-inspired 变体，不是 canonical AKT。L4 只有在模型 artifact 满足当前评估协议和来源校验时才会进入模型阶梯。报告位置：`results/model_ladder.json`。

### 3. calendar-time 外推（L0–L3）

时间切分 v1 已预先冻结：validation cutoff 为 `2013-03-08T00:00:00Z`，final-test 起点为 `2013-03-10T00:00:00Z`，结束边界为 `2013-03-13T00:00:00Z`。日期依据公开研究报告的数据覆盖期预先设定；下载后先核验实际覆盖和样本门槛，失败则将 v1 标为不可评估，不得事后移动 cutoff。完整冻结记录见 [研究重算与自有 IELTS 数据验证手册](docs/16_研究重算与自有IELTS数据验证执行手册.md)。

```bash
python scripts/54_temporal_model_ladder.py \
  --validation-cutoff 2013-03-08T00:00:00Z \
  --test-cutoff 2013-03-10T00:00:00Z \
  --test-end-cutoff 2013-03-13T00:00:00Z
```

报告位置：`results/temporal_model_ladder.json`。该脚本当前不包含 L4/AKT；在 AKT 的逐事件时间因果状态更新与样本对齐通过审计前，不把 learner-disjoint L4 结果混进时间外推结果。

### 4. 评估指标

主要区分能力：ROC-AUC（全局）与 learner-within AUC。概率质量：Brier、log-loss、ECE 与可靠性分箱。区间以 learner 为 cluster 重采样，不能把事件行当成独立样本。L1–L3 增量只在完全相同的测试事件行上做 paired bootstrap。校准指标依赖分箱设置，须连同分箱样本量和实测命中率一起解释。

**注意：** Duolingo 的 session-perfect 回答标签并不等于 IELTS 延迟回忆；预测性能也不证明某个排期策略有因果收益。真实 IELTS 数据验证与策略对照应单独报告。

## 发布状态

PR #3（研究/泄漏审计，合并提交 `62e9ecc`）与 PR #7（资料页事件委托，合并提交 `cb10b79`）均已合并到 `main`。PR #3 的合并不等于 Pages 设置已自动切换。

**推荐 Pages 配置：** GitHub 仓库 **Settings → Pages → Build and deployment → Source** 选择 **Deploy from a branch**，Branch 选择 `main`，Folder 选择 `/ (root)`。当前 GitHub 操作连接未提供 Pages Settings 的读取/写入接口，因此尚不能声称该设置已核验或已修改；以 Settings 页面显示的实际值和最新 deployment commit 为准。GitHub Pages 发布源的可选分支与目录规则见 [官方说明](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)。

主发布链：`assets/app_v10_source.html` + `assets/app.css` + `assets/app.js` → `python scripts/44_publish_app.py` → `index.html`。只修改源文件，生成成品由脚本同步。

## 工程验证

CI 覆盖单元/跨层测试、仓库 Smoke、README 历史数字核验、发布 HTML 一致性、UI 截图与横向溢出检查，以及 Docker 健康检查。最近一次 PR #7 的 PR/Push CI 曾通过 184 项测试；它只证明对应提交的自动化测试通过，不证明当前模型已经重训。真实 iOS/Android、Safari/Firefox、读屏和人工视觉走查仍需单独完成。

## 重要边界

- 当前模型性能：**未测得 / 待重算**；不引用历史快照作为当前成绩。
- 真实 IELTS 学习效果：尚未验证。
- 后端无账号认证；请求中的 `user_id` 只是数据分区键，不是身份认证。仅本地使用，不公开暴露。
- 所有历史研究结果、撤回结论、设计过程和完整功能记录已归档：[README 历史研究与产品说明归档](docs/README_历史研究与产品说明归档.md)。
- 研究协议与 IELTS 验证方案：[docs/12](docs/12_学习效果实验与算法验证方案.md)；研究重算/自有 IELTS 日志：[docs/16](docs/16_研究重算与自有IELTS数据验证执行手册.md)；阶段审计：[docs/11](docs/11_阶段审计与工程实施记录.md)；数据政策：[DATA_POLICY.md](DATA_POLICY.md)；隐私说明：[PRIVACY.md](PRIVACY.md)。

## 本地运行

```bash
python -m http.server 8899
```

浏览器打开 http://localhost:8899。核心复习功能可在无后端状态下使用；OCR、XLSX 和外部 AI 能力按各自依赖启用。
