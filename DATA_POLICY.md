# 数据与版权声明（DATA POLICY）

本文件说明本仓库**用了什么数据、各自许可如何、什么内容不能公开**。
这是本仓库的合规底线：能被复现的数据才公开，有版权的内容只写引用不贴原文。

---

## 1. 数据来源与许可

| 数据 | 来源 | 许可 / 状态 | 本仓库如何处理 |
|---|---|---|---|
| Duolingo learning traces（12.85M 行） | 原始数据由 Duolingo 研究团队发布，配套论文 Settles & Meeder (2016) *A Trainable Spaced Repetition Model for Language Learning*（ACL）；本实验经 HuggingFace 公开镜像 `Zai04/Duolingo-Spaced-Repetition-Data` 获取 | 学术研究用途公开数据 | **不入库**。仓库只保留下载脚本与字段说明，原始 CSV 由使用者自行下载 |
| anki-revlogs-10k | HuggingFace `open-spaced-repetition/anki-revlogs-10k` | 数据集自带自定义许可，**gated（需申请授权）** | 未下载、未入库。待授权后作为跨域验证，同样不入库 |
| 中式表达对照库（170 条，11 类标签） | 项目作者自行整理 | 作者自有 | **不入库**。仅以"错误类型标签体系"形式引用 11 个类别名与条数，不公开原文对照句 |
| lexeme 类型映射（`results/error_typology.csv`，19,279 行） | 从 Duolingo 原始 CSV 的 `lexeme_string` 字段抽取的词汇项与其语法类别 | 同 Duolingo，公开数据衍生 | **入库**。只含 lexeme 哈希、词形标注字符串、语法类别、事件计数；不含任何 `user_id`、时间戳或单次作答记录 |
| 雅思真题（剑 10–21） | 剑桥大学出版社 | **受版权保护** | **绝不入库**。README 只写题号，不复制题干 |
| Band 9 范文（40 篇） | 第三方出版物 | **受版权保护** | **绝不入库**。仅作为本地评估参考，不随仓库分发 |

## 2. 个人身份信息（PII）

- 所使用的公开数据集均为**匿名化**数据：Duolingo 的 `user_id` 是哈希化标识（如 `u:FO`），
  不含姓名、邮箱、地理位置等可识别信息。
- 本项目**不使用作者本人的错句本、复习记录作为训练数据**——这既是隐私考虑，
  也是方法论要求（单人样本不可复现，见 README 第 2 节）。

## 3. 什么进了版本库、什么没有

| 进库 | 不进库 |
|---|---|
| 代码（`scripts/`、`src/`） | 原始数据（`data/raw/`、`data/interim/`、`data/processed/`） |
| 文档（README、本文件、LICENSE） | 任何雅思真题、范文、教材原文 |
| 聚合结果（`results/` 下的指标 JSON/CSV） | 任何可还原到个人的记录 |
| 词汇项类型映射（`results/error_typology.csv`，无学习者字段） | 模型权重（可由脚本重训） |
| 图表（`figures/`，均为聚合统计图） | 中式表达对照库原文 |

`data/` 全程通过 `.gitignore` 排除。已核验：**git 历史中从未出现过 `data/` 下的任何文件。**
`results/error_typology.csv` 是唯一逐条入库的文件，已核对其字段只有
`lexeme_id` / `language` / `lexeme_string` / `category` / `n_events` 五列，无学习者维度。

## 4. 引用方式

若引用本项目的方法或结论，请注明：

```
Miluoso (2026). ielts-forgetting-kt: Knowledge Tracing for Error Forgetting.
https://github.com/Miluoso/ielts-forgetting-kt
```

所依赖的外部工作：

- Settles, B., & Meeder, B. (2016). A Trainable Spaced Repetition Model for Language Learning. ACL.
- Ghosh, A., Heffernan, N., & Lan, A. S. (2020). Context-Aware Attentive Knowledge Tracing. KDD. arXiv:2007.12324
- Yeung, C.-K. (2019). DAS3H: Modeling Student Learning and Forgetting for Optimally Scheduling Distributed Practice.
- Anki Revlogs 10K 数据集：https://huggingface.co/datasets/open-spaced-repetition/anki-revlogs-10k

## 5. 安全实践

- 仓库内**不含任何访问令牌、密钥或凭证**。已用正则扫描 `ghp_*` 模式，结果为空。
- 推送使用一次性短期 token，用完立即吊销；token 不写入 `.git/config`，不落盘。
- 仓库为公开仓库，任何时刻提交前都经过一次人工/脚本检查，确认无敏感内容。
