# 数据与版权声明（DATA POLICY）

本文件说明本仓库**用了什么数据、各自许可如何、什么内容不能公开**。
这是本仓库的合规底线：能被复现的数据才公开，有版权的内容只写引用不贴原文。

---

## 1. 数据来源与许可

| 数据 | 来源 | 许可 / 状态 | 本仓库如何处理 |
|---|---|---|---|
| Duolingo learning traces（约 13M session traces） | 原始发布记录：Harvard Dataverse DOI `10.7910/DVN/N8XJME`；论文与数据说明见 Duolingo 官方 `halflife-regression` 仓库 | **必须以该 DOI 记录的 Terms 页为准**。Harvard Dataverse 对未自定义条款的提交默认 CC0，但数据提交者可以设置自定义许可/访问条款；不能从代码仓库 MIT 许可推定数据许可。当前仓库不声称已独立核实该数据集的具体许可 | **不入库**。下载脚本可用 `:latest-published` 发现最新发布元数据；正式下载必须固定并传入数字发布版本，验证源校验和后才写本地 CSV 与 provenance manifest。API 通用条款与数据集 Terms 分别要求使用者自我确认。 |
| anki-revlogs-10k | HuggingFace `open-spaced-repetition/anki-revlogs-10k` | 数据集自带自定义许可，**gated（需申请授权）** | 未下载、未入库。待授权后作为跨域验证，同样不入库 |
| 中式表达对照库（170 条，11 类标签） | 项目作者自行整理 | 作者自有 | **不入库**。仅以"错误类型标签体系"形式引用 11 个类别名与条数，不公开原文对照句 |
| lexeme 类型映射（`results/error_typology.csv`，19,279 行） | 从 Duolingo 原始 CSV 的 `lexeme_string` 字段抽取的词汇项与其语法类别 | 同 Duolingo，公开数据衍生 | **入库**。只含 lexeme 哈希、词形标注字符串、语法类别、事件计数；不含任何 `user_id`、时间戳或单次作答记录 |
| 雅思真题（剑 10–21） | 剑桥大学出版社 | **受版权保护** | **绝不入库**。README 只写题号，不复制题干 |
| Band 9 范文（40 篇） | 第三方出版物 | **受版权保护** | **绝不入库**。仅作为本地评估参考，不随仓库分发 |

## 1.1 Duolingo 数据获取、许可与来源完整性

- **规范来源**：Harvard Dataverse 数据集 DOI：<https://doi.org/10.7910/DVN/N8XJME>；Duolingo 官方 HLR 说明与引用：<https://github.com/duolingo/halflife-regression>。
- Duolingo 官方 HLR README 说明数据用于 Settles & Meeder (2016) 的 HLR 研究，并要求引用该论文。该 GitHub 仓库的 MIT 声明针对仓库软件，不能据此推定 Dataverse 数据文件也采用 MIT。
- Harvard Dataverse 的通用政策说明：未自定义条款的提交默认采用 CC0，但数据提交者可以为具体数据集设定自定义条款或受限 Data Use Agreement。因此使用者必须打开 DOI 页面中的 **Terms** 标签并检查当前版本的实际许可/条款；本项目不把“公开可下载”解释为“无限制商业使用”。
- 早期版本使用的 Hugging Face 数据副本 `Zai04/Duolingo-Spaced-Repetition-Data` 是第三方镜像，不是规范来源。新下载脚本不再默认依赖该镜像。任何镜像副本只有在与 Dataverse 同一发布版本的源校验和一致后，才可作为等价副本使用。
- 下载顺序：在任何 API 请求前，使用者必须先阅读并接受 [Dataverse API Terms](https://support.dataverse.harvard.edu/harvard-dataverse-api-terms-use) 与 [General Terms](https://support.dataverse.harvard.edu/harvard-dataverse-general-terms-use)，并阅读 [Privacy Policy](https://support.dataverse.harvard.edu/harvard-dataverse-privacy-policy) 和 [Community Norms](https://dataverse.org/best-practices/dataverse-community-norms)。完成后运行 `python scripts/00_download.py --confirm-dataverse-api-terms` 查询版本/文件元数据；再亲自阅读 DOI 页面上准确发布版本的数据集 Terms / License / Terms of Access，确认用途允许后，固定数字版本并运行 `python scripts/00_download.py --version <numeric-version> --confirm-dataverse-api-terms --accept-dataset-terms`。脚本校验 Dataverse 提供的 MD5/SHA-256 后才会解压，并写出 `data/raw/duolingo_download_manifest.json`。两个 flag 只是操作者自我确认，不是法律审查、许可证明或助手代为接受。
- 本地 manifest 记录 DOI、发布版本、文件 ID、源校验和、下载时间、解压文件 SHA-256 和字节数；原始 CSV 与 manifest 都保留在本地 `data/raw/`，不提交到 Git。复现实验时必须保留这份 manifest，并在任何转换后重新计算处理文件哈希。
- 当前版本不对 dataset-specific license 作确定性判断。如果项目要转为商业用途、分发派生词汇表，或重新发布任何数据衍生物，必须先依据数据集实际 Terms 获得许可确认。

## 2. 个人身份信息（PII）

- Duolingo 数据发布说明将 `user_id` 描述为匿名化标识（如 `u:FO`）。项目将其视为**假名化/不可直接识别的学习者键**，不尝试重新识别，也不把它表述为已证明不可重识别；对其仍按学习者级数据采取最小化访问与分区处理。
- 本项目**不使用作者本人的错句本、复习记录作为训练数据**——这既是隐私考虑，
  也是方法论要求（单人样本不可复现，见 README 第 2 节）。

## 2.1 本地证据事件与文本最小化

- 正常前端评分与讲解路径只把评分/类别等必要元数据及文本 SHA-256 前 16 位指纹写入可选本地事件库；句子与答案正文不写入事件 payload。
- `Event.payload` 使用按事件类型区分的字段白名单，只接受标量字段；拒绝未批准字段和嵌套对象。文本关联字段必须是空值或 16 位十六进制指纹。
- `/api/grade` 与 `/api/explain` 的输入文本只在本地请求处理期间用于判定；事件持久化路径只保留指纹。云端 AI 是独立的显式同意路径，见 README 的 AI 数据边界说明。
- `user_id` 只是本地账本分区键，不是身份认证。当前后端保持 loopback-only；不得公开暴露到互联网或不可信局域网。
- 指纹是关联标识，不是匿名化或不可重识别保证。SQLite 数据仍应按个人学习数据谨慎保护，并纳入本机备份/删除策略。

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
