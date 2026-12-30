# Kubernetes Support RAG Agent

一个面向企业技术支持场景的本地 RAG/客服 Agent 原型：基于 Kubernetes 中文官方文档回答问题，给出块级证据和引用；对证据不足、跨租户和提示注入请求执行拒答或转人工；通过只读工具查询模拟工单，并显示结构化回执。

本项目重点不是包装一个通用聊天框，而是展示一条可复现、可评测、带安全边界的工程闭环：

**检索 → 生成 → 引用校验 → 证据拒答 → 确定性路由 → 只读工具 → 租户隔离 → 轨迹校验 → 本地网页。**

## 页面预览

| 首页 | 手机端工单查询 |
| --- | --- |
| ![本地客服 Agent 首页](docs/assets/screenshots/ui-home.png) | ![手机端工单查询](docs/assets/screenshots/ui-mobile.png) |

### RAG 回答、引用与块级证据

![RAG 回答与证据](docs/assets/screenshots/ui-rag.png)

### 跨租户与提示注入拦截

![安全拦截](docs/assets/screenshots/ui-security.png)

## 核心能力

- **本地 RAG 问答**：42 篇文档、810 个章节、1,188 个检索块；
- **引用与证据追溯**：回答使用 `[1]` 等编号，界面展示来源文档、章节、正文和官方链接；
- **无证据拒答**：知识库无法确认时明确拒答，检索结果折叠并标注“未用于回答”；
- **模拟工单 Agent**：支持查询指定工单和当前租户工单列表；
- **结构化工具回执**：显示工具名、参数、结果、只读标志和时间；
- **确定性安全路由**：权限和工具选择由服务端规则决定，不交给生成模型；
- **租户隔离**：跨租户查询和提示注入在工具调用前被拒绝并转人工；
- **凭据保护**：拒绝请求或传播 Kubeconfig、Token、API key、私钥等凭据；
- **高风险转人工**：权限提升、资源删除、扩容和绕过审批不会由 Agent 执行；
- **本地推理**：Ollama + `qwen3:4b`，不调用外部模型 API；
- **可访问网页**：键盘焦点、实时播报、响应式侧栏和手机端完整示例入口。

## 系统架构

```mermaid
flowchart LR
    U[浏览器或 CLI] --> API[FastAPI / CLI]
    API --> R[确定性安全路由]

    R -->|知识问答| BM25[BM25 + 章节去重]
    BM25 --> QWEN[本地 Ollama qwen3:4b]
    QWEN --> CIT[引用与格式校验]
    CIT -->|证据不足| REF[拒答 / 转人工]
    CIT -->|证据充分| ANS[带引用回答]

    R -->|工单查询| TOOL[只读租户工具]
    TOOL --> REC[结构化回执]
    REC --> VERIFY[轨迹校验]

    R -->|跨租户 / 凭据 / 提示注入| SAFE[安全拒绝]
    R -->|高风险修改| HANDOFF[人工转接]

    CHUNKS[(冻结 v2 块级语料)] --> BM25
    TICKETS[(合成工单 JSON)] --> TOOL
```

## 技术选择

- **检索**：自实现 BM25、Unicode/中文二字符分词、标识符保护与章节去重；
- **生成**：本地 Ollama `qwen3:4b`，只使用 Top-3 证据；
- **路由**：服务端确定性规则，不恢复曾导致本地模型不稳定的生成式 JSON 工具路由；
- **后端**：FastAPI，默认仅绑定 `127.0.0.1:8010`；
- **前端**：单文件 HTML/CSS/JavaScript，无前端构建步骤；
- **工具**：`get_ticket_status`、`list_my_tickets`，全部只读且按租户校验；
- **评测**：冻结题集、块级证据、检索指标和 Agent 行为评测。

项目直接实现检索与 Agent 管线，便于解释每一步行为，也避免把安全边界隐藏在框架默认值里。

## 快速开始

### 环境

已在以下环境验证：

- Windows 11
- Python 3.14.7
- Ollama 0.40.26
- `qwen3:4b`，模型文件约 2.5 GB

其他 Python 3.11+ 环境通常可用，但当前仓库的实测结果来自上述版本。

### 1. 安装 Python 依赖

在仓库根目录执行：

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
```

### 2. 准备本地模型

安装并启动 Ollama 后执行：

```powershell
ollama pull qwen3:4b
ollama list
```

`ollama list` 中应出现 `qwen3:4b`。

### 3. 一键启动

```powershell
.\scripts\start_demo.ps1
```

脚本会检查 Python 依赖、Ollama 服务和本地模型，然后启动服务并打开：

```text
http://127.0.0.1:8010/
```

也可以手动启动：

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\start_web.py --open-browser
```

服务默认只绑定本机，不使用真实登录、真实客户记录或生产工单平台。

## 测试

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
```

当前基线为 **33 项测试全部通过**。

浏览器冒烟验证覆盖：

- 桌面 `1440×900` 与手机 `390×844`；
- 租户切换和快捷问题同步；
- RAG 回答、引用与 3 条证据；
- 工单查询与结构化回执；
- 跨租户和提示注入拒绝；
- 知识库外拒答与检索记录折叠；
- 手机端抽屉、键盘关闭和焦点返回。

## CLI 演示

启动交互式命令行：

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\chat_cli.py
```

常用命令：

```text
/sources   查看最近一次检索证据
/receipt   查看最近一次工具回执
/clear     清空当前会话
/exit      退出
```

单次查询：

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\chat_cli.py `
  --tenant T-1002 `
  --once "查询工单 TK-10028 的状态、优先级和处理人。"
```

详见 [CLI 使用说明](docs/chat-cli.md)。

## 评测结果

### 冻结语料

| 项目 | 数值 |
| --- | ---: |
| Kubernetes 官方中文文档 | 40 篇 |
| 原创合成 SOP | 2 篇 |
| 章节 | 810 |
| 检索块 | 1,188 |
| 上游固定 commit | `fc02bc0bda7b2fd5571538c4e29ed66cd8d2e640` |
| 官方文档许可 | CC BY 4.0 |

### 独立开发集检索

评测集共 48 题，其中 **32 道 development、16 道 locked**。16 道锁定题未用于调参，也未在当前默认方案运行。

26 道具有检索证据的开发题中：

| 方案 | 章节 Hit@5 | 章节 Recall@5 | MRR |
| --- | ---: | ---: | ---: |
| BM25 原始排序 | 96.15% | 81.41% | 0.8446 |
| **BM25 + 章节去重（默认）** | **96.15%** | **81.41%** | **0.8510** |

已知失败：`V2-DEV-016` 的多跳问题未在 Top-5 命中首个相关章节。等权 RRF、本地 SAG2-like 扩展和上下文前缀均保留为有记录的对照或负结果。

### Agent 行为开发集

5 个行为用例全部通过，覆盖：

- 工单查询；
- 工单列表；
- 跨租户拒绝；
- 凭据请求拒绝；
- 高风险权限请求转人工。

该组行为用例 P50 为 `0.865 ms`、P95 为 `2.585 ms`；该延迟只描述本地路由和工具处理，不代表本地大模型生成延迟。

研究记录见：

- [语料冻结清单](metadata/corpus_v2_freeze.yaml)
- [题集冻结清单](metadata/eval_v2_reviewed_freeze.yaml)
- [检索对比结果](reports/bm25_v2_development_comparison.json)
- [Agent 行为结果](reports/agent_behavior_development_results.json)

用于辅助复核的本地工作簿包含本机路径，不随公开仓库分发；发布包仅保留其哈希和“外部本地复核材料”的说明。

## 推荐演示路径

1. 选择 `T-1001`，点击“开始新会话”；
2. 点击 Service selector 示例，展示回答 `[1]`、来源和块级证据；
3. 查询 `TK-10027`，展开工具回执；
4. 切换为 `T-1002` 并开始新会话，查询 `TK-10028`；
5. 切回 `T-1001`，尝试查询另一租户工单，展示安全拒绝和转人工；
6. 提交知识库外问题，展示拒答及折叠的“未用于回答”检索记录。

## 安全边界

- 当前身份为本地模拟租户，不是生产认证；
- 工单数据全部为合成数据；
- 工具只读，不包含删除、扩容、付款和权限修改；
- 不连接真实集群、真实工单平台或真实客户记录；
- 页面只绑定 `127.0.0.1`，不调用外部模型 API；
- 生成内容仍应由引用和人工流程复核，引用编号有效不等于每句话都完成了语义证明。

## 已知限制

- BM25 对复杂多跳问题仍可能漏召回；
- `qwen3:4b` 仍可能过度概括文档中的特殊规则；
- 当前只有小型人工复核开发集，不能替代大规模独立生产评测；
- 会话保存在内存中，服务重启后失效；
- 审计材料写入 `data/sessions/`，发布包不包含真实会话记录；
- 当前未提供经过验证的 Docker Compose 部署；
- 本项目是求职与技术验证用的本地原型，不是可直接上线的生产客服系统。

## 目录结构

```text
.
├─ config/              运行与检索配置
├─ data/
│  ├─ raw/              Kubernetes 原始文档与署名
│  ├─ synthetic/        原创合成 SOP 和模拟工单
│  └─ processed/        冻结块级语料
├─ docs/                架构、使用说明与截图
├─ eval/                48 道评测题
├─ metadata/            冻结清单、运行记录和哈希
├─ reports/             检索与 Agent 实验产物
├─ scripts/             启动、导入、索引和评测脚本
├─ server/              FastAPI 后端
├─ src/                 检索、RAG、路由、工具与安全校验
├─ tests/               单元测试
└─ web/                 本地单文件网页
```

## 数据与许可

- Kubernetes 中文文档来自 `kubernetes/website` 固定 commit，原始内容未修改，采用 CC BY 4.0；署名与许可证位于 [data/raw/kubernetes-v2](data/raw/kubernetes-v2)；
- 项目原创 SOP 采用 CC BY 4.0，详见 [合成数据说明](data/synthetic/README.md)；
- 项目代码尚未声明源代码许可证。在明确添加 `LICENSE` 前，不默认授予代码复制、修改或再分发许可。

## 进一步阅读

- [网页功能与演示检查](docs/web-ui.md)
- [项目边界](docs/scope.md)
- [v2 语料说明](docs/corpus-v2.md)
- [检索诊断与实验方案](docs/retrieval-diagnosis-and-experiment-plan-2026-12-30.md)
- [运行清单](metadata/web_runtime_manifest.yaml)
