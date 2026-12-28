# 智能赛博朋友 Agent 系统（LangGraph 版）

基于大语言模型（LLM）、LangChain 与 LangGraph 打造的多端、多模态、具备长期记忆的多 Agent 对话系统。
支持 Streamlit Web 界面，并接入 QQ 官方机器人生态，化身名为“林克”的赛博朋友实时互动。

## 核心特性

- **多 Agent 协作**：分析问题派发任务 → 子 Agent 执行 → 审核（驳回可回炉重派）→ 总结回答；Web 端可实时看到协作步骤。
- **长期记忆**：基于 PostgreSQL Store，跨会话记住用户的称呼、偏好等信息（子 Agent 自动写入；超过 10 条自动合并压缩）；回答前自动召回并注入提示词。
- **专属知识库 (RAG)**：基于 Chroma 向量库，按 user_id 多用户隔离上传 PDF/TXT，research 子 Agent 检索问答；Web 端回答下方折叠展示命中的参考片段（来源 + 摘要）。
- **多模态视觉理解**：qwen3-vl-plus 先描述图片再交给主模型（Web 上传图片；QQ 发图及发图后 300 秒内的文字追问）。
- **会话前情提要**：消息超过阈值时自动把旧消息压缩进摘要（compact 节点），保留最近几条原文，防 Token 溢出。
- **多端接入**：
  - Web 端（Streamlit）：登录/注册隔离、多会话管理、知识库与文件处理区、流式打字机输出、协作过程面板、侧边栏聊天模型切换。
  - QQ 机器人（qq-botpy）：群聊 @ / 群全量触发（@、关键词“林克”、图片）、C2C 私聊（原生“输入中”状态），thread 按 openid 按人隔离，人设走“林克”persona。
- **丰富工具链**：知识库检索、联网搜索（Tavily）、高德天气/定位、长期记忆写入、上传文件查看/读取/精确替换/整体重写。

## 技术栈

- Python 3.11+
- LangChain 1.x + LangGraph 1.x（StateGraph + 子 Agent create_agent + Postgres checkpointer/store）
- 大模型：OpenAI 兼容接口（默认 Qwen 系列，见 `config/rag.yml`）
- 视觉模型：qwen3-vl-plus；嵌入模型：text-embedding-v4
- 数据库：PostgreSQL（checkpoint、长期记忆、会话表）、Chroma（向量检索）
- 前端：Streamlit；QQ 机器人：qq-botpy

## 快速开始

### 1. 环境准备

确保本机已安装 Python 3.11+ 以及可连接的 PostgreSQL 数据库。

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置环境变量

| 变量 | 用途 |
| --- | --- |
| `OPENAI_API_KEY` | 兼容模式（MaaS）大模型接口密钥，ChatOpenAI 默认读取 |
| `DASHSCOPE_API_KEY` | 嵌入模型（text-embedding-v4）密钥 |
| `GAODE_API_KEY` | 高德地图（天气、定位） |
| `TAVILY_API_KEY` | Tavily 联网搜索 |
| `DATABASE_URI` | PostgreSQL 连接串，默认 `postgresql://postgres:postgres@localhost:5432/postgres` |
| `APP_SECRET` | QQ 机器人 AppSecret（APP_ID 在 `utils/qq_bot.py` 顶部） |

模型名称（含侧边栏可选的聊天模型列表 `chat_model_options`）、接口地址、分块参数、压缩阈值、长期记忆阈值、审核重试次数、最多任务数（`max_tasks`，默认 3）、提示词路径分别在 `config/rag.yml`、`config/chroma.yml`、`config/agent.yml`、`config/prompts.yml` 中配置。

### 4. 启动 Web 端

```bash
cd utils
streamlit run app.py
```

浏览器打开 `http://localhost:8501`，注册/登录后开始对话；侧边栏可管理会话、知识库与待处理文件。

### 5. 启动 QQ 机器人

```bash
cd utils
python qq_bot.py
```

在 QQ 群 @ 机器人（或开启群全量消息后触发关键词/发图），或私聊机器人即可与“林克”对话。

## 项目结构

```text
agent_project_langgraph/
├── config/
│   ├── rag.yml              # 模型名与接口地址
│   ├── chroma.yml           # 向量库与分块参数
│   ├── agent.yml            # 图参数（最多任务数、会话压缩阈值、长期记忆阈值、QQ 追问窗口、审核重试）
│   └── prompts.yml          # 提示词文件路径
├── prompts/                 # writer / planner / reviewer / research / file / memory / code / qq_persona / rag_summarize
├── utils/
│   ├── app.py               # Streamlit Web 端主入口
│   ├── qq_bot.py            # QQ 机器人主入口
│   ├── agent/               # LangGraph 多 Agent 图
│   │   ├── graph.py         # 主图装配
│   │   ├── state.py         # AgentState / AgentContext
│   │   ├── runtime.py       # 图单例（Postgres checkpointer + store）
│   │   ├── events.py        # 自定义流事件（step / token）
│   │   ├── prompts.py       # 提示词装配
│   │   └── nodes/           # intake / recall / planner / workers / reviewer / writer / compact
│   ├── tools.py             # 工具集（RAG、天气、搜索、save_memory、文件读写）
│   ├── middleware.py        # monitor_tool 工具监控
│   ├── vision_utils.py      # 图片描述（URL / 本地上传）
│   ├── memory_utils.py      # 前情提要压缩
│   ├── rag_service.py       # 知识库 RAG 服务
│   ├── vector_store.py      # Chroma 封装（多用户隔离）
│   ├── conversation_store.py / user_store.py / db.py
│   ├── file_handler.py      # 上传文件/图片读写与文本提取
│   ├── factory.py / config_handler.py / prompt_loader.py / path_tool.py / logger_handler.py
├── data/                    # users.json、上传文件与示例知识文件
├── logs/                    # 运行日志（按大小滚动：单文件 5MB，保留 5 份；QQ 机器人日志单独在 logs/qq/）
├── requirements.txt
└── README.md
```

## 多 Agent 协作流程

```text
START → intake（图片/追问识别）→ recall（召回长期记忆）→ planner（分析问题、派发 ≤ max_tasks 个任务）
      → workers（并行执行 research / file / memory / code 子 Agent）→ reviewer（审核）
          ├─ 不通过且未达重试上限 → 回到 planner 重新规划
          └─ 通过 / 重试耗尽 → writer（总结回答，Web 端逐 token 流式）
      → compact?（消息超阈值则压缩前情提要）→ END
```

- 闲聊消息 planner 派发空任务，直接跳过 workers 与审核。
- 子 Agent（create_agent）独立运行，内部工具调用过程不进入主会话消息，只回传任务结果；多个任务由线程池并行执行，结果与引用仍按计划顺序回填。
- Web 端通过 `stream_mode="custom"` 接收 `{type:"step"}` / `{type:"token"}` 事件，实时展示协作步骤与打字机效果；QQ 端同步取最终回答文本后回复。

## 核心实现细节

**多租户隔离**：向量库、长期记忆都以 `user_id` 作为 namespace。Web 端 `user_id` 为登录用户名；QQ 端为 `member_openid`（群）/ `user_openid`（私聊），thread id 为 `qq:{openid}`，群聊按人隔离。

**记忆压缩**：`save_memory` 时若长期记忆条数达到 `memory_compress_threshold`（默认 10），自动把最早的 `memory_compress_batch`（默认 5）条合并成一条 150 字内总结；recall 与压缩共用拉取上限 `memory_fetch_limit`（默认 50）。会话消息超过 `compact_max_messages`（默认 10）时，compact 节点把旧消息并入 `summary` 前情提要并只保留最近 `compact_keep_tail`（默认 4）条。

**QQ 原生“输入中”状态**：私聊回复前发送 `msg_type=6` 的 `input_notify` 请求，规避 QQ 官方 5 秒被动回复超时限制。

**模型切换与参考资料**：Web 侧边栏「聊天模型」取自 `config/rag.yml` 的 `chat_model_options`（默认模型排第一），通过 `AgentContext.model` 作用于 writer 最终回答、子 Agent 执行与 RAG 总结；planner / reviewer / compact / 记忆压缩仍用 `ys_chat_model_name`，QQ 端固定默认模型。RAG 命中片段走工具 artifact 收集到状态 `references`，writer 通过 custom 事件 `{type:"references"}` 发给 UI，并写入最终 AIMessage 的 `additional_kwargs`，刷新/切换会话后仍可展开查看。

## 免责声明

本项目仅供学习与技术交流使用。请妥善保管你的 API Key 与数据库密码，不要将带有真实 Key 的代码上传至公开仓库。
