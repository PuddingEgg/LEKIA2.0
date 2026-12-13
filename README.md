# LEKIA 2.0

**简体中文** · [English](README.en.md)

**入选 WAICA 2026（世界人工智能大会·学术）**

**一个把 CBT 对话过程做成可观察状态机的情感支持 Agent。**

![LEKIA 2.0 WebUI，左侧为 Live2D 角色和 CBT 四阶段面板，右侧为 Homework 阶段的对话](docs/live2d.jpg)

*启用 Live2D 和语音后的界面。图中对话已进入 Homework 阶段，用户可以选择记下一条收获，或继续探索下一步。*

如果用户说「我现在只想多聊一会儿」，一个已经准备好给建议的 Agent 会怎么做？

在 LEKIA 里，**准备好提出邀请**和**用户愿意继续**是两个独立的判断。前者由阶段规则决定，后者由模型结合上一条邀请和用户的回答判断。即使规则已经允许进入下一阶段，用户拒绝时，对话仍停在原处。打开 WebUI，还能看到这一轮为什么停下、下一步可能去哪。

项目用 LangGraph 编排认知行为疗法（CBT）启发的对话任务，用 FastAPI 提供聊天和阶段可视化，也保留了 Live2D、语音输入与朗读接口。当前对话提示词以英语为主。

[离线体验](#离线体验) · [运行对话](#运行对话) · [前端与可选功能](#前端与可选功能) · [代码导读](#代码导读) · [致谢](#致谢)

> 这是一个研究与交互原型。当前运行图没有接入危机识别分支，开场评分也使用固定测试值。请用虚构场景体验，勿用于诊断、治疗或危机干预。

## 一次被拒绝的邀请

假设你给同事发了一份草稿，对方迟迟没有回复。你开始想，「是不是我写得太差了？他是不是对我有意见？」

LEKIA 这时可以提出自己的观察，但会先问一句。

> **Lekia** · Would you like to hear what I noticed?<br>
> **You** · Not yet. I want to talk more.<br>
> **Lekia** · What part is hardest to sit with?

下面是 [离线示例](demo.py) 中这段虚构对话对应的路由结果。示例固定了模型输出，阶段判断由项目代码执行。

| 轮次 | 实际阶段 | 规则建议 | 发生了什么 |
| --- | --- | --- | --- |
| 3 | Assessment | Education | 已积累两条自动想法，询问用户是否愿意听听观察 |
| 4 | Assessment | Education | 用户拒绝，取消本次邀请 |
| 5–7 | Assessment | Education | 继续聊原话题，连续三轮不重复征询 |
| 8 | Assessment | Education | 冷却结束，条件仍满足，再次邀请 |
| 9 | Education | Education | 用户接受，开始讨论如何理解这件事 |

这也是前端同时展示 **Current stage** 和 **Rule hint** 的原因。两者可以不同。面板中的 **Decision Rationale** 会给出原因，例如 `user_gate_declined` 或 `user_gate_cooldown`。

## 对话如何推进

```mermaid
flowchart TD
    U["用户消息"] --> P["PersonaGraph · 更新画像或处理邀请答复"]
    P --> R["规则判断 · 是否具备邀请条件"]
    R --> G["用户意愿判断 · 保持、邀请或推进"]
    G --> S{"本轮实际阶段"}
    S --> A["Assessment · 理解处境"]
    S --> E["Education · 解释模式"]
    S --> I["Intervention · 情境练习"]
    S --> H["Homework · 探索、练习或结束"]
    H -->|需要记录表| T["生成 Markdown 思维记录表"]
    A --> W["回复与阶段信息 → WebUI / CLI"]
    E --> W
    I --> W
    H -->|无需工具| W
    T --> W
```

每条新消息都会重新经过路由。单轮只选择一个阶段，进度保存在会话状态里。

| 阶段 | 本轮任务 | 什么时候可以邀请进入下一阶段 |
| --- | --- | --- |
| **Assessment** | 弄清具体事件、感受和当时冒出的想法 | 画像中累计至少 2 条自动想法 |
| **Education** | 指出想法和反应之间的联系，再给一个具体办法 | 已指出模式，且已给出建议。首次指出模式时不会同时记为已给建议 |
| **Intervention** | 确认练习目标，在具体场景里试一次 | 已确认目标，且系统识别到练习尝试 |
| **Homework** | 继续探索行动、布置小练习，或自然收尾 | 终段按用户选择分流，练习路径可生成思维记录表 |

**画像如何更新？** PersonaGraph 每积累 3 条可分析的用户消息，触发一次结构化抽取，维护自动想法、叙事画像和可更新的陈述（claims）。回答阶段邀请的消息跳过画像采集。这里的「3 条消息」是抽取频率，「2 条想法」是主图提出首次邀请的门槛。

**用户回答含糊时呢？** 判为 `unclear` 时保留待确认的邀请。判为 `decline` 时清除邀请并开始冷却。只有判为 `accept` 且规则仍满足，才顺序进入下一阶段。意愿判断依赖模型，可能误判。

## 离线体验

建议使用 Python 3.12。进入仓库根目录，在 macOS 或 Linux 终端执行以下命令。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
```

Windows PowerShell 使用 `python -m venv .venv` 和 `.\.venv\Scripts\Activate.ps1` 创建并激活环境。

安装依赖后，演示无需 API Key 或角色文件。终端会打印 16 轮状态变化，最后输出一张 Markdown 思维记录表。这个示例用于复现路由行为，无法衡量模型判断的准确性或对话效果。

## 运行对话

在本地仓库根目录新建 `.env`，只在自己的电脑上填写密钥。

```dotenv
DEEPSEEK_API_KEY=
```

```bash
python webui.py
```

打开 [http://127.0.0.1:8000](http://127.0.0.1:8000)，试着输入 *I sent a draft to my teammate yesterday and haven’t heard back.* 也可以用 `python agent.py` 在终端对话，输入 `quit` 退出。

默认使用 DeepSeek。即使通过 `CBT_LLM_PROVIDER` 切换部分回复节点，画像抽取和意愿判断仍会调用 DeepSeek。在线对话会把相关文本与上下文发送给模型服务，可能产生费用。

## 前端与可选功能

默认以文字模式运行，无需 Node.js 构建。阶段面板展示实际阶段、规则建议、待确认邀请、决策原因和工具调用。点击 **New Chat** 可新建会话。

| 可选能力 | 如何启用 |
| --- | --- |
| 语音输入 | 安装 `python -m pip install -r requirements-voice.txt`，设置 `ECHOBOT_ASR_AUTO_DOWNLOAD=true` 后重启，等待本地识别模型下载完成 |
| 回复朗读 | 安装上述语音依赖，勾选 **Read replies aloud via Edge TTS**。回复文本会发送给 Edge TTS，音频保存在 `frontend/webui/generated_audio/` |
| Live2D | 按[资源目录说明](#live2d-资源)放置本地文件，重启后可拖拽、缩放，并用播放时的音频能量驱动口型 |
| 跨会话画像 | 默认关闭。设置 `LEKIA_LONG_MEMORY=true` 后，点击 **New Chat** 时可能将画像和快照写入 `memory/`，后续会话可加载摘要 |

本项目面向本机单人体验，没有账号鉴权。会话保存在服务进程中，浏览器保存用户和会话标识。新建会话不会删除已生成的音频或已保存的画像。请勿直接将服务暴露到公网。

### Live2D 资源

仓库只提供接入代码。使用你有权使用的 Cubism 4 模型和配套运行库，保留模型引用的贴图、动作等相对路径。

```text
datas/avatar/avatar.model3.json
frontend/libe2d_WebSDK/Core/live2dcubismcore.min.js
frontend/webui/static/vendor/pixi.min.js
frontend/webui/static/vendor/cubism4.min.js
```

在本地 `.env` 设置 `LEKIA_LIVE2D_MODEL=avatar/avatar.model3.json`。前端使用 PixiJS 6 和 pixi-live2d-display 的 Cubism 4 浏览器构建。可在 [expressions.py](frontend/webui/expressions.py) 将 `warm`、`curious`、`sad_empathy` 对应到自己模型的表情文件。静态资源目录只放可供浏览器读取的文件。

## 代码导读

| 想了解的问题 | 从这里读起 |
| --- | --- |
| 一轮对话经过哪些节点？ | [agent.py](agent.py) 的 `create_lekia_graph` 与 `create_cbt_subgraph` |
| 阶段为何停留或推进？ | [routing.py](persona_graph/routing.py) 的 `decide_stage` 与 [agent.py](agent.py) 的 `_apply_user_transition_gate` |
| 用户画像如何形成？ | [子图结构](persona_graph/graph.py) · [抽取与更新](persona_graph/nodes.py) · [状态定义](persona_graph/state.py) |
| 如何从图状态走到界面？ | [会话管理](frontend/webui/chat.py) → [FastAPI 路由](frontend/webui/app.py) → [页面交互](frontend/webui/static/app.js) |

运行离线测试可检查阶段转换、拒绝冷却、作业工具、会话重置与无模型启动。

```bash
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```

## 致谢

特别感谢 **kdaip** 制作 LEKIA 2.0 的 **Live2D 动画**，并负责**前端界面**与**语音交互**的开发。正是这些工作，让我们能在同一个界面里听到 Lekia 的回应、看到角色的表情，也看清对话如何一步步推进。
