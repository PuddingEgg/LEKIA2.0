# LEKIA 2.0

[简体中文](README.md) · **English**

**Accepted by WAICA 2026（世界人工智能大会·学术）**

**An emotional support agent that lets you see how a CBT-inspired conversation moves from one stage to the next.**

![LEKIA 2.0 WebUI with a Live2D avatar, the four-stage CBT panel and a conversation in the Homework stage](docs/live2d.jpg)

*With Live2D and speech enabled, Lekia asks whether the user would like to take away one idea or explore a possible next step.*

What should an agent do when it has advice to offer and the user says, “I just want to talk a little longer”?

LEKIA separates two decisions. **Is there enough information to offer the next step?** The stage rules decide that. **Does the user want to take it?** A language model interprets the user's reply in the context of the invitation. If the user declines, LEKIA stays in the current stage. The WebUI shows what the rules suggested and why the conversation stayed where it was.

LEKIA uses LangGraph to coordinate dialogue tasks inspired by cognitive behavioral therapy (CBT). FastAPI serves the chat interface and the stage panel. Live2D avatars, speech recognition and text-to-speech are optional. The dialogue prompts are primarily in English.

[Offline demo](#offline-demo) · [Live chat](#live-chat) · [WebUI and optional features](#webui-and-optional-features) · [Code guide](#code-guide) · [Acknowledgments](#acknowledgments)

> This is a research prototype. The active graph does not run the crisis detection branch, and the initial score is a fixed test value. Use fictional examples. Do not use LEKIA for diagnosis, treatment or crisis intervention.

## When the user declines

Imagine sending a draft to a teammate and hearing nothing back. Two thoughts come to mind. “Was my draft terrible? Are they upset with me?”

Lekia has an observation to share. First, it asks.

> **Lekia** · Would you like to hear what I noticed?<br>
> **You** · Not yet. I want to talk more.<br>
> **Lekia** · What part is hardest to sit with?

The [offline demo](demo.py) uses scripted model outputs for this fictional exchange. The graph makes the routing decisions shown below.

| Turn | Current stage | Rule hint | What happens |
| --- | --- | --- | --- |
| 3 | Assessment | Education | The profile contains two automatic thoughts. Lekia asks permission to share an observation. |
| 4 | Assessment | Education | The user declines. LEKIA clears the invitation. |
| 5–7 | Assessment | Education | The conversation continues for three turns without repeating the invitation. |
| 8 | Assessment | Education | The cooldown ends. The rules still allow an invitation, so Lekia asks again. |
| 9 | Education | Education | The user accepts. Lekia shares the observation. |

This is why the interface displays **Current stage** alongside **Rule hint**. When they differ, **Decision Rationale** shows the reason, such as `user_gate_declined` or `user_gate_cooldown`.

## How the conversation progresses

```mermaid
flowchart TD
    U["User message"] --> P["PersonaGraph · Update the profile or process an invitation reply"]
    P --> R["Check eligibility for the next stage"]
    R --> G["Consider the user's response · Stay, invite or advance"]
    G --> S{"Stage for this turn"}
    S --> A["Assessment · Understand the situation"]
    S --> E["Education · Explain the pattern"]
    S --> I["Intervention · Practice in context"]
    S --> H["Homework · Explore, practice or close"]
    H -->|Record requested| T["Generate a Markdown thought record"]
    A --> W["Reply and stage data → WebUI or CLI"]
    E --> W
    I --> W
    H -->|No tool needed| W
    T --> W
```

The graph chooses one stage per incoming message. Session state carries progress across turns.

| Stage | Task | When can Lekia offer the next step? |
| --- | --- | --- |
| **Assessment** | Explore the event, feelings and thoughts that came up. | The profile contains at least two automatic thoughts. |
| **Education** | Connect a thought to a reaction, then suggest a concrete action. | Both steps are complete. The first turn that identifies a pattern cannot also count as giving advice. |
| **Intervention** | Agree on a target and try a response in a specific situation. | The target is confirmed and the system has detected a practice attempt. |
| **Homework** | Explore possible actions, suggest a small exercise or close the conversation. | This is the final stage. The practice path can generate a thought record. |

**How does the profile change?** PersonaGraph runs structured extraction after every three eligible user messages. It tracks automatic thoughts, a narrative profile and individual claims that can be revised. Replies to stage invitations bypass extraction. The three-message buffer controls when extraction runs. The two-thought threshold controls when the first invitation becomes possible.

**What if the reply is ambiguous?** An `unclear` decision keeps the invitation pending. A `decline` clears it and starts a cooldown. The graph advances one stage only when the decision is `accept` and the rules still allow the move. The model can misinterpret the user's intent.

## Offline demo

We recommend Python 3.12. From the repository root on macOS or Linux, run the following commands.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
```

On Windows PowerShell, create and activate the environment with `python -m venv .venv` and `.\.venv\Scripts\Activate.ps1`, then run the last two commands above.

Once the dependencies are installed, the demo runs without an API key or avatar files. It prints 16 turns of state changes followed by a Markdown thought record. The replay illustrates routing behavior. It cannot measure the accuracy of the model's judgments or the effectiveness of a conversation.

## Live chat

Create a local `.env` file in the repository root. Enter your key after the equals sign and keep the file private.

```dotenv
DEEPSEEK_API_KEY=
```

```bash
python webui.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) and try *I sent a draft to my teammate yesterday and haven’t heard back.* For terminal chat, run `python agent.py`. Type `quit` to exit.

DeepSeek is the default provider. Even if you change `CBT_LLM_PROVIDER` for dialogue generation, profile extraction and invitation decisions still use DeepSeek. Live chat sends relevant text and context to model providers and may incur charges.

## WebUI and optional features

The WebUI starts in text mode and requires no Node.js build. The stage panel shows the current stage, rule hint, pending invitation, decision rationale and tool calls. Select **New Chat** to start a fresh session.

| Feature | Setup |
| --- | --- |
| Speech input | Run `python -m pip install -r requirements-voice.txt`, set `ECHOBOT_ASR_AUTO_DOWNLOAD=true`, restart and wait for the local speech models to download. |
| Spoken replies | Install the voice dependencies above and select **Read replies aloud via Edge TTS**. Reply text goes to Edge TTS. Audio files are saved in `frontend/webui/generated_audio/`. |
| Live2D | Add the [local assets](#live2d-assets) and restart. You can drag and zoom the avatar. The mouth follows the energy of the audio during playback. |
| Cross-session profiles | Off by default. With `LEKIA_LONG_MEMORY=true`, **New Chat** may save a profile and snapshots in `memory/`. Later sessions can load a summary. |

This interface is intended for one person running it locally. It has no account authentication. The server keeps sessions in memory, and the browser stores user and session IDs. Starting a new chat leaves previously generated audio and saved profiles on disk. Keep the service off the public internet.

### Live2D assets

The repository includes the integration code. Supply a Cubism 4 model and browser libraries you have permission to use. Preserve the relative paths to textures, motions and other model files.

```text
datas/avatar/avatar.model3.json
frontend/libe2d_WebSDK/Core/live2dcubismcore.min.js
frontend/webui/static/vendor/pixi.min.js
frontend/webui/static/vendor/cubism4.min.js
```

Set `LEKIA_LIVE2D_MODEL=avatar/avatar.model3.json` in your local `.env`. The frontend uses PixiJS 6 and the Cubism 4 browser build of pixi-live2d-display. In [expressions.py](frontend/webui/expressions.py), map `warm`, `curious` and `sad_empathy` to your model's expression files. Only place browser-accessible files in static directories.

## Code guide

| Question | Start here |
| --- | --- |
| Which nodes run on each turn? | `create_lekia_graph` and `create_cbt_subgraph` in [agent.py](agent.py) |
| Why did the stage change or stay the same? | `decide_stage` in [routing.py](persona_graph/routing.py) and `_apply_user_transition_gate` in [agent.py](agent.py) |
| How does the profile evolve? | [Graph](persona_graph/graph.py) · [Extraction and updates](persona_graph/nodes.py) · [State definitions](persona_graph/state.py) |
| How does state reach the interface? | [Session manager](frontend/webui/chat.py) → [FastAPI routes](frontend/webui/app.py) → [Browser interactions](frontend/webui/static/app.js) |

The offline tests cover transitions, cooldowns, the homework tool, session resets and startup without avatar assets.

```bash
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```

## Acknowledgments

Special thanks to **kdaip ** for creating the **Live2D animations** and developing the **frontend** and **voice features**. Thanks to this work, you can hear Lekia respond, see the avatar's expressions and follow the conversation through each stage in one interface.
