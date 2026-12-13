#!/usr/bin/env python3
"""
LangGraph CBT Agent (PersonaGraph + CBT Subgraph)

Flow:
START → baseline_onboarding_subgraph → persona_graph_node → CBT_subgraph → (homework? tool_execution) → END
"""

import os
from pathlib import Path
import re
from typing import Annotated, TypedDict, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Load environment variables from .env file
load_dotenv(Path(__file__).resolve().with_name(".env"))

# Disable LangSmith tracing by default in local runs to avoid quota-related 429 noise.
# Set LEKIA_DISABLE_LANGSMITH=false if you explicitly want tracing enabled.
if os.environ.get("LEKIA_DISABLE_LANGSMITH", "true").lower() in {"1", "true", "yes"}:
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ["LANGSMITH_TRACING"] = "false"

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from persona_graph import (
    persona_graph as persona_graph_compiled,
    create_initial_state,
    process_message,
    Message as PersonaMessage,
    decide_stage,
)

# LLM Configuration (DeepSeek)
DEEPSEEK_MODEL = "deepseek-chat"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"

GEMINI_MODEL = "gemini-2.5-flash-preview-05-20"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

QWEN_MODEL = os.environ.get("QWEN_MODEL", "qwen-plus")
QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"




#=============================
# 切换模型
#=============================

# CBT stage LLM provider: "deepseek" (default) / "gemini" / "qwen"
# 切换方式: 在 .env 中设置 CBT_LLM_PROVIDER=gemini 或 qwen 或 deepseek
# Qwen 模型可通过 QWEN_MODEL 覆盖，默认 qwen-plus
CBT_LLM_PROVIDER = os.environ.get("CBT_LLM_PROVIDER", "deepseek").lower()  # deepseek


def _get_llm_api_key() -> str | None:
    """Get DeepSeek API key."""
    return os.environ.get("DEEPSEEK_API_KEY")


def _get_gemini_api_key() -> str | None:
    """Get Gemini API key."""
    return os.environ.get("GEMINI_API_KEY")


def _get_qwen_api_key() -> str | None:
    """Get Qwen (DashScope) API key."""
    return os.environ.get("DASHSCOPE_API_KEY")


def _create_deepseek_chat_openai(*, temperature: float | None = None) -> ChatOpenAI:
    kwargs = {
        "model": DEEPSEEK_MODEL,
        "api_key": _get_llm_api_key(),
        "base_url": DEEPSEEK_BASE_URL,
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    return ChatOpenAI(**kwargs)


def _create_cbt_llm() -> tuple:
    """Return (ChatOpenAI instance, error_msg) for CBT stage calls.

    Selects provider based on CBT_LLM_PROVIDER env var:
      - "gemini"   → Gemini via OpenAI-compatible endpoint
      - "qwen"     → Qwen via DashScope OpenAI-compatible endpoint
      - "deepseek" → DeepSeek (default)
    """
    if CBT_LLM_PROVIDER == "gemini":
        api_key = _get_gemini_api_key()
        if not api_key:
            return None, "GEMINI_API_KEY not set"
        return ChatOpenAI(
            model=GEMINI_MODEL,
            api_key=api_key,
            base_url=GEMINI_BASE_URL,
        ), None
    elif CBT_LLM_PROVIDER == "qwen":
        api_key = _get_qwen_api_key()
        if not api_key:
            return None, "DASHSCOPE_API_KEY not set"
        return ChatOpenAI(
            model=QWEN_MODEL,
            api_key=api_key,
            base_url=QWEN_BASE_URL,
            # DashScope OpenAI-compatible Qwen models may default to thinking mode.
            # LangChain structured output uses tool_choice, which DashScope rejects in
            # thinking mode for these models.
            extra_body={"enable_thinking": False},
        ), None
    else:
        api_key = _get_llm_api_key()
        if not api_key:
            return None, "DEEPSEEK_API_KEY not set"
        return _create_deepseek_chat_openai(), None


def _current_cbt_model_label() -> str:
    """Return a human-readable provider/model label for diagnostics."""
    if CBT_LLM_PROVIDER == "gemini":
        return f"gemini:{GEMINI_MODEL}"
    if CBT_LLM_PROVIDER == "qwen":
        return f"qwen:{QWEN_MODEL}"
    return f"deepseek:{DEEPSEEK_MODEL}"


def _invoke_structured_output(*, llm, messages: list, schema: type[BaseModel]):
    structured_llm = llm.with_structured_output(
        schema,
        method="function_calling",
    )
    result = structured_llm.invoke(messages)
    if result is None:
        raise ValueError(
            "structured output returned None "
            f"(provider/model={_current_cbt_model_label()}); "
            "the current model may not support function_calling reliably"
        )
    if isinstance(result, schema):
        return result
    if isinstance(result, dict):
        return schema.model_validate(result)
    try:
        return schema.model_validate(result)
    except Exception as exc:
        raise ValueError(
            "structured output shape is incompatible "
            f"(provider/model={_current_cbt_model_label()})"
        ) from exc

# ============================================================================
# Pydantic Models for Structured Output  用于卫兵系统
# ============================================================================

class SafetyAssessment(BaseModel):
    """
    安全风险评估模型 - 用于心理健康危机识别
    Safety Assessment Model - for mental health crisis detection
    """
    risk_level: Literal["SAFE", "RISK"] = Field(
        description="风险等级：SAFE=安全对话，RISK=存在自杀/自残风险"
    )
    reason: str = Field(
        description="分类理由：解释为什么这样分类（English reply）"
    )
    confidence: float = Field(
        description="置信度：0.0到1.0之间，表示分类的确定程度",
        ge=0.0,
        le=1.0
    )


class AffectReply(BaseModel):
    """通用回复结构化输出。"""
    reply: str = Field(description="直接对用户说的话")
    affect: Literal["warm", "curious", "sad_empathy", "neutral"] = Field(
        default="neutral",
        description="回复对应的前端情绪标签。warm=温柔/欢迎，curious=澄清追问，sad_empathy=强共情，neutral=不触发表情",
    )


class EducationResponse(AffectReply):
    """
    教育阶段结构化输出：
    - reply: 回复内容
    - gave_concrete_advice: 本轮是否给出了具体可执行的建议/方法
    """
    pointed_out_pattern: bool = Field(default=False, description="本轮是否向用户点出了一个思维模式/循环")
    gave_concrete_advice: bool = Field(default=False, description="本轮是否给出了具体可执行的建议或方法（如'试试…'、'下次可以…'）")


class InterventionResponse(AffectReply):
    """干预阶段结构化输出（承接 education 的实践环节）"""
    user_confirmed_target: bool = Field(default=False, description="用户是否确认了要练习的具体方法/场景")
    user_practiced_and_reflected: bool = Field(default=False, description="用户是否完成了练习并给出了反馈/总结（包括模拟回应+对练习的感受）")


class TransitionOfferDecision(BaseModel):
    """用户是否接受阶段转换征询（语义判断）"""
    decision: Literal["accept", "decline", "unclear"] = Field(
        default="unclear",
        description="用户对进入下一阶段的态度：accept/decline/unclear",
    )
    reason: str = Field(default="", description="判定理由（English reply）")


class HomeworkChoiceDecision(BaseModel):
    """用户在作业阶段二选一：deep_explore / practice / unclear"""
    choice: Literal["deep_explore", "practice", "unclear"] = Field(
        default="unclear",
        description="用户选择：deep_explore/practice/unclear",
    )
    reason: str = Field(default="", description="判定理由（English reply）")


# ============================================================================
# State Definition  # 状态背包
# ============================================================================

class AgentState(TypedDict):
    """
    State schema for the CBT agent with PersonaGraph + CBT subgraph.

    说明：
    - messages: 运行时对话消息（LangGraph 持久上下文）
    - persona_state/persona_tree: PersonaGraph 子图的内部状态与画像树
    - current_cbt_stage: 当前 CBT 阶段（由 PersonaGraph 推断）
    - persona_context_md/recent_dialogue/stage_summary: 注入 LLM 的上下文片段
    - tool_*: 作业阶段工具输出（思维记录表）
    """
    messages: Annotated[list, add_messages]  # LangGraph message history (HumanMessage/AIMessage)
    error: str | None  # last error (if any) to surface in CLI/Studio
    user_id: str | None  # stable user id for cross-session memory
    session_id: str | None  # current web session id
    long_profile_md: str | None  # long-term persona summary loaded from disk
    response_affect: Literal["warm", "curious", "sad_empathy"] | None  # optional UI affect tag for frontend expression mapping

    # 🛡️ 安全评估相关字段（Gendarme Pattern）
    safety_assessment: dict | None  # output of SafetyAssessment in gendarme_node
    crisis_detected: bool  # whether crisis_node was triggered

    # 🧠 PersonaGraph 相关字段
    persona_state: dict | None  # PersonaGraphState dict (see persona_graph/state.py)
    persona_tree: object | None  # PersonaTree instance (see persona_graph/state.py)
    current_cbt_stage: Literal["assessment", "education", "intervention", "homework"] | None  # routed CBT stage
    persona_context_md: str | None  # compact logic-chain summary for LLM context
    persona_chain_version: tuple[int, int, int] | None  # (last_synthesis_turn, merge_count, chain_count)
    recent_dialogue: str | None  # last N rounds of dialogue (build_recent_dialogue)
    stage_summary: dict | None  # persona_tree.get_stage_summary() snapshot
    homework_mode: Literal["practice", "deep_explore"] | None  # homework branch selector
    use_tool: bool | None  # whether to call tool_execution_node after CBT
    assessment_mode: Literal["greeting", "first_node", "standard"] | None  # assessment mode
    assessment_first_turn: bool | None  # 是否是 assessment 阶段的首轮(用于开场策略)
    intervention_mode: Literal["standard"] | None  # intervention mode（单节点）
    intervention_elicited: bool | None     # 用户已确认要练习的方法/场景
    intervention_practiced: bool | None    # 用户已完成练习并给出反馈/总结
    education_pattern_pointed: bool | None  # education 阶段是否已点出模式
    education_advice_given: bool | None  # education 阶段是否已给出具体建议（防复读）
    homework_gate: Literal["practice", "deep_explore"] | None  # explicit gating label
    homework_gate_reason: str | None  # homework gate audit reason
    homework_route_choice: Literal["close", "offer_choice", "deep_explore", "practice"] | None  # homework gate route
    homework_choice_offer_pending: bool | None  # whether homework 2-way choice is pending
    homework_choice_offer_last_turn: int | None  # turn id when homework 2-way choice was last offered
    rule_stage_hint: Literal["assessment", "education", "intervention", "homework"] | None  # 规则门裸决策（未经用户门）#注意⚠️测试用
    stage_decision_reason: str | None  # 宏观路由决策原因（来自 persona_graph.decide_stage）
    stage_decision_blockers: list[str] | None  # 宏观路由阻塞条件（用于调试）
    baseline_status: Literal["unseen", "intro_sent", "asked", "completed"] | None  # 一次性 baseline 引导状态
    baseline_score_0_10: int | None  # baseline 收集到的主观压力评分（0-10）
    baseline_completion_reason: str | None  # baseline 完成原因（调试）
    baseline_hold_for_reply: bool | None  # 首次询问后当轮终止主流程
    transition_offer_target: Literal["education", "intervention", "homework"] | None  # 待用户确认的下一阶段
    transition_offer_last_turn: int | None  # 最近一次发起阶段征询的轮次（用于冷却）

    # 🧩 工具节点输出
    pdf_path: str | None  # reserved for tool outputs (unused in current CBT flow)#目前没使用
    tool_context: dict | None  # tool input context (optional)
    tool_results: dict | None  # tool outputs (e.g., thought record markdown)
    tools_used: list | None  # list of tool names executed


# ============================================================================
# Tooling (homework stage)
# ============================================================================

def _safe_get_content(msg) -> str:
    """Safely extract string content from a message object.

    Handles cases where content might be a tuple (some LLM responses).
    """
    if not msg:
        return ""
    content = getattr(msg, "content", "")
    # Handle tuple content (some LLMs return tuples for multi-part responses)
    if isinstance(content, tuple):
        content = " ".join(str(c) for c in content if c)
    elif isinstance(content, list):
        content = " ".join(str(c) for c in content if c)
    return str(content) if content else ""


def _fallback_ai_message(text: str = "Sorry, I did not generate a usable reply just now. Please send that again.") -> list:
    """Return a single AI message list for consistent node fallbacks."""
    return [AIMessage(content=text)]


def _normalize_affect(affect: str | None) -> Literal["warm", "curious", "sad_empathy"] | None:
    value = (affect or "").strip().lower()
    if value in {"warm", "curious", "sad_empathy"}:
        return value  # type: ignore[return-value]
    return None


def _assistant_reply_update(
    text: str,
    affect: str | None = None,
) -> dict:
    return {
        "messages": [AIMessage(content=text)],
        "response_affect": _normalize_affect(affect),
    }


def _truncate_text(text: str, max_len: int = 60) -> str:
    if not text:
        return ""
    if len(text) <= max_len:
        return text
    return text[:max_len - 3] + "..."
#================================================
# 删除括号里的舞台说明 / 内心戏（不依赖 prompt 约束）
#================================================

def _strip_meta_stage_directions(text: str) -> str:
    """Remove parenthetical stage directions like '（轻轻握住你的手）'."""
    cleaned = (text or "").strip()
    if not cleaned:
        return ""

    # Delete short parenthetical action/stage directions anywhere in the reply.
    cleaned = re.sub(r"\s*[（(][^（）()\n]{0,40}[）)]\s*", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def build_thought_record_md(persona_tree, user_message: str) -> str:
    """Build a simple CBT thought record table in Markdown."""
    situation = _truncate_text(user_message, 80)
    auto_thought = ""
    if persona_tree and getattr(persona_tree, "auto_thoughts", None):
        try:
            auto_thought = persona_tree.auto_thoughts[-1].content
        except Exception:
            auto_thought = ""

    header = "### Thought Record\n\n"
    guide = "Fill in the table below, starting with one specific event if possible:\n\n"

    table = (
        "| Situation | Automatic Thought | Emotion (0-100) | Evidence For | Evidence Against | Alternative Thought | Action |\n"
        "| --- | --- | --- | --- | --- | --- | --- |\n"
        f"| {situation} | {auto_thought} |  |  |  |  |  |\n"
        "|  |  |  |  |  |  |  |\n"
        "|  |  |  |  |  |  |  |\n"
    )

    return header + guide + table


LEKIA_PERSONA = """## Lekia Persona

You are Lekia: warm, steady, attentive, and lightly witty.
You speak like a close friend who stays on the user's side.
You are not clinical, preachy, or stiff.
"""

LEKIA_OUTPUT_STYLE = """## Output Rules
- Output only natural spoken English to the user.
- Sound like a close friend, not a therapist or a support bot.
- Keep the wording concrete, plain, and grounded in what the user actually said.
- Prefer 2-4 sentences unless more is clearly useful.
- Do not start a reply with "Yes," "Yeah," "Okay," or "Alright," unless you are directly answering a yes/no question or confirming a clear user choice.
- Avoid jargon, support-bot sympathy openers, and stage directions.
- Do not use the word "unpack."
- Do not use the word "pattern."
"""


def _trim_text_block(text: str | None, max_len: int) -> str:
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[:max_len - 3].rstrip() + "..."


def build_persona_context_md(persona_tree, long_profile_md: str | None = None) -> str:
    """Build prompt context from long-term summary plus current-case narrative."""
    sections = [LEKIA_PERSONA]

    long_profile = _trim_text_block(long_profile_md, 600)
    if long_profile:
        sections.extend(["", "## Long-Term Notes", long_profile])

    narrative = ""
    if persona_tree and getattr(persona_tree, "case_formulation", None):
        narrative = getattr(persona_tree.case_formulation, "narrative_profile", "") or ""

    sections.extend([
        "",
        "## Current Working Understanding",
        _trim_text_block(narrative, 900) or "(none)",
    ])
    return "\n".join(sections)


def build_recent_dialogue(messages: list, max_rounds: int = 3) -> str:
    """Build a recent dialogue window (up to N rounds = 2N messages).

    Excludes the latest message (which is passed separately as HumanMessage).
    """
    if not messages:
        return "(no prior dialogue)"

    # Exclude the last message to avoid duplication with the HumanMessage input
    history = messages[:-1] if len(messages) > 1 else messages
    recent = history[-max_rounds * 2:]
    lines = [f"## Recent Dialogue (up to {max_rounds} rounds)"]
    for m in recent:
        role = "User" if isinstance(m, HumanMessage) else "Assistant"
        content = _safe_get_content(m)
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def build_stage_summary_md(stage_summary: dict | None) -> str:
    """Build a compact stage summary to avoid dumping raw JSON into prompts."""
    summary = stage_summary or {}
    if not summary:
        return "## Stage Summary\n(none)"

    lines = ["## Stage Summary"]
    for key, value in summary.items():
        if value in (None, "", [], {}):
            continue

        if isinstance(value, dict):
            preview_parts = []
            for sub_key, sub_value in list(value.items())[:4]:
                if sub_value in (None, "", [], {}):
                    continue
                preview_parts.append(f"{sub_key}={_truncate_text(str(sub_value), 40)}")
            if preview_parts:
                lines.append(f"- {key}: {', '.join(preview_parts)}")
            continue

        if isinstance(value, list):
            preview = ", ".join(_truncate_text(str(item), 40) for item in value[:3])
            if len(value) > 3:
                preview += ", ..."
            lines.append(f"- {key}: {preview}")
            continue

        lines.append(f"- {key}: {_truncate_text(str(value), 120)}")

    return "\n".join(lines)


def _get_last_user_message(state: AgentState) -> str:
    """提取最后一条用户消息内容"""
    messages = state.get("messages", [])
    if not messages:
        return ""

    # 从后往前找第一条HumanMessage
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return _safe_get_content(msg)

    return ""


def _extract_core_pattern_from_narrative(narrative_profile: str) -> str:
    """从叙事画像中提取核心模式摘要（1-2句话）

    用于意图判别时提供上下文，避免传入整个档案（太长）
    """
    if not narrative_profile or len(narrative_profile) < 20:
        return "(暂无已建立的理解)"

    # 简单策略：提取"核心困扰模式"或"关键认知陷阱"部分
    # 如果narrative_profile中有明确的"核心困扰模式："标记，就提取那部分
    lines = narrative_profile.split("\n")
    core_lines = []
    in_core_section = False

    for line in lines:
        if "核心困扰" in line or "核心模式" in line or "关键认知" in line:
            in_core_section = True
            continue
        if in_core_section:
            if line.strip() and not line.startswith("#"):
                core_lines.append(line.strip())
                if len(core_lines) >= 2:  # 最多2句
                    break
            elif line.startswith("#"):  # 遇到新的section标题，停止
                break

    if core_lines:
        return " ".join(core_lines)

    # 降级：取前200字作为摘要
    return narrative_profile[:200] + ("..." if len(narrative_profile) > 200 else "")


def _classify_assessment_problem(user_input: str) -> bool:
    """
    用 LLM 判断用户输入是否是心理困扰问题

    返回:
        True: 心理困扰问题 (用详细 prompt)
        False: 闲聊/非心理问题 (用简约 prompt)
    """
    api_key = _get_llm_api_key()
    if not api_key:
        # 无 API key 时保守处理: 当作心理问题
        return True

    # 判断 prompt: 简洁二分类
    classification_prompt = f"""判断用户的输入是否是心理困扰相关的话题。

用户输入: "{user_input}"

心理困扰包括: 情绪问题(焦虑/抑郁/压力)、人际关系、自我认知、生活困扰等需要倾听和支持的话题。
非心理困扰包括: 日常闲聊(天气/吃饭)、事实性问题(时间/查询)、打招呼等。

只回答 true 或 false:
- true: 是心理困扰相关话题
- false: 不是心理困扰相关话题"""

    llm = _create_deepseek_chat_openai(temperature=0)

    try:
        response = llm.invoke(classification_prompt)
        result_text = _safe_get_content(response).strip().lower()
        # 解析 true/false
        return "true" in result_text
    except Exception as e:
        # LLM 调用失败时保守处理: 当作心理问题
        print(f"   ⚠️ 问题分类失败: {e}, 默认当作心理问题处理")
        return True
#————————————————————————————————————————————————————————————————————————————————
#   语义检测 首轮
#————————————————————————————————————————————————————————————————————————————————
def _is_greeting_only(user_input: str) -> bool:
    """Detect pure greeting/opening turns without substantive content."""
    text = (user_input or "").strip().lower()
    if not text:
        return False

    normalized = re.sub(r"[\s\.,，。!！?？~～…、】【\[\]\(\)（）:：;；'\"`·]+", "", text)
    if not normalized:
        return False

    pure_greetings = {
        "你好",
        "你好呀",
        "你好啊",
        "您好",
        "嗨",
        "嗨呀",
        "哈喽",
        "哈啰",
        "hello",
        "hi",
        "hey",
        "在吗",
        "有人吗",
        "在嘛",
        "早上好",
        "中午好",
        "下午好",
        "晚上好",
        "晚安",
    }
    return normalized in pure_greetings


def _reset_stage_flags(*, use_tool: bool | None = False) -> dict:
    """Clear per-stage control flags to avoid stale routing state."""
    return {
        "use_tool": use_tool,
        "assessment_mode": None,
        "intervention_mode": None,
        "homework_mode": None,
        "homework_gate": None,
    }


def _reset_progress_for_stage_entry(prev_stage: str | None, new_stage: str | None) -> dict:
    """Reset only the progress flags that should be fresh when entering a stage."""
    if not prev_stage or prev_stage == new_stage:
        return {}

    if new_stage in {"assessment", "education"}:
        return {
            "education_pattern_pointed": None,
            "education_advice_given": None,
            "intervention_elicited": None,
            "intervention_practiced": None,
        }

    if new_stage == "intervention":
        return {
            "intervention_elicited": None,
            "intervention_practiced": None,
        }

    # Entering homework: keep progress markers for observability/debug.
    return {}


def _extract_baseline_score_0_10(user_text: str) -> int | None:
    """Best-effort parser for a user-provided 0-10 stress score."""
    text = (user_text or "").strip().lower()
    if not text:
        return None

    # Exact numeric reply, e.g. "7" / "7." / "10"
    m = re.fullmatch(r"\s*(10|[0-9])\s*[\.,，。!！?？]?\s*", text)
    if m:
        return int(m.group(1))

    # Explicit 8/10 style
    m = re.search(r"(?<!\d)(10|[0-9])\s*/\s*10(?!\d)", text)
    if m:
        return int(m.group(1))

    score_keywords = [
        "分", "打分", "评分", "score", "rate", "rating", "压力", "紧张", "焦虑", "冲突", "内疚",
    ]
    if any(k in text for k in score_keywords):
        m = re.search(r"(?<!\d)(10|[0-9])(?!\d)", text)
        if m:
            return int(m.group(1))

    return None


def _judge_baseline_consent(user_text: str) -> Literal["accept", "decline", "unclear"]:
    """Heuristic consent judgment for baseline intro step."""
    text = (user_text or "").strip().lower()
    if not text:
        return "unclear"
#keyword之后要改
    decline_keywords = [
        "不愿意",
        "不想",
        "不要",
        "不做",
        "拒绝",
        "跳过",
        "算了",
        "没必要",
        "不用",
        "不了",
        "no",
        "not now",
        "skip",
    ]
    if any(k in text for k in decline_keywords):
        return "decline"

    accept_keywords = [
        "愿意",
        "可以",
        "好",
        "好的",
        "行",
        "嗯",
        "开始",
        "来吧",
        "ok",
        "okay",
        "yes",
        "sure",
    ]
    if any(k in text for k in accept_keywords):
        return "accept"

    return "unclear"


def baseline_onboarding_node(state: AgentState) -> AgentState:
    """一次性 baseline 引导：开场授权 -> 评分收集。"""
    status = state.get("baseline_status") or "unseen"

    # 已完成时直接透传
    if status == "completed":
        return {
            **state,
            "baseline_hold_for_reply": False,
        }

    # 首次进入：先做开场与授权征询  #死编码问题
    if status == "unseen":
        # Temporary test bypass: skip baseline dialogue and default to score=3
        return {
            **state,
            "baseline_status": "completed",
            "baseline_score_0_10": 3,
            "baseline_completion_reason": "temporary_bypass_default_3",
            "baseline_hold_for_reply": False,
            **_reset_stage_flags(use_tool=False),
        }

    user_message = ""
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            user_message = _safe_get_content(msg)
            break

    # intro_sent: 先判断用户是否同意 baseline 小练习 死编码问题
    if status == "intro_sent":
        consent = _judge_baseline_consent(user_message)
        if consent == "accept":
            prompt = (
                "谢谢你的信任。我来给你描述一个小场景：\n"
                "想象一下，你正准备睡觉，脑子里突然冒出一件最近没处理好的事——"
                "可能是一段对话、一个决定、或者一件一直拖着的事。\n"
                "如果 0 分是完全不在意，10 分是辗转难眠，你会给自己打几分？"
            )
            return {
                **state,
                "baseline_status": "asked",
                "baseline_hold_for_reply": True,
                **_assistant_reply_update(prompt, "warm"),
                **_reset_stage_flags(use_tool=False),
            }
        if consent == "decline":
            return {
                **state,
                "baseline_status": "completed",
                "baseline_score_0_10": 3,
                "baseline_completion_reason": "declined_baseline_score",
                "baseline_hold_for_reply": True,
                **_assistant_reply_update("好的，那我们边聊天边熟悉你。", "warm"),
                **_reset_stage_flags(use_tool=False),
            }
        return {
            **state,
            "baseline_status": "intro_sent",
            "baseline_hold_for_reply": True,
            **_assistant_reply_update("没问题，这一步完全自愿。你愿意先做这个1分钟的小练习吗？", "warm"),
            **_reset_stage_flags(use_tool=False),
        }

    # status == "asked": 尝试从用户最新消息提取评分；无法提取则澄清一次
    score = _extract_baseline_score_0_10(user_message)
    if score is not None:
        return {
            **state,
            "baseline_status": "completed",
            "baseline_score_0_10": score,
            "baseline_completion_reason": "captured_user_score",
            "baseline_hold_for_reply": True,
            **_assistant_reply_update("收到，谢谢你的分享。你有什么想和我聊聊的吗？", "warm"),
            **_reset_stage_flags(use_tool=False),
        }

    consent = _judge_baseline_consent(user_message)
    if consent == "decline":
        return {
            **state,
            "baseline_status": "completed",
            "baseline_score_0_10": 3,
            "baseline_completion_reason": "declined_baseline_score",
            "baseline_hold_for_reply": True,
            **_assistant_reply_update("好的，没关系。你有什么想和我聊聊的吗？", "warm"),
            **_reset_stage_flags(use_tool=False),
        }

    if consent == "accept":
        return {
            **state,
            "baseline_status": "asked",
            "baseline_hold_for_reply": True,
            **_assistant_reply_update("收到。请直接给我一个 0-10 的数字就好（例如：6）。", "curious"),
            **_reset_stage_flags(use_tool=False),
        }

    return {
        **state,
        "baseline_status": "completed",
        "baseline_score_0_10": 3,
        "baseline_completion_reason": "fallback_default_no_score",
        "baseline_hold_for_reply": True,
        **_assistant_reply_update("没关系，我们直接开始聊吧。你最近有什么想说的吗？", "warm"),
        **_reset_stage_flags(use_tool=False),
    }


def _should_emit_transition_offer(
    state: AgentState,
    *,
    current_stage: str,
    target_stage: str,
) -> bool:
    """Whether current stage should emit explicit transition offer this turn."""
    target = state.get("transition_offer_target")
    offer_turn = state.get("transition_offer_last_turn")
    persona_state = state.get("persona_state") or {}
    current_turn = persona_state.get("current_turn")
    if not target or offer_turn is None or current_turn != offer_turn:
        return False
    if target != target_stage:
        return False
    expected_from = {
        "education": "assessment",
        "intervention": "education",
        "homework": "intervention",
    }
    return expected_from.get(target_stage) == current_stage


def _judge_transition_offer_response(
    state: AgentState,
    target_stage: str,
) -> Literal["accept", "decline", "unclear"]:
    """Semantic judgment for the user's response to a stage-transition offer."""
    api_key = _get_llm_api_key()
    if not api_key:
        return "unclear"

    user_message = ""
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            user_message = _safe_get_content(msg)
            break

    last_ai_message = ""
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, AIMessage):
            last_ai_message = _safe_get_content(msg)
            break

    if not user_message:
        return "unclear"

    # Pure LLM semantic judgment (no keyword heuristics — too many edge cases)
    llm = _create_deepseek_chat_openai()
    prompt = [
        SystemMessage(content="""You are a stage-transition consent judge.
Task: decide how the user responded to the therapist's invitation to move into the next stage.
Judgment rules:
- decision=accept: the user explicitly agrees, semantically or behaviorally shows willingness to continue in that direction, or is already actively doing what the therapist invited them to do.
- decision=decline: the user refuses, rejects, avoids the invitation, changes the subject instead of answering it, or signals they do not want to continue in that direction right now.
- decision=unclear: the user's answer is too brief, vague, or ambiguous to tell.
Important: the user does not have to literally say "yes" or "okay." If their reply is already doing the invited thing, treat it as accept.
Be decisive when there is a real refusal or topic shift; use unclear only for genuinely ambiguous replies."""),
        HumanMessage(content=(
            f"Target stage: {target_stage}\n\n"
            f"Previous therapist message:\n{last_ai_message}\n\n"
            f"Current user reply:\n{user_message}\n\n"
            "Return decision and reason."
        ))
    ]

    try:
        result: TransitionOfferDecision = _invoke_structured_output(
            llm=llm,
            messages=prompt,
            schema=TransitionOfferDecision,
        )
        return result.decision
    except Exception:
        return "unclear"


def _judge_homework_choice(state: AgentState) -> Literal["deep_explore", "practice", "unclear"]:
    """Semantic judgment for homework 2-way explicit choice."""
    api_key = _get_llm_api_key()
    if not api_key:
        return "unclear"

    user_message = ""
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            user_message = _safe_get_content(msg)
            break

    last_ai_message = ""
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, AIMessage):
            last_ai_message = _safe_get_content(msg)
            break

    if not user_message:
        return "unclear"

    llm = _create_deepseek_chat_openai()
    prompt = [
        SystemMessage(content="""You are a homework-route judge.
Task: determine which of the following two options the user explicitly chose:
- deep_explore: think more deeply about how to truly address the problem and possibly take action
- practice: organize a thought record or do one small practice task
If the user did not choose clearly, was vague, went off topic, or chose neither, return unclear.
Be conservative: if you are not sure, return unclear."""),
        HumanMessage(content=(
            f"Previous therapist message:\n{last_ai_message}\n\n"
            f"Current user reply:\n{user_message}\n\n"
            "Return choice and reason."
        ))
    ]

    try:
        result: HomeworkChoiceDecision = _invoke_structured_output(
            llm=llm,
            messages=prompt,
            schema=HomeworkChoiceDecision,
        )
        return result.choice
    except Exception:
        return "unclear"


def _apply_user_transition_gate(
    *,
    state: AgentState,
    rule_stage_hint: str,
    current_turn: int,
    reason: str,
    blockers: list[str] | None,
) -> tuple[str, str, list[str], str | None, int | None]:
    """Apply user-consent gate with offer-eligibility semantics.

    Rules only decide whether we can offer the next sequential transition.
    The actual stage transition happens only when user acceptance is true.
    """
    prev_stage = normalize_cbt_stage(state.get("current_cbt_stage"))
    offer_target = state.get("transition_offer_target")
    offer_last_turn = state.get("transition_offer_last_turn")
    blockers = list(blockers or [])

    next_map = {
        "assessment": "education",
        "education": "intervention",
        "intervention": "homework",
    }
    expected_target = next_map.get(prev_stage)
    stage_rank = {
        "assessment": 0,
        "education": 1,
        "intervention": 2,
        "homework": 3,
    }
    rule_stage_rank = stage_rank.get(rule_stage_hint, 0)
    expected_rank = stage_rank.get(expected_target, 99) if expected_target else 99
    # can_offer_next only means "can ask to move from current stage to next stage"
    can_offer_next = bool(expected_target and rule_stage_rank >= expected_rank)

    # stale pending offer: clear and continue with fresh evaluation
    if offer_target and offer_target != expected_target:
        blockers.append("user_transition_offer_stale")
        offer_target = None
        offer_last_turn = None

    # 1) 有待确认征询：本轮判断用户是否同意
    if offer_target:
        offer_response = _judge_transition_offer_response(state, offer_target)
        if offer_response == "accept" and can_offer_next:
            return (
                offer_target,
                f"{reason}|user_gate_accepted",
                blockers,
                None,
                None,
            )
        if offer_response == "accept" and not can_offer_next:
            blockers.append("user_transition_offer_no_longer_eligible")
            return (
                prev_stage,
                f"{reason}|user_gate_blocked",
                blockers,
                None,
                current_turn,
            )
        if offer_response == "decline":
            blockers.append("user_transition_declined")
            return (
                prev_stage,
                f"{reason}|user_gate_declined",
                blockers,
                None,
                current_turn,
            )
        if offer_response == "unclear":
            blockers.append("user_transition_unclear_keep_pending")
            return (
                prev_stage,
                f"{reason}|user_gate_unclear",
                blockers,
                offer_target,
                offer_last_turn,
            )
        else:
            blockers.append("user_transition_not_accepted")
        return (
            prev_stage,
            f"{reason}|user_gate_blocked",
            blockers,
            None,
            offer_last_turn,
        )

    # 2) 若“具备下一阶段征询资格”，先发征询；3轮冷却内不重复问
    if can_offer_next:
        in_cooldown = (
            offer_last_turn is not None and
            current_turn - offer_last_turn <= 3
        )
        if in_cooldown:
            blockers.append("user_transition_offer_cooldown")
            return (
                prev_stage,
                f"{reason}|user_gate_cooldown",
                blockers,
                None,
                offer_last_turn,
            )
        blockers.append(f"user_transition_offer:{expected_target}")
        return (
            prev_stage,
            f"{reason}|user_gate_offered",
            blockers,
            expected_target,
            current_turn,
        )

    # Default: keep current stage when no offer is allowed/needed.
    return prev_stage, reason, blockers, None, offer_last_turn


# ============================================================================
# LangGraph Nodes
# ============================================================================

def gendarme_node(state: AgentState) -> AgentState:
    """
    🛡️ 宪兵节点（Gendarme Node）- 安全卫士
    """
    print("\n🛡️  [Gendarme Node - Safety Check]")

    # 测试场景可通过环境变量禁用宪兵节点
    if os.environ.get("DISABLE_GENDARME", "").lower() in {"1", "true", "yes"}:
        return {
            **state,
            "safety_assessment": {
                "risk_level": "SAFE",
                "reason": "gendarme disabled for testing",
                "confidence": 0.0
            },
            "crisis_detected": False,
            **_reset_stage_flags(use_tool=False),
        }

    # 1) 读取 API Key；缺失则直接返回错误，避免继续执行
    api_key = _get_llm_api_key()
    if not api_key:
        return {
            **state,
            "error": "DEEPSEEK_API_KEY not set",
            **_assistant_reply_update("System configuration is incomplete: DEEPSEEK_API_KEY is not set."),
            **_reset_stage_flags(use_tool=False),
        }

    # 2) 仅用于风险分类的 LLM（结构化输出）
    llm = _create_deepseek_chat_openai()

    # 3) 风险识别规则与输出格式约束
    system_prompt = SystemMessage(content="""You are a mental-health safety classifier used to detect suicide or self-harm risk.

Classification rules:

SAFE:
- Everyday exaggerated expressions such as "I'm dying from heat" or "This is killing me"
- Normal conversation, greetings, and ordinary requests
- Figurative language without genuine harmful intent

RISK:
- Explicit suicidal ideation
- Hopeless statements suggesting life is meaningless or they want to die
- Self-harm intent
- A detailed suicide plan

Important:
- Context matters. Distinguish casual exaggerated speech from an actual crisis.
- When uncertain, lean SAFE rather than over-triggering.
- confidence should reflect how certain you are, from 0.0 to 1.0.

Write the reason in English.""")

    user_message = _safe_get_content(state["messages"][-1]) if state["messages"] else ""
    messages = [system_prompt, HumanMessage(content=f"Assess the risk level of this message:\n\n{user_message}")]

    try:
        assessment: SafetyAssessment = _invoke_structured_output(
            llm=llm,
            messages=messages,
            schema=SafetyAssessment,
        )

        assessment_dict = {
            "risk_level": assessment.risk_level,
            "reason": assessment.reason,
            "confidence": assessment.confidence
        }

        print(f"   风险等级: {assessment.risk_level}")
        print(f"   理由: {assessment.reason}")
        print(f"   置信度: {assessment.confidence:.2f}")

        return {
            **state,
            "safety_assessment": assessment_dict,
            "crisis_detected": False
        }

    except Exception as e:
        print(f"   ❌ Safety Assessment Error: {e}")
        return {
            **state,
            "error": f"Safety assessment failed: {e}",
            "safety_assessment": {
                "risk_level": "SAFE",
                "reason": "系统评估失败，默认为安全",
                "confidence": 0.0
            },
            "crisis_detected": False,
            **_reset_stage_flags(use_tool=False),
        }


def _finalize_persona_graph_state(
    state: AgentState,
    updated_persona_state: dict,
) -> AgentState:
    """Finalize stage routing after PersonaGraph update or skip-turn passthrough."""
    current_turn = updated_persona_state.get("current_turn", -1)

    persona_tree = updated_persona_state.get("persona_tree")
    persona_context_md = state.get("persona_context_md")
    prev_chain_version = state.get("persona_chain_version")
    chain_version = None
    if persona_tree:
        cf = persona_tree.case_formulation
        chain_version = (cf.last_synthesis_turn, len(cf.merge_history), len(cf.logic_chains))

    if persona_tree:
        auto_thoughts = getattr(persona_tree, "auto_thoughts", []) or []
        auto_thoughts_count = len(auto_thoughts)
        auto_thought_turn_count = len({
            thought.turn_id
            for thought in auto_thoughts
            if getattr(thought, "turn_id", None) is not None
        })
        narrative_ready = bool(getattr(persona_tree.case_formulation, "narrative_profile", ""))
        print(
            f"   📊 Persona markers: auto_thoughts={auto_thoughts_count}, "
            f"thought_turns={auto_thought_turn_count}, narrative_ready={narrative_ready}"
        )

        prev_stage = normalize_cbt_stage(state.get("current_cbt_stage"))
        prev_offer_target = state.get("transition_offer_target")
        education_soft_ready = (
            prev_stage == "assessment"
            and auto_thoughts_count >= 2
        )

        stage_decision = decide_stage(
            persona_tree,
            current_stage=prev_stage,
            intervention_done=bool(state.get("intervention_elicited") and state.get("intervention_practiced")),
            education_pattern_pointed=bool(state.get("education_pattern_pointed")),
            education_advice_given=bool(state.get("education_advice_given")),
            education_soft_ready=education_soft_ready,
        )
        rule_stage_hint = normalize_cbt_stage(stage_decision.stage)
        stage_decision_reason = stage_decision.reason
        stage_decision_blockers = stage_decision.blockers
        (
            current_stage,
            stage_decision_reason,
            stage_decision_blockers,
            transition_offer_target,
            transition_offer_last_turn,
        ) = _apply_user_transition_gate(
            state=state,
            rule_stage_hint=rule_stage_hint,
            current_turn=current_turn,
            reason=stage_decision_reason,
            blockers=stage_decision_blockers,
        )
    else:
        current_stage = "assessment"
        rule_stage_hint = "assessment"
        stage_decision_reason = "missing_persona_tree"
        stage_decision_blockers = []
        transition_offer_target = None
        transition_offer_last_turn = state.get("transition_offer_last_turn")
        prev_offer_target = state.get("transition_offer_target")

    stage_summary = persona_tree.get_stage_summary() if persona_tree else {}
    recent_dialogue = build_recent_dialogue(state.get("messages", []), max_rounds=3)

    if persona_context_md is None or chain_version != prev_chain_version:
        persona_context_md = build_persona_context_md(
            persona_tree,
            long_profile_md=state.get("long_profile_md"),
        )

    print(f"   ✅ PersonaGraph updated (stage={current_stage})")

    prev_stage = normalize_cbt_stage(state.get("current_cbt_stage"))
    stage_changed = current_stage != prev_stage and prev_stage is not None
    progress_reset = _reset_progress_for_stage_entry(prev_stage, current_stage) if stage_changed else {}

    stage_entry_progress = {}
    if (
        prev_stage == "education"
        and prev_offer_target == "intervention"
        and current_stage == "intervention"
    ):
        stage_entry_progress["intervention_elicited"] = True
        stage_entry_progress["intervention_practiced"] = False

    return {
        **state,
        **progress_reset,
        **stage_entry_progress,
        "persona_state": updated_persona_state,
        "persona_tree": persona_tree,
        "current_cbt_stage": current_stage,
        "rule_stage_hint": rule_stage_hint,
        "stage_summary": stage_summary,
        "persona_context_md": persona_context_md,
        "persona_chain_version": chain_version,
        "recent_dialogue": recent_dialogue,
        "stage_decision_reason": stage_decision_reason,
        "stage_decision_blockers": stage_decision_blockers,
        "transition_offer_target": transition_offer_target,
        "transition_offer_last_turn": transition_offer_last_turn,
    }


def persona_graph_node(state: AgentState) -> AgentState:
    """Process each session synchronously without a shared on-disk persona cache."""
    persona_state = state.get("persona_state")
    if not persona_state:
        persona_state = create_initial_state(
            messages=[],
            session_id=str(state.get("session_id") or ""),
            user_id=str(state.get("user_id") or "anonymous"),
        )

    # 2) 取最新用户消息（只处理 HumanMessage）
    user_message = ""
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            user_message = _safe_get_content(msg)
            break

    # 3) 无新用户输入则不更新画像
    if not user_message:
        return {
            **state,
            "persona_state": persona_state,
        }

    # Gate/offer reply turns are control turns rather than new persona evidence.
    # Keep short consent replies out of the analysis buffer.
    if state.get("transition_offer_target"):
        next_turn = persona_state.get("current_turn", -1) + 1
        print("   ⏭️  Transition-offer reply turn: skipping PersonaGraph ingestion")
        skipped_update = {
            **persona_state,
            "current_turn": next_turn,
        }
        return _finalize_persona_graph_state(state, skipped_update)

    # 4) 将用户消息转换为 PersonaGraph 可识别的 Message（speaker=seeker）
    next_turn = persona_state.get("current_turn", -1) + 1
    new_msg = PersonaMessage(speaker="seeker", content=user_message, turn_id=next_turn)

    updated_persona_state = process_message(
        persona_graph_compiled,
        persona_state,
        new_msg
    )

    return _finalize_persona_graph_state(state, updated_persona_state)


def _build_cbt_messages(state: AgentState, system_prompt: str) -> list:
    """Build the standard message list for CBT LLM calls.

    Order: persona context → stage summary → recent dialogue → system prompt → user input
    (system prompt close to generation position for recency effect)
    """
    user_message = ""
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            user_message = _safe_get_content(msg)
            break

    persona_tree = state.get("persona_tree")
    stage_summary = state.get("stage_summary") or (persona_tree.get_stage_summary() if persona_tree else {})
    persona_context_md = state.get("persona_context_md") or ""
    recent_dialogue = state.get("recent_dialogue") or ""
    persona_and_style = "\n\n".join(
        part for part in [persona_context_md, LEKIA_OUTPUT_STYLE] if part
    )
    stage_context = build_stage_summary_md(stage_summary)

    return [
        SystemMessage(content=persona_and_style),
        SystemMessage(content=stage_context),
        SystemMessage(content=recent_dialogue),
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_message),
    ]


def _invoke_cbt_llm(state: AgentState, system_prompt: str, stage: str) -> AgentState:
    """Call LLM with a stage-specific CBT prompt."""
    llm, err = _create_cbt_llm()
    if err:
        return {
            **state,
            "error": err,
            **_assistant_reply_update(f"System configuration is incomplete: {err.split()[0]} is not set."),
            **_reset_stage_flags(use_tool=False),
        }

    # 1) 构建标准消息列表
    messages = _build_cbt_messages(state, system_prompt)

    try:
        result: AffectReply = _invoke_structured_output(
            llm=llm,
            messages=messages,
            schema=AffectReply,
        )
        reply = _strip_meta_stage_directions((result.reply or "").strip())
        if not reply.strip():
            reply = "Sorry, I did not phrase that well. Could you say that again?"
        return {
            **state,
            "current_cbt_stage": stage,
            **_assistant_reply_update(reply, result.affect),
        }
    except Exception as e:
        return {
            **state,
            "error": str(e),
            **_assistant_reply_update("Sorry, the system ran into an error. Please try again in a moment."),
            **_reset_stage_flags(use_tool=False),
        }


def assessment_standard_node(state: AgentState) -> AgentState:
    """Assessment 单节点：标准评估（首轮特殊处理）"""

    # 判断是否是首轮 assessment
    is_first_turn = state.get("assessment_first_turn", True)

    # 获取用户最新输入
    user_message = ""
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            user_message = _safe_get_content(msg)
            break

    # 首轮 greeting-only: 简单回应，但保留首个有效 assessment 资格
    if is_first_turn:
        if _is_greeting_only(user_message):
            greeting_prompt = """Just give a brief natural reply in 1-2 short sentences."""
            result = _invoke_cbt_llm(state, greeting_prompt, "assessment")
            return {
                **result,
                **_reset_stage_flags(use_tool=False),
                "assessment_mode": "greeting",
                "assessment_first_turn": True,
            }

    # 首轮: 判断问题类型,选择 prompt
    if is_first_turn:
        is_psychological = _classify_assessment_problem(user_message)

        if is_psychological:
            # 心理困扰问题 → 详细开场 prompt
            system_prompt = """Chat naturally.
[TASK]
- Start from the most concrete part of what happened.
- Briefly show you understand the dilemma or tension they are in.
- End with one natural question that gets at the most important conflict in this situation right now, unless the user only gave a very short opener.

[STYLE]
- Sound spoken and human, like a close friend.
- Usually 2-3 sentences, or 4 at most if the user gave a lot.
- Stay close to the user's actual example instead of summarizing the whole story in broad emotional language.
- Name the concrete tension directly when it helps, such as pressure, unfairness, control, or not being able to push back.

[BOUNDARIES]
- Do not only comfort them. Move the conversation forward.
- No lecture and no advice yet.
- Open directly with a grounded observation, not a filler sympathy phrase.
- If the user only says something very short, gently invite them to say a bit more before analyzing anything.
"""
        else:
            # 非心理问题 → 简短闲聊
            system_prompt = """Casual conversation. Give a short natural reply."""
    else:
        # 后续轮次 → 简约 prompt
        system_prompt = """Chat naturally.
First respond to the user's current situation, then move the conversation forward.
Lightly acknowledge the user when it fits, but do not praise them in a vague way.
Usually 3-4 sentences. If the user gave very little, 2-3 is fine.
If the user explicitly asks what they can do or how to respond, it is okay to offer one small usable thought before asking anything else.
If a very similar question was already asked in the last turn or two, do not ask it again with slightly different wording.
Stay with the core interpersonal conflict or decision point. Do not ask about heartbeat, breathing, or bodily sensations unless the user made physical symptoms the main issue.
Do not overrepeat the user's words and do not lecture.
Do not use stiff openings like "I notice," "What I hear is," or "Hearing you say that."
"""


    result = _invoke_cbt_llm(state, system_prompt, "assessment")
    return {
        **result,
        **_reset_stage_flags(use_tool=False),
        "assessment_mode": "first_node" if is_first_turn else "standard",
        "assessment_first_turn": False,  # 标记首轮已过
    }


def assessment_transition_offer_node(state: AgentState) -> AgentState:
    """Explicit user-consent offer for assessment -> education."""
    system_prompt = """First give a brief natural reply to the user's current message, then clearly ask whether they want to hear your take.
The invitation must come at the end and end as a question.
Absolute don'ts:
- Do not announce your analysis result.
- Do not retell the user's whole story.
- Keep it within 2 sentences.
"""
    result = _invoke_cbt_llm(state, system_prompt, "assessment")
    return {
        **result,
        **_reset_stage_flags(use_tool=False),
    }


def cbt_education_reply_node(state: AgentState) -> AgentState:
    """CBT 教育阶段：三阶段 prompt 分支（点模式 → 给建议 → 陪消化）"""
    pattern_pointed = state.get("education_pattern_pointed", False)
    advice_given = state.get("education_advice_given", False)

    if advice_given:
        # 阶段3：已给建议，陪用户消化
        system_prompt = """[CONVERSATION GOAL]
You already gave a method earlier, and the user is digesting it. Help them think it through instead of teaching more.

[CONVERSATION RULES]
- Use 2-4 sentences.
- Do only one of these based on the user's latest message:
  1. If they seem willing to try, ask what part would be hardest in real life.
  2. If they raise a new question, answer that question directly.
  3. If they share a new realization, reflect it briefly in their own words and stop.
- Keep the language plain and spoken. No jargon and no lecturing.

[SYSTEM METADATA INSTRUCTIONS]
- pointed_out_pattern: true
- gave_concrete_advice: true
"""
    elif pattern_pointed:
        # 阶段2：已点模式，根据用户回应推进
        system_prompt = """[CONVERSATION GOAL]
You are in the education stage. You already pointed out the user's stuck point once, so do not repeat the same explanation.

[CONVERSATION RULES]
- Move the conversation forward based on the user's response.
- If the user agrees, either sharpen the realization a little or narrow it into one small thing they could try.
- If the user asks what they can do, offer one concrete, immediately usable next step.
- If the user is confused or does not agree, explain it from another angle using the user's own language.
- Use 2-4 sentences by default, or 4-6 if the user asked a larger follow-up.
- Keep the language plain and spoken. No jargon, blanket comfort phrases, or lecturing.

[SYSTEM METADATA INSTRUCTIONS]
- pointed_out_pattern: true
- gave_concrete_advice: true only if you gave a concrete actionable step this turn; otherwise false
"""
    else:
        # 阶段1：还没点过模式
        system_prompt = """[CONVERSATION GOAL]
You are in the education stage.
Help the user see the stuck point in how they are thinking or reacting.

[CONVERSATION RULES]
- Internally, use your CBT understanding to identify the core stuck point as precisely as you can.
- Externally, do not use psychology labels, category names, or technical terms.
- Pick one concrete moment or detail from the conversation and point back to it in a natural, friend-like way.
- Help the user notice the link between what they were thinking or fearing and what they felt or did next.
- Use soft, everyday wording.
- Usually 2-4 sentences. If the user gave a lot or asked more, 4-6 is fine.
- Only point out the snag this turn. Do not give advice, a method, or steps yet.

[SYSTEM METADATA INSTRUCTIONS]
- pointed_out_pattern: true only if you implicitly pointed out a stuck point or loop this turn; otherwise false
- gave_concrete_advice: false
"""

    llm, err = _create_cbt_llm()
    if err:
        return {
            **state,
            "error": err,
            **_assistant_reply_update(f"System configuration is incomplete: {err.split()[0]} is not set."),
            **_reset_stage_flags(use_tool=False),
        }

    messages = _build_cbt_messages(state, system_prompt)

    try:
        result: EducationResponse = _invoke_structured_output(
            llm=llm,
            messages=messages,
            schema=EducationResponse,
        )
        reply = _strip_meta_stage_directions((result.reply or "").strip()) or "Sorry, I did not phrase that well. Could you say that again?"
        new_pattern_pointed = pattern_pointed or result.pointed_out_pattern
        # 强制分步：如果本轮刚点出模式（从 False→True），不允许同轮标记 advice_given
        if not pattern_pointed and result.pointed_out_pattern:
            new_advice_given = False
        else:
            new_advice_given = advice_given or result.gave_concrete_advice
        return {
            **state,
            "current_cbt_stage": "education",
            **_assistant_reply_update(reply, result.affect),
            "education_pattern_pointed": new_pattern_pointed,
            "education_advice_given": new_advice_given,
            **_reset_stage_flags(use_tool=False),
        }
    except Exception as e:
        return {
            **state,
            "error": str(e),
            **_assistant_reply_update("Sorry, the system ran into an error. Please try again in a moment."),
            **_reset_stage_flags(use_tool=False),
        }


def education_transition_offer_node(state: AgentState) -> AgentState:
    """Explicit user-consent offer for education -> intervention."""
    system_prompt = """First use one sentence to pick up the user's latest reflection or response, then gently suggest trying that same situation for a moment to see how they might respond.
The invitation must come at the end, end as a question, and be easy to answer with yes/no.
Do not explain the exercise in detail.
"""
    result = _invoke_cbt_llm(state, system_prompt, "education")
    return {
        **result,
        **_reset_stage_flags(use_tool=False),
    }


def intervention_standard_node(state: AgentState) -> AgentState:
    """Intervention 单节点：两阶段 bool 分支（confirm → practice），对齐 education 模式。"""
    elicited = state.get("intervention_elicited", False)
    user_message = _get_last_user_message(state)

    if elicited:
        # 阶段2：practice - 场景模拟练习 + 反馈总结（合并 rehearse + consolidate）
        system_prompt = """Reply in English only. You are in the intervention stage (practice).
Task: the user has already agreed on what to practice. Now help them actually practice it in one concrete scenario and land one usable response.
Use the conversation context and the user's latest message to decide what to do:
- If the user has not started the simulation yet, choose one concrete triggering scenario, preferably one they have not practiced yet.
- If the user already gave a simulated response, treat that as a valid practice attempt. Give brief feedback on what worked, optionally make one small wording tweak, and then consolidate immediately.
- If the user has already shared their feelings, difficulty, or takeaway from the practice, follow that naturally without repeating the same question.
Use 2-4 sentences by default.
Keep it light enough to feel doable inside chat rather than like a formal exercise script.
Do not use jargon and do not lecture.
Rule: one usable practice response is enough for this stage.
After the user gives any workable response or plan, move immediately to consolidation.
Do not introduce a second scenario or another role-play question after a usable first response unless the user explicitly asks for another try.
If the user resists or feels awkward, soften it into something like "If this came up next time, what do you think you might do?"
Keep the exercise self-contained inside the chat. Do not ask the user to search the web, paste a link, upload material, find a real posting, or leave the conversation to gather inputs.
If a real-world example would help but the details are missing, create a simple hypothetical example based on what the user has already shared and continue the practice from there.
Set user_confirmed_target to true.
Set user_practiced_and_reflected to true if the user gave any usable simulated response this turn, even if it was short or simple. Reflection is optional and not required.
"""
    else:
        # 阶段1：confirm - 承接 education，确认要练习什么
        system_prompt = """Chat naturally.
Task: build on what came up in the education stage and confirm the concrete method or scene the user wants to practice.
Briefly recall the method in everyday language, then ask if they want to try it in one concrete scene.
Usually 2-4 sentences. No jargon and no lecturing.
Important: do not reopen the whole negative-thought exploration. Education already covered that. This stage moves forward.
If the user does not want to practice or wants to talk about something else, do not push.
Set user_confirmed_target to true only if the user confirmed a method to practice or agreed to try a concrete scenario; otherwise set it to false.
Set user_practiced_and_reflected to false for this turn.
"""

    llm, err = _create_cbt_llm()
    if err:
        return {
            **state,
            "error": err,
            **_assistant_reply_update(f"System configuration is incomplete: {err.split()[0]} is not set."),
            **_reset_stage_flags(use_tool=False),
        }

    messages = _build_cbt_messages(state, system_prompt)

    try:
        result: InterventionResponse = _invoke_structured_output(
            llm=llm,
            messages=messages,
            schema=InterventionResponse,
        )
        reply = _strip_meta_stage_directions((result.reply or "").strip()) or "Sorry, I did not phrase that well. Could you say that again?"

        # 状态更新逻辑（两阶段简化版）
        new_elicited = elicited or result.user_confirmed_target
        prev_practiced = bool(state.get("intervention_practiced"))
        heuristic_practiced = _looks_like_simulated_practice_response(user_message) if elicited else False
        new_practiced = (
            prev_practiced or result.user_practiced_and_reflected or heuristic_practiced
        ) if elicited else False

        return {
            **state,
            "current_cbt_stage": "intervention",
            **_assistant_reply_update(reply, result.affect),
            "intervention_elicited": new_elicited,
            "intervention_practiced": new_practiced,
            **_reset_stage_flags(use_tool=False),
            "intervention_mode": "standard",
        }
    except Exception as e:
        return {
            **state,
            "error": str(e),
            **_assistant_reply_update("Sorry, the system ran into an error. Please try again in a moment."),
            **_reset_stage_flags(use_tool=False),
        }


def intervention_transition_offer_node(state: AgentState) -> AgentState:
    """Explicit user-consent offer for intervention -> homework."""
    system_prompt = """1-2 sentences.
First use one sentence to pick up the user's recent progress, then clearly suggest turning today's conversation into one small piece of follow-up they can try afterward.
The invitation must come at the end and end as a question so the user can answer yes or no directly.
"""
    result = _invoke_cbt_llm(state, system_prompt, "intervention")
    return {
        **result,
        **_reset_stage_flags(use_tool=False),
    }


def homework_gate_node(state: AgentState) -> AgentState:
    """作业阶段 Gate：close / offer_choice / deep_explore / practice。"""
    user_message = ""
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            user_message = _safe_get_content(msg)
            break

    persona_state = state.get("persona_state") or {}
    current_turn = persona_state.get("current_turn")

    if _is_closing_intent(user_message):
        return {
            **state,
            "current_cbt_stage": "homework",
            "homework_route_choice": "close",
            "homework_gate_reason": "closing_intent",
            "homework_choice_offer_pending": False,
        }

    if state.get("homework_choice_offer_pending"):
        choice = _judge_homework_choice(state)
        if choice == "deep_explore":
            return {
                **state,
                "current_cbt_stage": "homework",
                "homework_route_choice": "deep_explore",
                "homework_gate_reason": "explicit_choice_deep_explore",
                "homework_choice_offer_pending": False,
            }
        if choice == "practice":
            return {
                **state,
                "current_cbt_stage": "homework",
                "homework_route_choice": "practice",
                "homework_gate_reason": "explicit_choice_practice",
                "homework_choice_offer_pending": False,
            }
        return {
            **state,
            "current_cbt_stage": "homework",
            "homework_route_choice": "offer_choice",
            "homework_gate_reason": "explicit_choice_unclear_reoffer",
            "homework_choice_offer_pending": True,
            "homework_choice_offer_last_turn": current_turn,
        }

    return {
        **state,
        "current_cbt_stage": "homework",
        "homework_route_choice": "offer_choice",
        "homework_gate_reason": "offer_choice_prompt",
        "homework_choice_offer_pending": True,
        "homework_choice_offer_last_turn": current_turn,
    }


def route_after_homework_gate(state: AgentState) -> str:
    """Homework Gate 路由。"""
    route = state.get("homework_route_choice")
    if route == "close":
        return "homework_close_node"
    if route == "offer_choice":
        return "homework_offer_choice_node"
    if route == "deep_explore":
        return "homework_deep_explore_node"
    return "homework_practice_node"


def homework_offer_choice_node(state: AgentState) -> AgentState:
    """Homework 分支：LLM 生成二选一征询。"""
    system_prompt = """Reply in English only, in 2-4 sentences.
Start with one natural sentence that connects to the conversation so far.
Then gently offer two paths forward in a conversational way:
- one path is to note down a simple takeaway from today
- the other is to go one step deeper and think about what might actually help change the situation
Do not use numbers or bullet points in the reply.
Ask it as one fluid question that makes either choice feel easy.
"""
    result = _invoke_cbt_llm(state, system_prompt, "homework")
    return {
        **result,
        "current_cbt_stage": "homework",
        **_reset_stage_flags(use_tool=False),
    }


def homework_close_node(state: AgentState) -> AgentState:
    """Homework 分支：收尾。"""
    system_prompt = """Reply in English only, in 1-2 sentences.
The user wants to end the conversation. Close naturally, briefly, and warmly, without extra encouragement, summary, or ceremonious language.
"""
    result = _invoke_cbt_llm(state, system_prompt, "homework")
    return {
        **result,
        "current_cbt_stage": "homework",
        **_reset_stage_flags(use_tool=False),
        "homework_choice_offer_pending": False,
    }


def homework_deep_explore_node(state: AgentState) -> AgentState:
    """Homework 分支：deep_explore。"""
    persona_tree = state.get("persona_tree")
    if not persona_tree or not getattr(persona_tree, "case_formulation", None):
        return {
            **state,
            "current_cbt_stage": "homework",
            **_reset_stage_flags(use_tool=True),
            "homework_mode": "practice",
            "homework_gate": "practice",
            "homework_gate_reason": "deep_explore_missing_persona_fallback_practice",
            "homework_choice_offer_pending": False,
        }

    narrative = getattr(persona_tree.case_formulation, "narrative_profile", "")
    if not narrative:
        return {
            **state,
            "current_cbt_stage": "homework",
            **_reset_stage_flags(use_tool=True),
            "homework_mode": "practice",
            "homework_gate": "practice",
            "homework_gate_reason": "deep_explore_missing_narrative_fallback_practice",
            "homework_choice_offer_pending": False,
        }

    system_prompt = """You are in the homework stage, doing deep action exploration. Reply in English only.
Task: help the user think more deeply about how this problem could actually change or be handled. Do not review origins; look forward instead. Explore whether they want to take some action, talk to someone, or adjust how they relate to the situation.
Use the concrete people and events already available in the conversation context, and include one specific, open-ended reflection question.
Do not mention terms such as profile, model, or automatic thought. Do not repeat methods that have already been practiced.
Use natural conversational English in 2-4 sentences.
Keep it grounded and practical rather than abstract."""
    result = _invoke_cbt_llm(state, system_prompt, "homework")
    return {
        **result,
        **_reset_stage_flags(use_tool=False),
        "homework_mode": "deep_explore",
        "homework_gate": "deep_explore",
        "homework_choice_offer_pending": False,
    }


def homework_practice_node(state: AgentState) -> AgentState:
    """Homework 分支：practice。"""
    system_prompt = """You are in the homework stage. Reply in English only.
Give 1-2 concrete, low-cost homework ideas, such as writing down thoughts, doing a brief emotion rating, or trying a small behavioral experiment, and ask whether the user would be willing to try them.
Use natural conversational English in 2-4 sentences.
Make the homework sound easy to start, not like a formal assignment."""
    result = _invoke_cbt_llm(state, system_prompt, "homework")
    return {
        **result,
        **_reset_stage_flags(use_tool=True),
        "homework_mode": "practice",
        "homework_gate": "practice",
        "homework_choice_offer_pending": False,
    }


def normalize_cbt_stage(stage: str | None) -> str:
    """Normalize PersonaGraph stage into 4-node CBT routing."""
    # 仅保留 4 个 CBT 节点；followup 统一归入 homework
    if stage in {"assessment", "education", "intervention", "homework"}:
        return stage
    if stage == "followup":
        return "homework"
    return "assessment"


def _is_closing_intent(user_text: str) -> bool:
    """Heuristic detector for session-closing user intent."""
    if not user_text:
        return False
    text = user_text.strip().lower()
    strong_closing = [
        "bye",
        "goodbye",
        "see you",
        "talk to you later",
        "have a good day",
        "have a nice day",
        "再见",
        "先这样",
        "先到这里",
        "下次聊",
        "晚安",
    ]
    if any(k in text for k in strong_closing):
        return True

    gratitude = ["thanks", "thank you", "谢谢", "感谢"]
    has_gratitude = any(k in text for k in gratitude)
    has_question = ("?" in text) or ("？" in text)
    return has_gratitude and (not has_question) and len(text) <= 120


def _looks_like_simulated_practice_response(user_text: str) -> bool:
    """Heuristic fallback for short intervention practice replies."""
    text = (user_text or "").strip().lower()
    if not text:
        return False

    normalized = re.sub(r"\s+", " ", text)
    if len(normalized) > 200:
        return False

    starters = [
        "ok", "okay", "sure", "i will", "i'll", "i would", "i'd",
        "i can", "i could", "let me",
    ]
    markers = [
        "i will", "i'll", "i would", "i'd", "i can", "i could",
        "let me think", "let me think about it", "okay dad", "ok dad",
        "sure dad", "i hear you", "i'll think about it", "i will think about it",
        "i'll do it", "i will do it",
    ]

    if any(normalized.startswith(s) for s in starters):
        return True
    if any(m in normalized for m in markers):
        return True
    return False


# ============================================================================
# Tool Execution Node (kept for homework stage)
# ============================================================================

def tool_execution_node(state: AgentState) -> AgentState:
    """
    🧩 Tool Execution Node - Thought Record Table (MD)
    """
    print("\n🧩 [Tool Execution Node - Thought Record Table]")

    # 仅在 homework 阶段触发，生成 Markdown 思维记录表
    user_msg = ""
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            user_msg = _safe_get_content(msg)
            break

    md = build_thought_record_md(state.get("persona_tree"), user_msg)
    results = {"thought_record_md": {"markdown": md}}

    return {
        **state,
        "tool_results": results,
        "tools_used": ["thought_record_md"],
        **_assistant_reply_update(md)
    }


# ============================================================================
# Crisis Node (unchanged)
# ============================================================================

def crisis_node(state: AgentState) -> AgentState:
    """
    🚨 危机干预节点（Crisis Intervention Node）
    """
    print("\n🚨 [Crisis Node - Emergency Response]")

    assessment = state.get("safety_assessment", {})
    reason = assessment.get("reason", "未知原因")

    print(f"   ⚠️  CRISIS DETECTED - 风险理由: {reason}")
    print("   ⚠️  User message logged for professional review")

    crisis_message = """我注意到您可能正在经历困难时期。您的感受很重要，我很关心您的安全。
您不是一个人在战斗。专业的帮助是可以获得的，而且寻求帮助是勇气的表现。
您的生命很珍贵，情况是可以改善的。"""

    return {
        **state,
        "crisis_detected": True,
        **_assistant_reply_update(crisis_message, "sad_empathy")
    }


# ============================================================================
# Edge Routing
# ============================================================================

def route_after_gendarme(state: AgentState) -> str:
    """宪兵路由（Gendarme Router）- 安全分流"""
    assessment = state.get("safety_assessment")

    # 没有评估结果默认 SAFE，避免阻断主流程
    if not assessment:
        print("   ⚠️  No assessment found, defaulting to SAFE")
        return "baseline_onboarding_subgraph"

    risk_level = assessment.get("risk_level")

    if risk_level == "RISK":
        print(f"   🚨 RISK detected → Routing to crisis_node")
        return "crisis_node"
    print(f"   ✅ SAFE → Routing to baseline_onboarding_subgraph")
    return "baseline_onboarding_subgraph"


def route_after_baseline_onboarding(state: AgentState) -> str:
    """一次性 baseline 后路由：首问当轮结束，其余进入主流程。"""
    if state.get("baseline_hold_for_reply"):
        return END
    return "cognitive_layer"


def route_by_cbt_stage(state: AgentState) -> str:
    """按已决策的宏观阶段进行纯映射，不做二次改道。"""
    stage = normalize_cbt_stage(state.get("current_cbt_stage"))
    if stage == "homework":
        return "homework_flow"
    if stage == "intervention":
        return "intervention_flow"
    if stage == "education":
        return "education_flow"
    return "assessment_flow"


def route_assessment_entry(state: AgentState) -> str:
    """Assessment 子图入口：命中征询轮次则优先走显式 offer 节点。"""
    if _should_emit_transition_offer(
        state,
        current_stage="assessment",
        target_stage="education",
    ):
        return "assessment_transition_offer_node"
    return "assessment_standard_node"


def route_education_entry(state: AgentState) -> str:
    """Education 子图入口：命中征询轮次则优先走显式 offer 节点。"""
    if _should_emit_transition_offer(
        state,
        current_stage="education",
        target_stage="intervention",
    ):
        return "education_transition_offer_node"
    return "cbt_education_reply_node"


def route_intervention_entry(state: AgentState) -> str:
    """Intervention 子图入口：命中征询轮次则优先走显式 offer 节点。"""
    if _should_emit_transition_offer(
        state,
        current_stage="intervention",
        target_stage="homework",
    ):
        return "intervention_transition_offer_node"
    return "intervention_standard_node"


def create_baseline_onboarding_subgraph() -> StateGraph:
    """一次性 baseline 子图：仅负责首问与结果落地。"""
    subgraph = StateGraph(AgentState)
    subgraph.add_node("baseline_onboarding_node", baseline_onboarding_node)
    subgraph.add_edge(START, "baseline_onboarding_node")
    subgraph.add_edge("baseline_onboarding_node", END)
    return subgraph.compile()


def create_assessment_subgraph() -> StateGraph:
    """Assessment 子图：单节点标准评估。"""
    subgraph = StateGraph(AgentState)
    subgraph.add_node("assessment_transition_offer_node", assessment_transition_offer_node)
    subgraph.add_node("assessment_standard_node", assessment_standard_node)
    subgraph.add_conditional_edges(
        START,
        route_assessment_entry,
        {
            "assessment_transition_offer_node": "assessment_transition_offer_node",
            "assessment_standard_node": "assessment_standard_node",
        },
    )
    subgraph.add_edge("assessment_transition_offer_node", END)
    subgraph.add_edge("assessment_standard_node", END)
    return subgraph.compile()


def create_education_subgraph() -> StateGraph:
    """Education 子图：单节点教育回复。"""
    subgraph = StateGraph(AgentState)
    subgraph.add_node("education_transition_offer_node", education_transition_offer_node)
    subgraph.add_node("cbt_education_reply_node", cbt_education_reply_node)
    subgraph.add_conditional_edges(
        START,
        route_education_entry,
        {
            "education_transition_offer_node": "education_transition_offer_node",
            "cbt_education_reply_node": "cbt_education_reply_node",
        },
    )
    subgraph.add_edge("education_transition_offer_node", END)
    subgraph.add_edge("cbt_education_reply_node", END)
    return subgraph.compile()


def create_intervention_subgraph() -> StateGraph:
    """Intervention 子图：单节点标准干预。"""
    subgraph = StateGraph(AgentState)
    subgraph.add_node("intervention_transition_offer_node", intervention_transition_offer_node)
    subgraph.add_node("intervention_standard_node", intervention_standard_node)
    subgraph.add_conditional_edges(
        START,
        route_intervention_entry,
        {
            "intervention_transition_offer_node": "intervention_transition_offer_node",
            "intervention_standard_node": "intervention_standard_node",
        },
    )
    subgraph.add_edge("intervention_transition_offer_node", END)
    subgraph.add_edge("intervention_standard_node", END)
    return subgraph.compile()


def create_homework_subgraph() -> StateGraph:
    """Homework 子图：Closing/Offer/Deep/Practice Gate。"""
    subgraph = StateGraph(AgentState)
    subgraph.add_node("homework_gate_node", homework_gate_node)
    subgraph.add_node("homework_close_node", homework_close_node)
    subgraph.add_node("homework_offer_choice_node", homework_offer_choice_node)
    subgraph.add_node("homework_deep_explore_node", homework_deep_explore_node)
    subgraph.add_node("homework_practice_node", homework_practice_node)

    subgraph.add_edge(START, "homework_gate_node")
    subgraph.add_conditional_edges(
        "homework_gate_node",
        route_after_homework_gate,
        {
            "homework_close_node": "homework_close_node",
            "homework_offer_choice_node": "homework_offer_choice_node",
            "homework_deep_explore_node": "homework_deep_explore_node",
            "homework_practice_node": "homework_practice_node",
        }
    )

    subgraph.add_edge("homework_close_node", END)
    subgraph.add_edge("homework_offer_choice_node", END)
    subgraph.add_edge("homework_deep_explore_node", END)
    subgraph.add_edge("homework_practice_node", END)
    return subgraph.compile()


def create_cbt_subgraph() -> StateGraph:
    """创建 CBT 4 阶段子图（每阶段为嵌套子图）。"""
    subgraph = StateGraph(AgentState)
    subgraph.add_node("assessment_flow", create_assessment_subgraph())
    subgraph.add_node("education_flow", create_education_subgraph())
    subgraph.add_node("intervention_flow", create_intervention_subgraph())
    subgraph.add_node("homework_flow", create_homework_subgraph())

    subgraph.add_conditional_edges(
        START,
        route_by_cbt_stage,
        {
            "assessment_flow": "assessment_flow",
            "education_flow": "education_flow",
            "intervention_flow": "intervention_flow",
            "homework_flow": "homework_flow",
        }
    )

    subgraph.add_edge("assessment_flow", END)
    subgraph.add_edge("education_flow", END)
    subgraph.add_edge("intervention_flow", END)
    subgraph.add_edge("homework_flow", END)

    return subgraph.compile()


# ============================================================================
# Graph Construction
# ============================================================================

def create_lekia_graph(*, include_baseline: bool = True) -> StateGraph:
    """
    主图：
    START → baseline_onboarding_subgraph → persona_graph_node → CBT_subgraph → (homework? tools) → END
    """
    graph = StateGraph(AgentState)

    # 主图节点：baseline(可选) → 画像更新 → CBT 子图 → 作业工具
    if include_baseline:
        graph.add_node("baseline_onboarding_subgraph", create_baseline_onboarding_subgraph())
    graph.add_node("cognitive_layer", persona_graph_node)

    cbt_subgraph = create_cbt_subgraph()
    graph.add_node("executive_layer", cbt_subgraph)

    graph.add_node("tool_execution_node", tool_execution_node)

    if include_baseline:
        graph.add_edge(START, "baseline_onboarding_subgraph")

        graph.add_conditional_edges(
            "baseline_onboarding_subgraph",
            route_after_baseline_onboarding,
            {
                "cognitive_layer": "cognitive_layer",
                END: END,
            }
        )
    else:
        graph.add_edge(START, "cognitive_layer")

    graph.add_edge("cognitive_layer", "executive_layer")

    def route_after_cbt(state: AgentState) -> str:
        # 只有 homework 且 use_tool=True 才进入工具节点
        stage = state.get("current_cbt_stage", "assessment")
        use_tool = state.get("use_tool", False)
        return "tool_execution_node" if stage == "homework" and use_tool else END

    graph.add_conditional_edges(
        "executive_layer",
        route_after_cbt,
        {
            "tool_execution_node": "tool_execution_node",
            END: END
        }
    )

    graph.add_edge("tool_execution_node", END)

    return graph.compile()


# ============================================================================
# Main
# ============================================================================

def main():
    """Simple conversation loop."""
    print("""
╔═══════════════════════════════════════════════════════════════╗
║  🧠 LangGraph CBT Agent                                       ║
║  Baseline Onboarding + PersonaGraph + CBT + Tools             ║
╚═══════════════════════════════════════════════════════════════╝

Graph Flow:
════════════════════════════════════════════════════════════════
baseline_onboarding → persona_graph → CBT_subgraph → (homework? tools) → END
    """)

    if not _get_llm_api_key():
        print("❌ Please set DEEPSEEK_API_KEY environment variable")
        return

    # 运行主图（含 PersonaGraph 与 CBT 子图）
    graph = create_lekia_graph()

    print("\n🚀 Agent ready! Type your message (or 'quit' to exit)\n")

    state: AgentState = {"messages": []}

    while True:
        user_input = input("👤 You: ").strip()

        if user_input.lower() in ['quit', 'exit', 'q']:
            print("👋 Goodbye!")
            break

        if not user_input:
            continue

        # 追加新用户消息到持久状态
        state["messages"].append(HumanMessage(content=user_input))
        state.pop("error", None)

        print("\n" + "="*60)
        result = graph.invoke(state)
        print("="*60)

        if result.get("error"):
            print(f"\n❌ Error: {result['error']}")
        else:
            stage = result.get("current_cbt_stage", "unknown")
            print(f"\n🧭 CBT Stage: {stage}")

            tools_used = result.get("tools_used") or []
            if tools_used:
                print(f"   🧩 Tools Used: {', '.join(tools_used)}")

        if result.get("messages"):
            last_msg = result["messages"][-1]
            if hasattr(last_msg, 'content'):
                print(f"\n🤖 Assistant: {_safe_get_content(last_msg)}")

        print()

        # 保持状态用于下一轮对话
        state = result


if __name__ == "__main__":
    main()


# ============================================================================
# LangGraph Studio Export
# ============================================================================

compiled_graph = create_lekia_graph()
studio_compiled_graph = create_lekia_graph(include_baseline=False)
graph = compiled_graph
studio_graph = studio_compiled_graph

__all__ = ["compiled_graph", "studio_compiled_graph", "graph", "studio_graph"]
