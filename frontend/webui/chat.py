from __future__ import annotations

import difflib
import io
import os
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import re
from threading import Lock
from typing import Any
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage

from agent import graph as lekia_graph


APP_DIR = Path(__file__).resolve().parent
REPO_DIR = APP_DIR.parent.parent
MEMORY_DIR = REPO_DIR / "memory"
MEMORY_ENABLED = os.getenv("LEKIA_LONG_MEMORY", "false").lower() == "true"
_SECTION_HEADER = re.compile(r"^##\s+(.+?)\s*$")
_SAFE_ID = re.compile(r"[^a-zA-Z0-9._-]+")


def _coerce_message_text(message: Any) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, tuple | list):
        return " ".join(str(part) for part in content if part)
    return str(content) if content else ""


def _extract_latest_ai_text(state: dict[str, Any]) -> str:
    for message in reversed(state.get("messages", [])):
        if isinstance(message, AIMessage):
            return _coerce_message_text(message)
    return ""


def _normalize_user_id(user_id: str | None) -> str:
    normalized = (user_id or "").strip() or "anonymous"
    normalized = _SAFE_ID.sub("_", normalized)
    return normalized[:80].strip(".") or "anonymous"


def _user_memory_dir(user_id: str) -> Path:
    return MEMORY_DIR / _normalize_user_id(user_id)


def _long_profile_path(user_id: str) -> Path:
    return _user_memory_dir(user_id) / "long_profile.md"


def _snapshot_dir(user_id: str) -> Path:
    return _user_memory_dir(user_id) / "snapshots"


def _extract_markdown_section(
    markdown: str,
    heading: str,
    *,
    stop_headings: set[str] | None = None,
) -> str:
    lines = markdown.splitlines()
    collecting = False
    captured: list[str] = []
    for line in lines:
        match = _SECTION_HEADER.match(line.strip())
        if match:
            title = match.group(1).strip()
            if collecting:
                if stop_headings is not None and title in stop_headings:
                    break
                captured.append(line)
                continue
            collecting = title == heading
            continue
        if collecting:
            captured.append(line)
    return "\n".join(captured).strip()


def _load_long_profile_summary(user_id: str) -> str:
    if not MEMORY_ENABLED or user_id == "anonymous":
        return ""
    path = _long_profile_path(user_id)
    if not path.is_file():
        return ""
    try:
        markdown = path.read_text(encoding="utf-8")
    except OSError:
        return ""
    return _extract_markdown_section(
        markdown,
        "长期人物画像",
        stop_headings={"Stable Claims", "Denied Claims", "Conflict Claims"},
    )


def _claim_to_line(claim: Any) -> str:
    source = getattr(claim, "source", "inferred")
    content = str(getattr(claim, "content", "")).strip()
    if not content:
        return ""
    return f"- [{source}] {content}"


def _claim_signature(claims: list[Any]) -> set[tuple[str, str, str]]:
    signature: set[tuple[str, str, str]] = set()
    for claim in claims:
        content = str(getattr(claim, "content", "")).strip()
        status = str(getattr(claim, "status", "active")).strip()
        source = str(getattr(claim, "source", "inferred")).strip()
        if content:
            signature.add((status, source, content))
    return signature


def _extract_claim_signature_from_markdown(markdown: str, heading: str) -> set[tuple[str, str, str]]:
    section = _extract_markdown_section(
        markdown,
        heading,
        stop_headings={"Stable Claims", "Denied Claims", "Conflict Claims"},
    )
    signature: set[tuple[str, str, str]] = set()
    for raw_line in section.splitlines():
        line = raw_line.strip()
        if not line.startswith("- "):
            continue
        payload = line[2:]
        source = "inferred"
        if payload.startswith("["):
            close = payload.find("]")
            if close > 1:
                source = payload[1:close].strip() or "inferred"
                payload = payload[close + 1 :].strip()
        if payload:
            status = {
                "Stable Claims": "active",
                "Denied Claims": "denied",
                "Conflict Claims": "conflict",
            }[heading]
            signature.add((status, source, payload))
    return signature


def _build_long_profile_markdown(
    *,
    user_id: str,
    session_id: str,
    current_turn: int,
    narrative_profile: str,
    active_claims: list[Any],
    denied_claims: list[Any],
    conflict_claims: list[Any],
) -> str:
    stable_lines = [_claim_to_line(claim) for claim in active_claims]
    denied_lines = [_claim_to_line(claim) for claim in denied_claims]
    conflict_lines = [_claim_to_line(claim) for claim in conflict_claims]
    stable_lines = [line for line in stable_lines if line]
    denied_lines = [line for line in denied_lines if line]
    conflict_lines = [line for line in conflict_lines if line]

    parts = [
        "# LEKIA Long Memory",
        f"- user_id: {user_id}",
        f"- last_session_id: {session_id}",
        f"- last_turn: {current_turn}",
        f"- updated_at: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## 长期人物画像",
        narrative_profile.strip() or "(暂无)",
        "",
        "## Stable Claims",
        "\n".join(stable_lines) if stable_lines else "(暂无)",
        "",
        "## Denied Claims",
        "\n".join(denied_lines) if denied_lines else "(暂无)",
        "",
        "## Conflict Claims",
        "\n".join(conflict_lines) if conflict_lines else "(暂无)",
        "",
    ]
    return "\n".join(parts)


def _should_persist_long_memory(
    *,
    existing_markdown: str,
    new_narrative: str,
    new_claim_signature: set[tuple[str, str, str]],
) -> bool:
    if not existing_markdown.strip():
        return True

    existing_narrative = _extract_markdown_section(
        existing_markdown,
        "长期人物画像",
        stop_headings={"Stable Claims", "Denied Claims", "Conflict Claims"},
    )
    existing_claim_signature = set()
    for heading in ("Stable Claims", "Denied Claims", "Conflict Claims"):
        existing_claim_signature |= _extract_claim_signature_from_markdown(existing_markdown, heading)

    if existing_claim_signature != new_claim_signature:
        return True

    similarity = difflib.SequenceMatcher(
        None,
        existing_narrative.strip(),
        new_narrative.strip(),
    ).ratio()
    return similarity < 0.70


def _persist_long_memory(state: dict[str, Any]) -> None:
    user_id = _normalize_user_id(state.get("user_id"))
    if not MEMORY_ENABLED or user_id == "anonymous":
        return

    persona_tree = state.get("persona_tree")
    if not persona_tree or not getattr(persona_tree, "case_formulation", None):
        return

    case_formulation = persona_tree.case_formulation
    narrative_profile = str(getattr(case_formulation, "narrative_profile", "")).strip()
    claims = list(getattr(case_formulation, "claims", []) or [])
    if not narrative_profile and not claims:
        return

    active_claims = [claim for claim in claims if getattr(claim, "status", "") == "active"]
    denied_claims = [claim for claim in claims if getattr(claim, "status", "") == "denied"]
    conflict_claims = [claim for claim in claims if getattr(claim, "status", "") == "conflict"]
    claim_signature = _claim_signature(claims)

    path = _long_profile_path(user_id)
    existing_markdown = ""
    if path.is_file():
        try:
            existing_markdown = path.read_text(encoding="utf-8")
        except OSError:
            existing_markdown = ""

    if not _should_persist_long_memory(
        existing_markdown=existing_markdown,
        new_narrative=narrative_profile,
        new_claim_signature=claim_signature,
    ):
        return

    session_id = _SAFE_ID.sub("_", str(state.get("session_id", "")))[:80] or "unknown_session"
    persona_state = state.get("persona_state") or {}
    current_turn = int(persona_state.get("current_turn", -1))
    markdown = _build_long_profile_markdown(
        user_id=user_id,
        session_id=session_id,
        current_turn=current_turn,
        narrative_profile=narrative_profile,
        active_claims=active_claims,
        denied_claims=denied_claims,
        conflict_claims=conflict_claims,
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown, encoding="utf-8")

    snapshot_root = _snapshot_dir(user_id)
    snapshot_root.mkdir(parents=True, exist_ok=True)
    snapshot_name = f"{session_id}_turn_{max(current_turn, 0):03d}.md"
    (snapshot_root / snapshot_name).write_text(markdown, encoding="utf-8")


@dataclass(slots=True)
class ChatTurn:
    session_id: str
    reply: str
    stage: str | None
    tools_used: list[str]
    affect: str | None = None
    rule_stage_hint: str | None = None
    stage_decision_reason: str | None = None
    stage_decision_blockers: list[str] = field(default_factory=list)
    transition_offer_target: str | None = None
    homework_route_choice: str | None = None
    homework_gate_reason: str | None = None
    use_tool: bool | None = None


@dataclass(slots=True)
class ConversationSession:
    state: dict[str, Any] = field(default_factory=lambda: {"messages": []})
    lock: Lock = field(default_factory=Lock)


class ConversationManager:
    def __init__(self) -> None:
        self._graph = lekia_graph
        self._sessions: dict[str, ConversationSession] = {}
        self._lock = Lock()

    def _get_or_create_session(
        self,
        session_id: str | None,
        user_id: str | None,
    ) -> tuple[str, str, ConversationSession]:
        with self._lock:
            resolved_session_id = session_id or uuid4().hex
            resolved_user_id = _normalize_user_id(user_id)
            session = self._sessions.get(resolved_session_id)
            if session is None:
                session = ConversationSession(
                    state={
                        "messages": [],
                        "session_id": resolved_session_id,
                        "user_id": resolved_user_id,
                        "long_profile_md": _load_long_profile_summary(resolved_user_id),
                    }
                )
                self._sessions[resolved_session_id] = session
            else:
                session.state.setdefault("session_id", resolved_session_id)
                existing_user_id = _normalize_user_id(session.state.get("user_id"))
                if existing_user_id == "anonymous" and resolved_user_id != "anonymous":
                    session.state["user_id"] = resolved_user_id
                else:
                    session.state.setdefault("user_id", resolved_user_id)
                session.state.setdefault(
                    "long_profile_md",
                    _load_long_profile_summary(_normalize_user_id(session.state.get("user_id"))),
                )
            return resolved_session_id, resolved_user_id, session

    def ask(
        self,
        message: str,
        session_id: str | None = None,
        user_id: str | None = None,
    ) -> ChatTurn:
        resolved_session_id, resolved_user_id, session = self._get_or_create_session(session_id, user_id)

        with session.lock:
            state = session.state
            state.setdefault("messages", [])
            state["session_id"] = resolved_session_id
            state["user_id"] = _normalize_user_id(state.get("user_id") or resolved_user_id)
            state.setdefault(
                "long_profile_md",
                _load_long_profile_summary(_normalize_user_id(state.get("user_id"))),
            )
            state["messages"].append(HumanMessage(content=message))
            state.pop("error", None)

            try:
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    result = self._graph.invoke(state)
            except Exception:
                state["messages"].pop()
                raise

            result["session_id"] = resolved_session_id
            result["user_id"] = _normalize_user_id(state.get("user_id"))
            result.setdefault("long_profile_md", state.get("long_profile_md", ""))
            session.state = result
            return ChatTurn(
                session_id=resolved_session_id,
                reply=_extract_latest_ai_text(result),
                stage=result.get("current_cbt_stage"),
                tools_used=list(result.get("tools_used") or []),
                affect=result.get("response_affect"),
                rule_stage_hint=result.get("rule_stage_hint"),
                stage_decision_reason=result.get("stage_decision_reason"),
                stage_decision_blockers=list(result.get("stage_decision_blockers") or []),
                transition_offer_target=result.get("transition_offer_target"),
                homework_route_choice=result.get("homework_route_choice"),
                homework_gate_reason=result.get("homework_gate_reason"),
                use_tool=result.get("use_tool"),
            )

    def reset(self, session_id: str | None = None, user_id: str | None = None) -> str:
        with self._lock:
            resolved_user_id = _normalize_user_id(user_id)
            if session_id:
                previous_session = self._sessions.pop(session_id, None)
                if previous_session is not None:
                    _persist_long_memory(previous_session.state)

            new_session_id = uuid4().hex
            self._sessions[new_session_id] = ConversationSession(
                state={
                    "messages": [],
                    "session_id": new_session_id,
                    "user_id": resolved_user_id,
                    "long_profile_md": _load_long_profile_summary(resolved_user_id),
                }
            )
            return new_session_id
