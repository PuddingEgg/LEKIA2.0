"""
PersonaGraph macro routing decisions.

This module owns stage-level routing rules for the CBT flow.
CBT nodes should only perform in-stage micro decisions.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .state import PersonaTree

CBTMacroStage = Literal["assessment", "education", "intervention", "homework"]


class StageDecision(BaseModel):
    """Macro stage decision with minimal audit metadata."""

    stage: CBTMacroStage = Field(default="assessment")
    reason: str = Field(default="default_assessment")
    blockers: list[str] = Field(default_factory=list)


def decide_stage(
    persona_tree: PersonaTree | None,
    *,
    current_stage: CBTMacroStage | None = None,
    intervention_done: bool = False,
    education_pattern_pointed: bool = False,
    education_advice_given: bool = False,
    education_soft_ready: bool = False,
) -> StageDecision:
    """
    Decide the next CBT macro stage from process signals.

    Priority:
    1) If still in assessment, gate assessment -> education by soft gate signal
    2) Education completion (pattern_pointed AND advice_given)
    3) Intervention passage
    4) Homework readiness
    """
    if not persona_tree:
        return StageDecision(stage="assessment", reason="missing_persona_tree")

    if current_stage not in {"assessment", "education", "intervention", "homework"}:
        current_stage = "assessment"

    # Only check the soft gate while still in assessment.
    if current_stage == "assessment":
        if education_soft_ready:
            return StageDecision(
                stage="education",
                reason="assessment_soft_ready",
                blockers=[],
            )
        return StageDecision(
            stage="assessment",
            reason="assessment_waiting_soft_gate",
            blockers=["education_soft_ready=false"],
        )

    # Education is complete only when both pattern_pointed and advice_given are true.
    education_complete = education_pattern_pointed and education_advice_given

    if current_stage == "education":
        if not education_complete:
            blockers = []
            if not education_pattern_pointed:
                blockers.append("education_pattern_pointed=false")
            if not education_advice_given:
                blockers.append("education_advice_given=false")
            return StageDecision(
                stage="education",
                reason="education_3stage_incomplete",
                blockers=blockers,
            )
        return StageDecision(
            stage="intervention",
            reason="education_3stage_complete",
            blockers=[],
        )

    if current_stage == "intervention":
        if not intervention_done:
            return StageDecision(
                stage="intervention",
                reason="intervention_not_done",
                blockers=["intervention_done=false"],
            )
        # ready_for_homework is retained as a diagnostic marker (visible in Studio)
        # but no longer blocks the transition — intervention_done is sufficient.
        reason = "homework_ready"
        if not persona_tree.ready_for_homework:
            reason = "homework_ready|persona_graph_restructure_pending"
        return StageDecision(stage="homework", reason=reason)

    if current_stage == "homework":
        return StageDecision(stage="homework", reason="already_in_homework")

    # Fallback for unexpected states
    return StageDecision(stage="assessment", reason="fallback_assessment")
