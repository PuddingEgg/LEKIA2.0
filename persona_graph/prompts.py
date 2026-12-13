"""
PersonaGraph prompts.

LLM prompt templates for clinical marker extraction and narrative synthesis.

Design principles:
1. The schema is defined by Pydantic models; prompts only describe how to identify signals.
2. Prompts use Markdown because it is lighter than JSON.
3. Output shape is enforced by with_structured_output and does not need to be repeated.
"""

from typing import List, Optional, Literal
from pydantic import BaseModel, Field, model_validator

from .state import (
    Message,
    PersonaTree,
    CaseFormulation,
    ClinicalSnapshot,
    AutoThought,
    CognitiveTrap,
    AwarenessLevel,
    CognitiveRestructure,
)

# ============================================================================
# LLM output schemas (used by with_structured_output)
# These define the structured output shape, not the prompt text itself.
# ============================================================================

class ExtractedMarkers(BaseModel):
    """Clinical markers extracted by the LLM."""
    # Snapshot (distress / resistance)
    snapshot: ClinicalSnapshot
    # Automatic thoughts (user wording)
    auto_thoughts: List[AutoThought] = Field(default_factory=list)
    # Cognitive traps (type + evidence)
    cognitive_traps: List[CognitiveTrap] = Field(default_factory=list)
    # Awareness depth (understanding / self-recognition / insight)
    awareness: AwarenessLevel = Field(default_factory=AwarenessLevel)
    # Cognitive restructuring records (if any)
    restructures: List[CognitiveRestructure] = Field(default_factory=list)


# ============================================================================
# Extraction prompt
# Used by the clinical_analyzer node together with ExtractedMarkers.
# ============================================================================

def build_extraction_prompt(
    buffer: List[Message],
    persona_tree: PersonaTree,
    current_stage: str = "assessment"
) -> str:
    """
    Build the clinical marker extraction prompt.

    The prompt keeps:
    - role definition
    - recognition guidance
    - key cautions

    It omits:
    - field type details (handled by schema)
    - JSON examples (handled by with_structured_output)
    - redundant formatting notes
    """
    # Format dialogue using only turn_id / speaker / content.
    conversation = "\n".join([
        f"[{m.turn_id}] {m.speaker}: {m.content}"
        for m in buffer
    ])

    # Existing automatic thoughts to reduce duplicates.
    existing_thoughts = ", ".join([f'"{t.content[:20]}..."' for t in persona_tree.auto_thoughts[-3:]])

    return f"""# Role
You are a clinical CBT analyst.
Your task is to extract CBT-relevant clinical markers from the user's dialogue with precision.
Identify only genuine beliefs, assumptions, predictions, or self-judgments.
Do not treat pure emotions or factual statements as automatic thoughts.

# Dialogue To Analyze
{conversation}

# Context
- Problem type: {persona_tree.problem_type or 'unknown'}
- Current stage: {current_stage}
- Existing automatic thoughts: {len(persona_tree.auto_thoughts)} ({existing_thoughts or 'none'})

# Extraction Tasks

## 1. Clinical Snapshot
Assess distress_level (1-5):
- 1 = calm
- 2 = mild discomfort
- 3 = moderate distress
- 4 = severe distress
- 5 = extreme distress

Check resistance:
- repeated avoidance
- perfunctory replies
- "I don't know" repeated 3 or more times in a row

## 2. Automatic Thoughts
Automatic thoughts are **beliefs, assumptions, predictions, or self-judgments** the user treats as true without verification.

These count as automatic thoughts:
- predictions about the future: "If she finds out, it's over." / "This will not end well."
- assumptions about other people: "She will definitely be disappointed." / "No one can understand."
- self-judgments: "I'm not good enough." / "I don't deserve it."
- implicit rules / shoulds: "I shouldn't think this way." / "I have to do this."
- catastrophic reasoning: pushing outcomes toward the worst-case conclusion

These do NOT count as automatic thoughts:
- pure emotion statements: "I'm sad." / "I feel anxious."
- factual statements: "We argued." / "She didn't reply yesterday."
- questions or help-seeking: "What should I do?" unless there is a clear implied assumption behind it
- content already extracted before

Extraction rules:
- use the user's original wording or something very close to it
- extract at most 2-3 automatic thoughts per analysis window
- prioritize the thoughts that best explain the presenting problem or recurring pain point
- behavior loops by themselves are not automatic thoughts; only extract the deeper belief they point to
- do not mistake process descriptions or emotion chains for the most psychologically central thought
- if there is no new belief or assumption in this window, return an empty list

## 3. Cognitive Traps
Extract at most 1-2 cognitive traps per window, and only when there is a clear user quote as evidence.

- catastrophizing: assuming the worst outcome
- mind_reading: assuming what others think without evidence
- black_white: all-or-nothing thinking
- fortune_telling: treating a bad future outcome as certain
- emotional_reasoning: treating a feeling as proof
- should_statements: rigid demands toward self or others
- labeling: assigning a fixed negative label
- personalization: blaming self for unrelated events
- overgeneralization: extending one event to everything
- magnification: exaggerating negatives or minimizing positives

## 4. Awareness Level
Look for:
- understanding_proof: the user can explain the relationship between thoughts and emotions in their own words
- self_identification: the user can notice their own negative thought patterns, e.g. "I'm doing it again" / "I noticed..."
- insight_signals: moments like "I realized..." / "I found that..." / "So that's why..."

## 5. Cognitive Restructuring
If present, record the full restructuring sequence:
old thought -> counter-evidence -> new thought

# Important
1. evidence_quote must come from the user's actual words
2. precision matters more than quantity; under-extract rather than mislabel facts or emotions as automatic thoughts
3. do not repeat automatic thoughts that already exist"""


# ============================================================================
# Synthesis prompt — narrative profile
# Used by case_formulation_synthesizer together with SynthesisResult.
# ============================================================================

class SynthesizedThoughtCluster(BaseModel):
    """Thought cluster."""
    clinical_label: str = Field(description="Clinical label (<= 20 chars)", max_length=20)
    dimension: Literal["self", "others_world", "future"]
    evidence_quotes: List[str]
    cognitive_trap_type: Optional[str] = None
    turn_ids: List[int]


class SynthesizedClaim(BaseModel):
    """Factual claim inside the narrative record."""
    content: str = Field(description="Short factual claim")
    status: Literal["active", "denied", "conflict"] = Field(default="active")
    source: Literal["user_stated", "inferred"] = Field(default="inferred")
    turn_id: int = Field(default=-1)

    @model_validator(mode="before")
    @classmethod
    def normalize_status_source(cls, data):
        """Tolerate LLM field swaps between claim status and source."""
        if not isinstance(data, dict):
            return data

        normalized = dict(data)
        status = normalized.get("status")
        source = normalized.get("source")
        valid_statuses = {"active", "denied", "conflict"}
        valid_sources = {"user_stated", "inferred"}

        # Common failure mode: the model writes "inferred"/"user_stated" into status.
        if status in valid_sources and source in valid_statuses:
            normalized["status"], normalized["source"] = source, status
        elif source in valid_statuses and status not in valid_statuses:
            normalized["status"] = source
            normalized["source"] = status if status in valid_sources else "inferred"
        elif status in valid_sources and source not in valid_sources:
            normalized["source"] = status
            normalized["status"] = "active"
        elif status not in valid_statuses:
            normalized["status"] = "active"

        if normalized.get("source") not in valid_sources:
            normalized["source"] = "inferred"

        return normalized


class SynthesisResult(BaseModel):
    """Case formulation synthesis result."""
    # Thought clusters (kept for internal reference)
    thought_clusters: List[SynthesizedThoughtCluster]
    # Narrative profile (primary output)
    narrative_profile: str = Field(
        description="Narrative case record (<= 800 chars): people and relationships, event chain, current conflict mechanism, user stance and values"
    )
    # Structured claims
    claims: List[SynthesizedClaim] = Field(default_factory=list)
    # Additional notes
    synthesis_notes: str = ""


# Backward-compatibility names from the older schema.
SynthesizedLogicChainNode = None
SynthesizedLogicChain = None


def build_synthesis_prompt(
    persona_tree: PersonaTree,
    current_turn: int,
    seeker_messages: List[str] | None = None,
) -> str:
    """Build the narrative synthesis prompt."""

    # Format automatic thoughts.
    thoughts = "\n".join([
        f"- [{t.turn_id}] \"{t.content}\""
        for t in persona_tree.auto_thoughts
    ]) or "(none)"

    # Format cognitive traps.
    traps = "\n".join([
        f"- [{t.turn_id}] {t.trap_type}: \"{t.evidence_quote}\""
        for t in persona_tree.cognitive_traps
    ]) or "(none)"

    # Format recent seeker messages to preserve people / events / facts.
    seeker_lines = ""
    if seeker_messages:
        seeker_lines = "\n".join([
            f"- {msg}" for msg in seeker_messages
        ])

    return f"""# Role
You are a narrative case archivist.
Based on the client's dialogue, organize a concise structured record.
Record facts, relationships, events, and user-stated positions only.
Do not provide diagnosis or treatment advice.

# Client Background
- Problem type: {persona_tree.problem_type or 'unknown'}
- Emotion type: {persona_tree.emotion_type or 'unknown'}
- Situation: {persona_tree.situation or 'unknown'}

# Extracted Automatic Thoughts ({len(persona_tree.auto_thoughts)})
{thoughts}

# Identified Cognitive Traps
{traps}

# Recent User Quotes
{seeker_lines or '(none)'}

# Tasks

## 1. Narrative Profile (narrative_profile)
Output a structured narrative profile, no more than 800 characters total.
Follow this template strictly:

```
## People and Relationships
- User: [basic information]
- [Person A]: [relationship to user, how they know each other, key details]
- [Person B]: ...
(make the relationship links explicit, e.g. "User met B through A", "A and B are coworkers")

## Key Event Chain
[event 1] -> [event 2] -> [event 3] -> ...
(connect the sequence clearly through time or causality: because X happened, Y followed)
(if there is no clear event chain, use an ongoing state or repeating behavior pattern)

## Current Conflict Mechanism
[describe the recurring inner conflict or behavior loop happening right now in 2-3 sentences]

## User Stance and Values
- [attitudes, beliefs, or bottom lines the user explicitly stated, one per line]
```

Requirements:
- People and relationships: clearly state each person's relationship to the user and, when relevant, to each other. If there are no other people, include only the user.
- Key event chain: preserve concrete details such as places, causes, and outcomes.
- Current conflict mechanism: focus on what recurring tension or loop is happening now.
- User stance: record only what the user explicitly stated; do not infer values they never voiced.
- Do not use vague pronouns such as he/she/they/it. Use specific labels or names to avoid ambiguity.
- Do not write long prose paragraphs.

## 2. Thought Clusters (thought_clusters)
Group them using the CBT cognitive triangle dimensions: self / others_world / future.

## 3. Structured Claims (claims)
Split important facts from the profile into separate claims and label:
- status: active / denied / conflict
- source: user_stated / inferred

## 4. Notes
If the evidence is weak or contradictory, note that briefly.

# Important
1. Preserve concrete facts such as names, relationships, places, and event details.
2. If the user has denied something, mark it as denied. Do not ignore it.
3. Do not add clinical inference; record facts only.
4. Keep the profile within 800 characters and prioritize relationships plus causal chain.
5. Adapt emphasis by problem type: relationship cases should focus on people and event chain; study/work stress should focus on situational patterns; mood cases should focus on conflict mechanism."""


# ============================================================================
# Merge decision prompt — narrative profile update
# Used by merge_decision_executor together with MergeDecisionResult.
# ============================================================================

class MergeDecisionResult(BaseModel):
    """Narrative profile merge/update result."""
    # Fully updated narrative
    updated_narrative: str = Field(
        description="Fully updated narrative profile including new information"
    )
    # Updated claims
    updated_claims: List[SynthesizedClaim] = Field(default_factory=list)
    # Short update summary
    update_summary: str = Field(
        default="",
        description="Short summary of what changed"
    )


def build_merge_decision_prompt(
    case_formulation: CaseFormulation,
    new_markers: ExtractedMarkers,
    current_turn: int,
    seeker_messages: List[str] | None = None,
) -> str:
    """Build the narrative update prompt."""

    existing_narrative = case_formulation.narrative_profile or "(no profile yet)"

    # Format existing claims.
    existing_claims = "\n".join([
        f"- [{c.status}] {c.content}"
        for c in case_formulation.claims
    ]) or "(none)"

    # Format new evidence.
    new_thoughts = "\n".join([
        f"- [{t.turn_id}] \"{t.content}\""
        for t in new_markers.auto_thoughts
    ]) or "(no new thoughts)"

    new_traps = "\n".join([
        f"- [{t.turn_id}] {t.trap_type}: \"{t.evidence_quote}\""
        for t in new_markers.cognitive_traps
    ]) or "(no new traps)"

    seeker_lines = ""
    if seeker_messages:
        seeker_lines = "\n".join([f"- {msg}" for msg in seeker_messages])

    return f"""# Role
You are a narrative case archivist.
Update the client's case record using the new information.

# Existing Narrative Profile
{existing_narrative}

# Existing Claims
{existing_claims}

# Newly Extracted Automatic Thoughts (Turn {current_turn})
{new_thoughts}

# Newly Identified Cognitive Traps
{new_traps}

# Recent User Quotes
{seeker_lines or '(none)'}

# Task
Update both the narrative profile and the claim list.
Rules:
1. New people or new events -> append them to the correct section.
2. If the user denies an old claim -> change its status to denied, and remove it from the narrative or mark it as [denied].
3. If new information conflicts with old information -> preserve both sides and mark the claim as conflict.
4. If existing content remains valid -> keep it unchanged.
5. Output the full updated narrative profile, not a delta patch.
6. Keep the structured format (People and Relationships / Key Event Chain / Current Conflict Mechanism / User Stance and Values) and stay within 800 characters total.
7. Preserve already-established relationship and event structure whenever possible; only make local additions or corrections instead of rewriting everything.

# Important
1. Do not delete denied claims; mark them as denied.
2. Preserve all relationship details and make links between people explicit.
3. Do not add clinical inference.
4. Do not use vague pronouns such as he/she/it/they. Use specific labels or names to avoid ambiguity."""
