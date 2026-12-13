"""
PersonaGraph nodes.

Implementation for the persona subgraph.

Node responsibilities:
1. collect_buffer: accumulate messages into the analysis buffer
2. clinical_analyzer: call the LLM to extract clinical markers
3. update_persona_tree: write extracted markers into the persona tree
4. case_formulation_synthesizer: synthesize a narrative profile when evidence is sufficient
5. merge_decision_executor: run LLM-based narrative update / merge
6. pass_through: exit early when no analysis is triggered
"""

import os
import json
import uuid
import logging
from typing import Literal, List
from datetime import datetime

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from .config import (
    ANALYSIS_BUFFER_THRESHOLD,
    SYNTHESIS_THRESHOLD,
    INCREMENTAL_SYNTHESIS_THRESHOLD,
    DEFAULT_MODEL,
    DEEPSEEK_BASE_URL,
    EXTRACTION_TEMPERATURE,
    SYNTHESIS_TEMPERATURE,
    DISTRESS_DEFAULT_FOR_ROUTING,
)
from .state import (
    PersonaGraphState,
    PersonaTree,
    Message,
    ClinicalSnapshot,
    AutoThought,
    CognitiveTrap,
    AwarenessLevel,
    CognitiveRestructure,
    StageHint,
    # Case formulation models
    ThoughtCluster,
    ClusteredThoughts,
    LogicChainNode,
    CoreLogicChain,
    MergeDecision,
    CaseFormulation
)
from .prompts import (
    build_extraction_prompt,
    build_synthesis_prompt,
    build_merge_decision_prompt,
    ExtractedMarkers,
    SynthesisResult,
    MergeDecisionResult
)


def _get_llm_api_key() -> str | None:
    """Get DeepSeek API key."""
    return os.environ.get("DEEPSEEK_API_KEY")


# ============================================================================
# Node 1: collect_buffer
# ============================================================================

def collect_buffer(state: PersonaGraphState) -> PersonaGraphState:
    """
    Collect new messages into the analysis buffer.

    Logic:
    - only collect seeker messages
    - only collect messages after the last analysis turn
    - the buffer is a strict rolling analysis buffer, not full history
    """
    logging.debug("[collect_buffer] Collecting messages into buffer")

    # Full dialogue history (supporter + seeker)
    messages = state.get("messages", [])
    # Last turn that triggered analysis
    last_analysis_turn = state.get("last_analysis_turn", -1)
    # Current pending analysis buffer
    current_buffer = state.get("buffer", [])

    # Collect new seeker messages since the last analysis
    existing_turn_ids = {m.turn_id for m in current_buffer}
    new_seeker_messages = [
        m for m in messages
        if m.turn_id > last_analysis_turn and m.speaker == "seeker" and m.turn_id not in existing_turn_ids
    ]

    # Merge into buffer
    updated_buffer = current_buffer + new_seeker_messages

    logging.debug(
        f"Last analysis turn: {last_analysis_turn}, "
        f"new: {len(new_seeker_messages)}, total: {len(updated_buffer)}"
    )

    return {
        **state,
        "buffer": updated_buffer
    }


# ============================================================================
# Node 2: clinical_analyzer
# ============================================================================

def clinical_analyzer(state: PersonaGraphState) -> PersonaGraphState:
    """
    Core analysis node.

    Calls DeepSeek and extracts clinical markers via structured output.
    """
    logging.info("[clinical_analyzer] Extracting clinical markers via LLM")

    # Window to analyze (seeker only)
    buffer = state.get("buffer", [])
    # Existing persona tree for context
    persona_tree = state.get("persona_tree", PersonaTree())
    # Current turn
    current_turn = state.get("current_turn", 0)

    if not buffer:
        logging.debug("Buffer is empty; skipping analysis")
        return {
            **state,
            "extracted_markers": {},
            "analysis_triggered": False
        }

    # Current CBT stage, only used as prompt context
    stage_info = StageHint.from_persona_tree(persona_tree)

    # Build the extraction prompt
    prompt = build_extraction_prompt(buffer, persona_tree, stage_info.stage)

    # Initialize the LLM (skip if key is missing)
    api_key = _get_llm_api_key()
    if not api_key:
        logging.error("DEEPSEEK_API_KEY is not set")
        return {
            **state,
            "extracted_markers": {},
            "analysis_triggered": False
        }

    llm = ChatOpenAI(
        model=DEFAULT_MODEL,
        api_key=api_key,
        base_url=DEEPSEEK_BASE_URL,
        temperature=EXTRACTION_TEMPERATURE
    )

    # Structured output enforced by the Pydantic schema
    structured_llm = llm.with_structured_output(
        ExtractedMarkers,
        method="function_calling",
    )

    try:
        logging.debug(f"Analyzing {len(buffer)} messages...")

        result: ExtractedMarkers = structured_llm.invoke(prompt)

        # Convert to plain dicts for downstream updates
        markers = {
            "snapshot": result.snapshot.model_dump(),
            "auto_thoughts": [t.model_dump() for t in result.auto_thoughts],
            "cognitive_traps": [t.model_dump() for t in result.cognitive_traps],
            "awareness": result.awareness.model_dump(),
            "restructures": [r.model_dump() for r in result.restructures]
        }

        logging.info(
            f"Extraction complete: distress={markers['snapshot']['distress_level']}/5, "
            f"auto_thoughts={len(markers['auto_thoughts'])}, "
            f"cognitive_traps={len(markers['cognitive_traps'])}"
        )

        return {
            **state,
            "extracted_markers": markers,
            "buffer": [],  # strictly clear the buffer to avoid duplicate analysis
            "last_analysis_turn": current_turn,
            "analysis_triggered": True
        }

    except Exception as e:
        logging.error(f"LLM call failed: {e}")
        # Keep the buffer so the next run can retry.
        return {
            **state,
            "extracted_markers": {},
            "analysis_triggered": False
        }


# ============================================================================
# Node 3: update_persona_tree
# ============================================================================

def update_persona_tree(state: PersonaGraphState) -> PersonaGraphState:
    """
    Update PersonaTree using extracted markers.

    Update strategy:
    - snapshot: overwrite
    - auto_thoughts: append with deduplication
    - cognitive_traps: append
    - awareness: overwrite while preserving past signals
    - restructures: append
    """
    logging.info("[update_persona_tree] Updating persona tree")

    # Extracted markers from this run
    markers = state.get("extracted_markers", {})
    # Current persona tree
    tree = state.get("persona_tree", PersonaTree())

    if not markers:
        logging.debug("No markers to update")
        return state

    # Deep copy to keep updates effectively immutable
    from datetime import datetime
    updated_tree = tree.model_copy(deep=True)
    updated_tree.last_updated = datetime.now().isoformat()

    # 1. Update clinical snapshot
    if markers.get("snapshot"):
        snapshot_data = markers["snapshot"]

        # Accumulate "I don't know" count; >=3 is treated as resistance
        old_dont_know = updated_tree.snapshot.dont_know_count
        new_dont_know = snapshot_data.get("dont_know_count", 0)

        # Add to the count if there are new signals; otherwise reset
        if new_dont_know > 0:
            total_dont_know = old_dont_know + new_dont_know
        else:
            # A normal reply resets the count
            total_dont_know = 0

        # Overwrite snapshot
        updated_tree.snapshot = ClinicalSnapshot(
            # Current routing no longer trusts LLM distress as a stage signal.
            # It stays fixed until user self-rating is integrated.
            distress_level=DISTRESS_DEFAULT_FOR_ROUTING,
            resistance=snapshot_data.get("resistance", False) or total_dont_know >= 3,
            resistance_signals=snapshot_data.get("resistance_signals", []),
            dont_know_count=total_dont_know,
        )
        logging.debug(
            f"Snapshot updated: distress={updated_tree.snapshot.distress_level}/5, "
            f"resistance={updated_tree.snapshot.resistance}"
        )

    # 2. Add automatic thoughts with content-based deduplication
    new_thoughts = markers.get("auto_thoughts", [])
    added_thoughts = 0
    for thought_data in new_thoughts:
        # Deduplicate by exact content
        exists = any(
            t.content == thought_data["content"]
            for t in updated_tree.auto_thoughts
        )
        if not exists:
            updated_tree.auto_thoughts.append(AutoThought(**thought_data))
            added_thoughts += 1

    if added_thoughts > 0:
        logging.debug(f"Automatic thoughts: +{added_thoughts} (total {len(updated_tree.auto_thoughts)})")

    # 3. Add cognitive traps (validator handles zh/en normalization)
    new_traps = markers.get("cognitive_traps", [])
    for trap_data in new_traps:
        updated_tree.cognitive_traps.append(CognitiveTrap(**trap_data))

    if new_traps:
        logging.debug(f"Cognitive traps: +{len(new_traps)}")

    # 4. Update awareness while preserving past insight signals
    if markers.get("awareness"):
        awareness_data = markers["awareness"]
        old_insights = updated_tree.awareness.insight_signals
        new_insights = awareness_data.get("insight_signals", [])

        # Merge insight signals with deduplication
        all_insights = list(set(old_insights + new_insights))

        updated_tree.awareness = AwarenessLevel(
            understanding_proof=(
                updated_tree.awareness.understanding_proof or
                awareness_data.get("understanding_proof", False)
            ),
            self_identification=(
                updated_tree.awareness.self_identification or
                awareness_data.get("self_identification", False)
            ),
            insight_signals=all_insights
        )

        if awareness_data.get("understanding_proof") or awareness_data.get("self_identification"):
            logging.debug(
                f"Awareness updated: understanding_proof={updated_tree.awareness.understanding_proof}, "
                f"self_identification={updated_tree.awareness.self_identification}"
            )

    # 5. Append cognitive restructures without deduplication
    new_restructures = markers.get("restructures", [])
    for restructure_data in new_restructures:
        updated_tree.restructures.append(CognitiveRestructure(**restructure_data))

    if new_restructures:
        logging.debug(f"Cognitive restructures: +{len(new_restructures)}")

    # Log stage readiness markers
    logging.info(
        f"Stage readiness: education={updated_tree.ready_for_education}, "
        f"intervention={updated_tree.ready_for_intervention}, "
        f"homework={updated_tree.ready_for_homework}"
    )

    return {
        **state,
        "persona_tree": updated_tree
    }


# ============================================================================
# Node 4: pass_through
# ============================================================================

def pass_through(state: PersonaGraphState) -> PersonaGraphState:
    """
    Pass through when the analysis threshold is not met.

    The state is not modified beyond marking that no analysis ran.
    """
    # Only record current buffer size; do not mutate state.
    buffer = state.get("buffer", [])
    logging.debug(f"[pass_through] Buffer size: {len(buffer)}, threshold not met")

    return {
        **state,
        "analysis_triggered": False,
        "extracted_markers": {}
    }


# ============================================================================
# Routing helpers
# ============================================================================

def should_analyze(state: PersonaGraphState) -> Literal["analyze", "pass"]:
    """
    Decide whether analysis should run.

    Condition:
    1. seeker messages in the buffer >= ANALYSIS_BUFFER_THRESHOLD
    """
    # The buffer should only contain seeker messages.
    buffer = state.get("buffer", [])

    # Trigger analysis only when the minimum message count is reached.
    seeker_count = len([m for m in buffer if m.speaker == "seeker"])
    if seeker_count >= ANALYSIS_BUFFER_THRESHOLD:
        logging.info(f"[should_analyze] Analysis threshold reached: {seeker_count}")
        return "analyze"

    logging.debug(f"[should_analyze] Below threshold: {seeker_count}/{ANALYSIS_BUFFER_THRESHOLD}")
    return "pass"


# ============================================================================
# Case formulation nodes
# ============================================================================


def should_synthesize(state: PersonaGraphState) -> Literal["synthesize", "skip"]:
    """
    Decide whether case formulation synthesis should run.

    Conditions:
    1. automatic thoughts >= SYNTHESIS_THRESHOLD
    2. either synthesis has never run, or enough new evidence has accumulated since the last synthesis
    """
    # Read current persona tree and synthesis status
    tree = state.get("persona_tree", PersonaTree())
    total_thoughts = len(tree.auto_thoughts)
    last_synthesis_turn = tree.case_formulation.last_synthesis_turn

    # First synthesis: enough evidence accumulated
    if last_synthesis_turn == -1 and total_thoughts >= SYNTHESIS_THRESHOLD:
        logging.info(f"[should_synthesize] First synthesis: {total_thoughts} automatic thoughts")
        return "synthesize"

    # Incremental synthesis: enough new evidence since last synthesis
    if last_synthesis_turn >= 0:
        new_thoughts_since_synthesis = sum(
            1 for t in tree.auto_thoughts if t.turn_id > last_synthesis_turn
        )
        if new_thoughts_since_synthesis >= INCREMENTAL_SYNTHESIS_THRESHOLD:
            logging.info(f"[should_synthesize] Incremental synthesis: +{new_thoughts_since_synthesis}")
            return "synthesize"

    logging.debug(f"[should_synthesize] Skip synthesis for now: {total_thoughts} automatic thoughts")
    return "skip"


def should_force_synthesize(state: PersonaGraphState) -> Literal["synthesize", "end"]:
    """Whether to force a full narrative re-synthesis after an update."""
    if state.get("force_synthesis"):
        return "synthesize"
    return "end"


def case_formulation_synthesizer(state: PersonaGraphState) -> PersonaGraphState:
    """
    Case formulation synthesis node.

    Integrates scattered clinical markers and user quotes into a narrative profile:
    1. thought clusters (CBT cognitive triangle)
    2. narrative profile (people, events, conflicts, user stance)
    3. structured claims (active / denied / conflict)

    Trigger condition: automatic thoughts >= SYNTHESIS_THRESHOLD
    """
    logging.info("[case_formulation_synthesizer] Running narrative synthesis")

    tree = state.get("persona_tree", PersonaTree())
    current_turn = state.get("current_turn", 0)
    force_synthesis = state.get("force_synthesis", False)

    if len(tree.auto_thoughts) < SYNTHESIS_THRESHOLD and not force_synthesis:
        logging.warning(f"Insufficient evidence: {len(tree.auto_thoughts)}/{SYNTHESIS_THRESHOLD}")
        return state
    if force_synthesis:
        logging.info("Force synthesis enabled; ignoring evidence threshold")

    api_key = _get_llm_api_key()
    if not api_key:
        logging.error("DEEPSEEK_API_KEY is not set")
        return state

    llm = ChatOpenAI(
        model=DEFAULT_MODEL,
        api_key=api_key,
        base_url=DEEPSEEK_BASE_URL,
        temperature=SYNTHESIS_TEMPERATURE
    )

    # Recent seeker quotes to preserve people / events / facts
    messages = state.get("messages", [])
    seeker_messages = [
        m.content for m in messages
        if m.speaker == "seeker"
    ][-6:]  # last 6 seeker turns

    prompt = build_synthesis_prompt(tree, current_turn, seeker_messages=seeker_messages)

    structured_llm = llm.with_structured_output(
        SynthesisResult,
        method="function_calling",
    )

    try:
        logging.debug(
            f"Synthesizing {len(tree.auto_thoughts)} automatic thoughts + "
            f"{len(seeker_messages)} seeker quotes..."
        )

        result: SynthesisResult = structured_llm.invoke(prompt)

        updated_tree = tree.model_copy(deep=True)
        updated_tree.last_updated = datetime.now().isoformat()

        # Update thought clusters
        new_clustered = ClusteredThoughts()
        for cluster in result.thought_clusters:
            thought_cluster = ThoughtCluster(
                clinical_label=cluster.clinical_label,
                evidence_quotes=cluster.evidence_quotes,
                cognitive_trap_type=cluster.cognitive_trap_type,
                turn_ids=cluster.turn_ids
            )
            if cluster.dimension == "self":
                new_clustered.self_thoughts.append(thought_cluster)
            elif cluster.dimension == "others_world":
                new_clustered.others_world_thoughts.append(thought_cluster)
            elif cluster.dimension == "future":
                new_clustered.future_thoughts.append(thought_cluster)

        updated_tree.case_formulation.clustered_thoughts = new_clustered

        # Update narrative profile
        updated_tree.case_formulation.narrative_profile = result.narrative_profile

        # Update structured claims
        from .state import NarrativeClaim
        updated_tree.case_formulation.claims = [
            NarrativeClaim(
                content=c.content,
                status=c.status,
                turn_id=c.turn_id if c.turn_id >= 0 else current_turn,
                source=c.source,
            )
            for c in result.claims
        ]

        # Update synthesis metadata
        updated_tree.case_formulation.last_synthesis_turn = current_turn
        updated_tree.case_formulation.synthesis_count += 1

        logging.info(
            f"Narrative synthesis complete: "
            f"clusters(self={len(new_clustered.self_thoughts)}, "
            f"others_world={len(new_clustered.others_world_thoughts)}, "
            f"future={len(new_clustered.future_thoughts)}), "
            f"claims={len(result.claims)}"
        )
        logging.debug(f"Narrative preview: {result.narrative_profile[:100]}...")

        return {
            **state,
            "persona_tree": updated_tree,
            "synthesis_triggered": True,
            "force_synthesis": False
        }

    except Exception as e:
        logging.error(f"Narrative synthesis failed: {e}")
        return {
            **state,
            "synthesis_triggered": False,
            "force_synthesis": False
        }


def merge_decision_executor(state: PersonaGraphState) -> PersonaGraphState:
    """
    Narrative profile update node.

    When a narrative already exists and new evidence appears, let the LLM update it:
    - add new people / events
    - mark denied content as denied
    - mark conflicting content as conflict
    """
    logging.info("[merge_decision_executor] Updating narrative profile")

    tree = state.get("persona_tree", PersonaTree())
    markers = state.get("extracted_markers", {})
    current_turn = state.get("current_turn", 0)

    # Skip when no narrative exists yet; the first one comes from synthesizer
    if not tree.case_formulation.narrative_profile:
        logging.debug("No existing narrative profile; skipping update")
        return state

    new_thoughts = markers.get("auto_thoughts", [])
    new_traps = markers.get("cognitive_traps", [])

    if not new_thoughts and not new_traps:
        logging.debug("No new evidence; skipping update")
        return state

    api_key = _get_llm_api_key()
    if not api_key:
        logging.error("DEEPSEEK_API_KEY is not set")
        return state

    llm = ChatOpenAI(
        model=DEFAULT_MODEL,
        api_key=api_key,
        base_url=DEEPSEEK_BASE_URL,
        temperature=EXTRACTION_TEMPERATURE
    )

    snapshot_data = markers.get("snapshot", {})
    awareness_data = markers.get("awareness", {})

    extracted = ExtractedMarkers(
        snapshot=ClinicalSnapshot(**snapshot_data) if snapshot_data else ClinicalSnapshot(),
        auto_thoughts=[AutoThought(**t) for t in new_thoughts],
        cognitive_traps=[CognitiveTrap(**t) for t in new_traps],
        awareness=AwarenessLevel(**awareness_data) if awareness_data else AwarenessLevel(),
        restructures=[]
    )

    # Recent seeker quote window
    messages = state.get("messages", [])
    seeker_messages = [
        m.content for m in messages
        if m.speaker == "seeker"
    ][-6:]

    prompt = build_merge_decision_prompt(
        tree.case_formulation, extracted, current_turn,
        seeker_messages=seeker_messages,
    )

    structured_llm = llm.with_structured_output(
        MergeDecisionResult,
        method="function_calling",
    )

    try:
        logging.info(f"Updating narrative profile with {len(new_thoughts)} new thoughts...")

        decision: MergeDecisionResult = structured_llm.invoke(prompt)

        updated_tree = tree.model_copy(deep=True)
        updated_tree.last_updated = datetime.now().isoformat()

        # Update narrative profile
        updated_tree.case_formulation.narrative_profile = decision.updated_narrative

        # Update claims
        from .state import NarrativeClaim
        updated_tree.case_formulation.claims = [
            NarrativeClaim(
                content=c.content,
                status=c.status,
                turn_id=c.turn_id if c.turn_id >= 0 else current_turn,
                source=c.source,
            )
            for c in decision.updated_claims
        ]

        # Record merge/update history
        merge_record = MergeDecision(
            turn_id=current_turn,
            action="update_narrative",
            target_chain_id=None,
            reason=decision.update_summary[:20] if decision.update_summary else "narrative_update",
            new_evidence=[t.content for t in extracted.auto_thoughts],
        )
        updated_tree.case_formulation.merge_history.append(merge_record)

        logging.info(f"Narrative update complete: {decision.update_summary}")

        return {
            **state,
            "persona_tree": updated_tree,
            "merge_executed": True,
            "force_synthesis": False,
        }

    except Exception as e:
        logging.error(f"Narrative update failed: {e}")
        return {
            **state,
            "merge_executed": False
        }
