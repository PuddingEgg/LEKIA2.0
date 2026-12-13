"""
PersonaGraph builder.

LangGraph construction for the persona subgraph.

Architecture (upgraded version with case formulation support):
┌─────────────────────────────────────────────────────────────────┐
│                   PersonaGraph (subgraph)
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   START → [collect_buffer] → [should_analyze?]                  │
│                                    │                            │
│                     ╭──────────────┴──────────────╮             │
│                     ↓ (<3 turns)         ↓ (>=3 turns)
│               [pass_through]    [clinical_analyzer]             │
│                     │                   │                       │
│                     │                   ↓                       │
│                     │           [update_persona_tree]           │
│                     │                   │                       │
│                     │                   ↓                       │
│                     │           [should_synthesize?]  # rule-based router, no LLM
│                     │                   │                       │
│                     │        ╭─────────┴─────────╮              │
│                     │   ↓(skip)           ↓(synthesize)         │
│                     │  [merge_check]  [case_formulation_        │
│                     │        │          synthesizer]            │
│                     │        ↓                │                 │
│                     │  [merge_decision_       │                 │
│                     │    executor]            │                 │
│                     │        │                │                 │
│                     ╰────────┴────────────────╯                 │
│                               ↓                                 │
│                              END                                │
└─────────────────────────────────────────────────────────────────┘
"""

import logging

from langgraph.graph import StateGraph, START, END

# Design notes:
# - PersonaGraph is an observer subgraph: it never generates dialogue replies and only updates persona_tree.
# - Analysis trigger: collect_buffer accumulates seeker turns; should_analyze checks buffer size
#   (ANALYSIS_BUFFER_THRESHOLD) to decide whether to enter clinical_analyzer.
# - Clinical extraction: clinical_analyzer extracts markers from the recent dialogue.
# - Persona update: update_persona_tree writes extracted results into PersonaTree and refreshes stage signals.
# - should_synthesize is the threshold gate for periodic full synthesis:
#   - first synthesis: auto_thoughts >= SYNTHESIS_THRESHOLD
#   - incremental synthesis: new auto_thoughts since last synthesis >= INCREMENTAL_SYNTHESIS_THRESHOLD
# - case_formulation_synthesizer is the LLM node that truly generates / rebuilds the narrative profile.
# - merge_decision_executor is a lighter LLM-based update when synthesis threshold is not met:
#   - it only merges / updates / appends evidence; if a new narrative rebuild is needed it sets force_synthesis=True
# - should_force_synthesize checks force_synthesis; when true, synthesis is forced.

try:
    # Package imports (when loaded as a module)
    from .state import PersonaGraphState, PersonaTree, Message
    from .nodes import (
        collect_buffer,
        clinical_analyzer,
        update_persona_tree,
        pass_through,
        should_analyze,
        # Case formulation nodes
        should_synthesize,
        case_formulation_synthesizer,
        merge_decision_executor,
        should_force_synthesize
    )
except ImportError:
    # Fallback for file-based loading (e.g., langgraph dev)
    from persona_graph.state import PersonaGraphState, PersonaTree, Message
    from persona_graph.nodes import (
        collect_buffer,
        clinical_analyzer,
        update_persona_tree,
        pass_through,
        should_analyze,
        # Case formulation nodes
        should_synthesize,
        case_formulation_synthesizer,
        merge_decision_executor,
        should_force_synthesize
    )


def create_persona_graph() -> StateGraph:
    """
    Create the PersonaGraph subgraph.

    This observer subgraph never generates dialogue replies. It only:
    1. collects dialogue messages
    2. analyzes every 3 turns
    3. extracts clinical markers
    4. updates PersonaTree
    5. synthesizes case formulation when evidence is sufficient
    6. performs LLM-based merge updates for incremental evidence

    Returns:
        A compiled StateGraph
    """
    logging.info("Creating PersonaGraph subgraph (with case formulation)...")

    # Create the graph: all nodes / edges share the same state machine.
    graph = StateGraph(PersonaGraphState)

    # ========================================
    # 1. Add nodes
    # ========================================
    # Collect seeker messages into the analysis buffer.
    graph.add_node("collect_buffer", collect_buffer)
    # When the threshold is met, call the LLM to extract clinical markers.
    graph.add_node("clinical_analyzer", clinical_analyzer)
    # Write extracted results into PersonaTree.
    graph.add_node("update_persona_tree", update_persona_tree)
    # End early when the analysis threshold is not met.
    graph.add_node("pass_through", pass_through)
    # Case formulation nodes
    graph.add_node("case_formulation_synthesizer", case_formulation_synthesizer)
    # Merge / update the narrative when there is new evidence.
    graph.add_node("merge_decision_executor", merge_decision_executor)

    # ========================================
    # 2. Add edges
    # ========================================

    # START -> collect_buffer: every run begins by collecting new messages.
    graph.add_edge(START, "collect_buffer")

    # collect_buffer -> [should_analyze?]: analyze only if the buffer is large enough.
    graph.add_conditional_edges(
        "collect_buffer",
        should_analyze,
        {
            "analyze": "clinical_analyzer",
            "pass": "pass_through"
        }
    )

    # clinical_analyzer -> update_persona_tree: persist structured LLM output into PersonaTree.
    graph.add_edge("clinical_analyzer", "update_persona_tree")

    # update_persona_tree -> [should_synthesize?]: trigger narrative synthesis when evidence is sufficient.
    graph.add_conditional_edges(
        "update_persona_tree",
        should_synthesize,
        {
            "synthesize": "case_formulation_synthesizer",
            "skip": "merge_decision_executor"
        }
    )

    # case_formulation_synthesizer -> END: finish the run after synthesis.
    graph.add_edge("case_formulation_synthesizer", END)

    # merge_decision_executor -> [should_force_synthesize?]
    # If the updater decides a full rebuild is needed, force synthesis; otherwise end.
    graph.add_conditional_edges(
        "merge_decision_executor",
        should_force_synthesize,
        {
            "synthesize": "case_formulation_synthesizer",
            "end": END
        }
    )

    # pass_through -> END: finish immediately when nothing is analyzed.
    graph.add_edge("pass_through", END)

    # ========================================
    # 3. Compile
    # ========================================
    # The compiled graph can be invoked directly.
    compiled = graph.compile()
    logging.info("PersonaGraph subgraph created")

    return compiled


def create_initial_state(
    messages: list = None,
    problem_type: str = "",
    emotion_type: str = "",
    situation: str = "",
    session_id: str = "",
    user_id: str = "anonymous",
    initial_distress: int = 3
) -> PersonaGraphState:
    """
    Create the initial PersonaGraph state.

    Args:
        messages: Initial message list
        problem_type: Problem type, e.g. "job stress"
        emotion_type: Emotion type, e.g. "anxiety"
        situation: Situation description
        session_id: Session ID
        user_id: User ID
        initial_distress: Initial distress rating (1-5)

    Returns:
        Initialized PersonaGraphState
    """
    from .state import ClinicalSnapshot

    # Create the initial persona tree with session metadata and distress baseline.
    persona_tree = PersonaTree(
        user_id=user_id,
        session_id=session_id,
        problem_type=problem_type,
        emotion_type=emotion_type,
        situation=situation,
        snapshot=ClinicalSnapshot(distress_level=initial_distress)
    )

    return PersonaGraphState(
        # Existing dialogue history (empty by default)
        messages=messages or [],
        # Current turn (-1 when there is no dialogue yet)
        current_turn=len(messages) - 1 if messages else -1,
        # Buffer used to accumulate seeker messages pending analysis
        buffer=[],
        # Last analyzed turn (-1 means analysis has not run yet)
        last_analysis_turn=-1,
        # Initial persona tree
        persona_tree=persona_tree,
        # Whether analysis was triggered in this run
        analysis_triggered=False,
        # Extracted markers from this run (for debugging / tracing)
        extracted_markers={},
        # If merge logic requests a full rebuild, this will force synthesis
        force_synthesis=False
    )


# ============================================================================
# Convenience helper: process a single new message
# ============================================================================

def process_message(
    graph,
    state: PersonaGraphState,
    new_message: Message
) -> PersonaGraphState:
    """
    Process a single new message.

    Convenience helper for step-by-step dialogue processing.

    Args:
        graph: Compiled PersonaGraph
        state: Current state
        new_message: New message

    Returns:
        Updated state
    """
    # Append the new message to the accumulated dialogue history.
    updated_messages = state["messages"] + [new_message]

    # Advance current_turn and update the accumulated history.
    updated_state = {
        **state,
        "messages": updated_messages,
        "current_turn": new_message.turn_id
    }

    # Run the subgraph through the full collect -> analyze -> update / synthesize flow.
    result = graph.invoke(updated_state)

    return result


def process_conversation(
    graph,
    messages: list[Message],
    problem_type: str = "",
    emotion_type: str = "",
    situation: str = "",
    initial_distress: int = 3,
    track_history: bool = False
) -> PersonaGraphState:
    """
    Process a full conversation.

    Handles the conversation one message at a time and returns the final state.

    Args:
        graph: Compiled PersonaGraph
        messages: Full message list
        problem_type: Problem type
        emotion_type: Emotion type
        situation: Situation description
        initial_distress: Initial distress level
        track_history: Whether to record persona snapshots after each update

    Returns:
        Final state containing the complete PersonaTree.
        If track_history=True, the state also includes a "persona_history" field.
    """
    logging.info(f"Processing conversation: {len(messages)} messages, problem_type={problem_type}")

    # Create initial state without triggering analysis immediately.
    state = create_initial_state(
        messages=[],
        problem_type=problem_type,
        emotion_type=emotion_type,
        situation=situation,
        initial_distress=initial_distress
    )

    # Persona history (only when track_history=True)
    persona_history = []

    if track_history:
        # Record the initial persona snapshot.
        persona_history.append({
            "turn": -1,
            "event": "initialized",
            "persona_tree": state["persona_tree"].model_dump()
        })

    # Process messages one by one; each message triggers one subgraph run.
    for i, msg in enumerate(messages):
        logging.debug(f"Processing message {i+1}/{len(messages)}: [{msg.speaker}]")

        # Save the pre-update snapshot for comparison.
        if track_history:
            before_tree = state["persona_tree"].model_dump()

        state = process_message(graph, state, msg)

        # If analysis ran, store the updated persona snapshot.
        if track_history and state.get("analysis_triggered"):
            after_tree = state["persona_tree"].model_dump()
            event_record = {
                "turn": msg.turn_id,
                "event": "analysis_update",
                "message": msg.content,
                "before": before_tree,
                "after": after_tree,
                "extracted_markers": state.get("extracted_markers", {})
            }

            # Record synthesis if it happened.
            if state.get("synthesis_triggered"):
                event_record["event"] = "analysis_plus_synthesis"
                event_record["case_formulation"] = after_tree.get("case_formulation", {})

            # Record merge execution if it happened.
            if state.get("merge_executed"):
                event_record["merge_executed"] = True
                merge_history = after_tree.get("case_formulation", {}).get("merge_history", [])
                if merge_history:
                    event_record["last_merge"] = merge_history[-1]

            persona_history.append(event_record)

    # Attach history to the returned state.
    if track_history:
        state["persona_history"] = persona_history

    return state


# ============================================================================
# Export compiled graph instance
# ============================================================================

# Default compiled instance
persona_graph = create_persona_graph()
# persona_graph is a compiled graph instance.
