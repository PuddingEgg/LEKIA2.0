"""
PersonaGraph utilities.

Formatting helpers for PersonaTree and Case Formulation output.
"""

from .state import PersonaTree


# ============================================================================
# Display helpers
# ============================================================================

def print_persona_tree(tree: PersonaTree, verbose: bool = True) -> str:
    """
    Pretty-print PersonaTree.

    Args:
        tree: PersonaTree instance
        verbose: Whether to include details

    Returns:
        Formatted string
    """
    # Summary header
    lines = [
        "=" * 60,
        "📊 User Persona (PersonaTree)",
        "=" * 60,
        "",
        f"🔖 Session ID: {tree.session_id}",
        f"📋 Problem Type: {tree.problem_type}",
        f"😔 Emotion Type: {tree.emotion_type}",
        f"📝 Situation: {tree.situation[:50]}..." if len(tree.situation) > 50 else f"📝 Situation: {tree.situation}",
        "",
        "--- Clinical Snapshot ---",
        f"   Distress: {'🔴' * tree.snapshot.distress_level}{'⚪' * (5 - tree.snapshot.distress_level)} ({tree.snapshot.distress_level}/5)",
        f"   Resistance: {'🚫 Yes' if tree.has_resistance else '✅ No'}",
        "",
        f"--- Automatic Thoughts ({len(tree.auto_thoughts)}) ---"
    ]

    # Automatic thoughts (show up to 5 by default)
    if verbose and tree.auto_thoughts:
        for i, thought in enumerate(tree.auto_thoughts[:5]):
            lines.append(f"   {i+1}. \"{thought.content}\" (turn {thought.turn_id})")
        if len(tree.auto_thoughts) > 5:
            lines.append(f"   ... plus {len(tree.auto_thoughts) - 5} more")
    elif not tree.auto_thoughts:
        lines.append("   (none)")

    lines.extend([
        "",
        f"--- Cognitive Traps ({len(tree.cognitive_traps)}) ---"
    ])

    # Cognitive traps (show up to 5 by default)
    if verbose and tree.cognitive_traps:
        for i, trap in enumerate(tree.cognitive_traps[:5]):
            lines.append(f"   {i+1}. [{trap.trap_type}] \"{trap.evidence_quote[:30]}...\"")
        if len(tree.cognitive_traps) > 5:
            lines.append(f"   ... plus {len(tree.cognitive_traps) - 5} more")
    elif not tree.cognitive_traps:
        lines.append("   (none)")

    lines.extend([
        "",
        "--- Awareness ---",
        f"   Understanding Proof: {'✅ Yes' if tree.awareness.understanding_proof else '❌ No'}",
        f"   Self Identification: {'✅ Yes' if tree.awareness.self_identification else '❌ No'}",
        f"   Insight Signals: {len(tree.awareness.insight_signals)}",
        "",
        f"--- Cognitive Restructures ({len(tree.restructures)}) ---"
    ])

    # Cognitive restructures (show all)
    if verbose and tree.restructures:
        for i, r in enumerate(tree.restructures):
            lines.append(f"   {i+1}. Old: \"{r.old_thought[:20]}...\" -> New: \"{r.new_thought[:20]}...\"")
    elif not tree.restructures:
        lines.append("   (none)")

    lines.extend([
        "",
        "--- CBT Stage Gates ---",
        f"   ➡️ Assessment -> Education: {'✅ minimum evidence reached' if tree.ready_for_education else '❌ insufficient evidence'} (auto_thoughts>=3, current={len(tree.auto_thoughts)} thoughts across {tree.auto_thought_turn_count} turns; final transition is still semantically gated)",
        f"   ➡️ Education -> Intervention: {'✅ ready' if tree.ready_for_intervention else '❌ not ready'}",
        f"   ➡️ Intervention -> Homework: {'✅ ready' if tree.ready_for_homework else '❌ not ready'}",
        "",
        "=" * 60
    ])

    result = "\n".join(lines)
    print(result)
    return result


def print_case_formulation(tree: PersonaTree) -> str:
    """
    Pretty-print Case Formulation.

    Args:
        tree: PersonaTree instance

    Returns:
        Formatted string
    """
    # Case formulation structure
    cf = tree.case_formulation
    lines = [
        "",
        "=" * 60,
        "🧠 Case Formulation",
        "=" * 60,
        f"   Synthesis Count: {cf.synthesis_count}",
        f"   Last Synthesis Turn: {cf.last_synthesis_turn}",
        ""
    ]

    # Thought clusters
    lines.append("--- Thought Clusters (CBT Cognitive Triangle) ---")

    if cf.clustered_thoughts.self_thoughts:
        lines.append("\n   📍 Self:")
        for cluster in cf.clustered_thoughts.self_thoughts:
            trap_str = f" [{cluster.cognitive_trap_type}]" if cluster.cognitive_trap_type else ""
            lines.append(f"      • {cluster.clinical_label}{trap_str}")
            for quote in cluster.evidence_quotes[:2]:
                lines.append(f"        └─ \"{quote[:40]}...\"" if len(quote) > 40 else f"        └─ \"{quote}\"")
    else:
        lines.append("\n   📍 Self: (none)")

    if cf.clustered_thoughts.others_world_thoughts:
        lines.append("\n   🌍 Others / World:")
        for cluster in cf.clustered_thoughts.others_world_thoughts:
            trap_str = f" [{cluster.cognitive_trap_type}]" if cluster.cognitive_trap_type else ""
            lines.append(f"      • {cluster.clinical_label}{trap_str}")
            for quote in cluster.evidence_quotes[:2]:
                lines.append(f"        └─ \"{quote[:40]}...\"" if len(quote) > 40 else f"        └─ \"{quote}\"")
    else:
        lines.append("\n   🌍 Others / World: (none)")

    if cf.clustered_thoughts.future_thoughts:
        lines.append("\n   🔮 Future:")
        for cluster in cf.clustered_thoughts.future_thoughts:
            trap_str = f" [{cluster.cognitive_trap_type}]" if cluster.cognitive_trap_type else ""
            lines.append(f"      • {cluster.clinical_label}{trap_str}")
            for quote in cluster.evidence_quotes[:2]:
                lines.append(f"        └─ \"{quote[:40]}...\"" if len(quote) > 40 else f"        └─ \"{quote}\"")
    else:
        lines.append("\n   🔮 Future: (none)")

    # Logic chains
    lines.append("")
    lines.append(f"--- Logic Chains ({len(cf.logic_chains)}) ---")

    if cf.logic_chains:
        for chain in cf.logic_chains:
            lines.append(f"\n   🔗 Chain: {chain.chain_theme} (ID: {chain.chain_id})")
            lines.append(f"      Confidence: {'🟢' if chain.confidence >= 0.7 else '🟡' if chain.confidence >= 0.4 else '🔴'} {chain.confidence:.0%}")
            lines.append(f"      Summary: {chain.chain_summary}")
            lines.append("")
            lines.append(f"      [Trigger] {chain.trigger.label}")
            for quote in chain.trigger.evidence_quotes[:1]:
                lines.append(f"         └─ \"{quote[:50]}...\"" if len(quote) > 50 else f"         └─ \"{quote}\"")
            lines.append("         ↓")

            for belief in chain.intermediate_beliefs:
                lines.append(f"      [Belief] {belief.label}")
                for quote in belief.evidence_quotes[:1]:
                    lines.append(f"         └─ \"{quote[:50]}...\"" if len(quote) > 50 else f"         └─ \"{quote}\"")
                lines.append("         ↓")

            lines.append(f"      [Outcome] {chain.outcome.label}")
            for quote in chain.outcome.evidence_quotes[:1]:
                lines.append(f"         └─ \"{quote[:50]}...\"" if len(quote) > 50 else f"         └─ \"{quote}\"")
    else:
        lines.append("\n   (no logic chains yet - more evidence needed)")

    # Merge history (show the latest 3 only)
    if cf.merge_history:
        lines.append("")
        lines.append(f"--- Merge History ({len(cf.merge_history)}) ---")
        for merge in cf.merge_history[-3:]:
            action_icon = "📎" if merge.action == "append_evidence" else "✏️" if merge.action == "update_chain" else "➕"
            lines.append(f"   {action_icon} Turn {merge.turn_id}: {merge.action} -> {merge.reason}")

    lines.append("")
    lines.append("=" * 60)

    result = "\n".join(lines)
    print(result)
    return result
