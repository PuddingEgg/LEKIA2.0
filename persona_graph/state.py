"""
PersonaGraph state definitions.

State structures for the user persona subgraph.
"""

from typing import TypedDict, List, Optional, Literal, ClassVar
from pydantic import BaseModel, Field, field_validator, model_validator
from datetime import datetime

from .config import (
    TRAP_TYPE_ZH_TO_EN,
    COGNITIVE_TRAP_TYPES,
    DISTRESS_LABELS,
    CBT_STAGE_STRATEGIES,
    CBT_STAGE_NAMES_ZH,
)


# ============================================================================
# Clinical marker data structures
# ============================================================================

class ClinicalSnapshot(BaseModel):
    """
    Clinical snapshot.

    Stores the user's current psychological state and is overwritten each analysis run.
    """
    distress_level: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Distress level: 1=calm 2=mild discomfort 3=moderate distress 4=severe distress 5=extreme distress"
    )
    resistance: bool = Field(
        default=False,
        description="Whether resistance is present (avoidance, perfunctory replies, topic shifting)"
    )
    resistance_signals: List[str] = Field(
        default_factory=list,
        description="Concrete evidence for resistance (user quote)"
    )
    dont_know_count: int = Field(
        default=0,
        description="Consecutive 'I don't know' count; >=3 counts as resistance"
    )
    @property
    def distress_label(self) -> str:
        """Get the human-readable distress label."""
        return DISTRESS_LABELS.get(self.distress_level, "unknown")


class AutoThought(BaseModel):
    """
    Automatic thought.

    Negative thought content that appears spontaneously and is central to CBT work.
    The diagnostic readiness flag and the main graph invitation threshold differ.
    """
    content: str = Field(description="Original negative thought wording")
    turn_id: int = Field(description="Dialogue turn where it appeared")
    context: str = Field(default="", description="Context")


class CognitiveTrap(BaseModel):
    """
    Cognitive trap.

    Tracks the user's thinking distortions and supports later intervention.
    """
    trap_type: Literal[
        "catastrophizing",
        "black_white",
        "mind_reading",
        "fortune_telling",
        "emotional_reasoning",
        "should_statements",
        "labeling",
        "magnification",
        "personalization",
        "overgeneralization",
        "other"
    ] = Field(description="Cognitive trap type")
    evidence_quote: str = Field(description="User quote used as evidence")
    turn_id: int = Field(description="Dialogue turn where it appeared")

    @field_validator('trap_type', mode='before')
    @classmethod
    def normalize_trap_type(cls, v: str) -> str:
        """Normalize Chinese trap labels into English trap ids."""
        if v in TRAP_TYPE_ZH_TO_EN:
            return TRAP_TYPE_ZH_TO_EN[v]
        if v not in COGNITIVE_TRAP_TYPES:
            return "other"
        return v

    @property
    def trap_type_zh(self) -> str:
        """Get the Chinese display label for the trap type."""
        from .config import TRAP_TYPE_EN_TO_ZH
        return TRAP_TYPE_EN_TO_ZH.get(self.trap_type, self.trap_type)


class AwarenessLevel(BaseModel):
    """
    Awareness level.

    Measures how well the user understands the thought-emotion link.
    Meeting the threshold triggers education -> intervention readiness.
    """
    understanding_proof: bool = Field(
        default=False,
        description="Evidence that the user can explain the thought-emotion link in their own words"
    )
    self_identification: bool = Field(
        default=False,
        description="Whether the user can actively notice their own negative thoughts"
    )
    insight_signals: List[str] = Field(
        default_factory=list,
        description="Insight-signal quotes, e.g. 'I realized...' or 'I found that...'"
    )


class CognitiveRestructure(BaseModel):
    """
    Cognitive restructuring record.

    A full restructuring sequence: old thought -> counter-evidence -> new thought.
    Completing one restructure triggers intervention -> homework readiness.
    """
    old_thought: str = Field(description="Original negative thought")
    counter_evidence: str = Field(description="Counter-evidence")
    new_thought: str = Field(description="Balanced new thought")
    turn_id: int = Field(description="Dialogue turn where restructuring was completed")


# ============================================================================
# Case formulation structures
# ============================================================================

class ThoughtCluster(BaseModel):
    """
    Thought cluster.

    Compresses raw thought evidence into a concise clinical label.
    """
    clinical_label: str = Field(
        description="Clinical label (<=20 chars), e.g. low efficacy, abandonment fear, catastrophic expectation"
    )
    evidence_quotes: List[str] = Field(
        default_factory=list,
        description="User quotes supporting this label"
    )
    cognitive_trap_type: Optional[str] = Field(
        default=None,
        description="Associated cognitive trap type"
    )
    turn_ids: List[int] = Field(
        default_factory=list,
        description="Turns where the evidence appeared"
    )


class ClusteredThoughts(BaseModel):
    """
    Automatic thoughts grouped by CBT cognitive-triangle dimension.

    Self: beliefs about the self
    Others/World: beliefs about others or the world
    Future: beliefs about what will happen
    """
    self_thoughts: List[ThoughtCluster] = Field(
        default_factory=list,
        description="Clusters about the self, e.g. 'I can't do it', 'I'm a failure'"
    )
    others_world_thoughts: List[ThoughtCluster] = Field(
        default_factory=list,
        description="Clusters about others / world, e.g. 'No one understands me', 'The world is unfair'"
    )
    future_thoughts: List[ThoughtCluster] = Field(
        default_factory=list,
        description="Clusters about the future, e.g. 'It won't get better', 'I'm bound to fail'"
    )

    @property
    def total_clusters(self) -> int:
        """Total number of clusters."""
        return len(self.self_thoughts) + len(self.others_world_thoughts) + len(self.future_thoughts)

    @property
    def total_evidence(self) -> int:
        """Total number of evidence quotes across all clusters."""
        count = 0
        for cluster in self.self_thoughts + self.others_world_thoughts + self.future_thoughts:
            count += len(cluster.evidence_quotes)
        return count


class LogicChainNode(BaseModel):
    """
    Logic-chain node.

    node_type:
    - trigger: background event or condition
    - belief: intermediate belief / distortion
    - outcome: resulting behavior or emotional state
    """
    node_type: Literal["trigger", "belief", "outcome"] = Field(
        description="Node type: trigger / belief / outcome"
    )
    label: str = Field(
        description="Short label (<=20 chars)"
    )
    evidence_quotes: List[str] = Field(
        default_factory=list,
        description="User quotes supporting this node"
    )
    turn_ids: List[int] = Field(
        default_factory=list,
        description="Turns where the evidence appeared"
    )


class CoreLogicChain(BaseModel):
    """
    Core logic chain.

    Structure: [trigger] -> [intermediate beliefs] -> [outcome]
    """
    chain_id: str = Field(
        default="",
        description="Unique chain id"
    )
    chain_theme: str = Field(
        default="",
        description="Theme of the chain, e.g. study problem or relationship problem"
    )
    trigger: LogicChainNode = Field(
        description="Trigger node"
    )
    intermediate_beliefs: List[LogicChainNode] = Field(
        default_factory=list,
        description="Intermediate belief nodes"
    )
    outcome: LogicChainNode = Field(
        description="Outcome node"
    )
    chain_summary: str = Field(
        default="",
        description="One-sentence causal summary"
    )
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Chain confidence (0-1)"
    )
    last_updated_turn: int = Field(
        default=-1,
        description="Last dialogue turn that updated this chain"
    )


class MergeDecision(BaseModel):
    """
    Merge decision record.

    Audit log used for tracing and debugging persona updates.
    """
    turn_id: int = Field(description="Dialogue turn where the decision happened")
    action: Literal["update_narrative", "no_change"] = Field(
        description="Decision action: update_narrative or no_change"
    )
    target_chain_id: Optional[str] = Field(
        default=None,
        description="Reserved compatibility field"
    )
    reason: str = Field(
        description="Short reason for the decision"
    )
    new_evidence: List[str] = Field(
        default_factory=list,
        description="New evidence added in this update"
    )


class NarrativeClaim(BaseModel):
    """
    Factual claim inside the narrative record.

    Claims keep status tracking so later updates do not silently overwrite them:
    - active: currently valid
    - denied: explicitly denied by the user
    - conflict: conflicting information exists
    """
    content: str = Field(description="Claim content: short fact or user stance")
    status: Literal["active", "denied", "conflict"] = Field(
        default="active",
        description="Claim status: active / denied / conflict"
    )
    turn_id: int = Field(default=-1, description="Turn when the claim was created or updated")
    source: Literal["user_stated", "inferred"] = Field(
        default="inferred",
        description="Source: user_stated or inferred"
    )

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


class CaseFormulation(BaseModel):
    """
    Case formulation.

    Core outputs:
    - narrative_profile
    - structured claims

    clustered_thoughts are kept for reference.
    logic_chains are preserved for debugging but are no longer injected into prompts.
    """
    # Thought clusters by Self / Others / Future
    clustered_thoughts: ClusteredThoughts = Field(
        default_factory=ClusteredThoughts,
        description="Automatic thoughts grouped by dimension"
    )

    # Narrative profile used in prompts
    narrative_profile: str = Field(
        default="",
        description="Narrative case record: people, relationships, events, conflict mechanism, user stance"
    )

    # Structured claims
    claims: List[NarrativeClaim] = Field(
        default_factory=list,
        description="Structured factual claims (active / denied / conflict)"
    )

    # Logic chains retained for debugging / traceability
    logic_chains: List[CoreLogicChain] = Field(
        default_factory=list,
        description="Core logic chains kept for debugging, not injected into reply prompts"
    )

    # Merge/update history
    merge_history: List[MergeDecision] = Field(
        default_factory=list,
        description="History of merge/update decisions"
    )

    # Full-synthesis status
    last_synthesis_turn: int = Field(
        default=-1,
        description="Dialogue turn of the last full synthesis"
    )
    synthesis_count: int = Field(
        default=0,
        description="Number of full synthesis runs"
    )

    @property
    def needs_synthesis(self) -> bool:
        """Whether a full synthesis is needed (total evidence >= 5)."""
        return self.clustered_thoughts.total_evidence >= 5

    @property
    def primary_chain(self) -> Optional[CoreLogicChain]:
        """Get the highest-confidence logic chain (for debugging)."""
        if not self.logic_chains:
            return None
        return max(self.logic_chains, key=lambda c: c.confidence)

    @property
    def active_claims(self) -> List[NarrativeClaim]:
        """Get currently active claims."""
        return [c for c in self.claims if c.status == "active"]

    @property
    def denied_claims(self) -> List[NarrativeClaim]:
        """Get claims explicitly denied by the user."""
        return [c for c in self.claims if c.status == "denied"]

    def get_formulation_summary(self) -> str:
        """Get a short case formulation summary."""
        if self.narrative_profile:
            return self.narrative_profile
        if not self.logic_chains:
            return "no narrative profile yet"
        summaries = []
        for chain in self.logic_chains:
            summaries.append(f"[{chain.chain_theme}] {chain.chain_summary}")
        return " | ".join(summaries)


# ============================================================================
# PersonaTree
# ============================================================================

class PersonaTree(BaseModel):
    """
    User persona tree.

    PersonaGraph's core output, containing all clinical markers needed for CBT stage decisions.
    """
    # ---- metadata ----
    user_id: str = Field(default="anonymous")
    session_id: str = Field(default="")
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    last_updated: str = Field(default_factory=lambda: datetime.now().isoformat())

    # ---- session background ----
    problem_type: str = Field(default="", description="Problem type, e.g. job stress or depression")
    emotion_type: str = Field(default="", description="Emotion type, e.g. anxiety or anger")
    situation: str = Field(default="", description="User's situation description")

    # ---- clinical markers ----
    snapshot: ClinicalSnapshot = Field(default_factory=ClinicalSnapshot)
    auto_thoughts: List[AutoThought] = Field(default_factory=list)
    cognitive_traps: List[CognitiveTrap] = Field(default_factory=list)
    awareness: AwarenessLevel = Field(default_factory=AwarenessLevel)
    restructures: List[CognitiveRestructure] = Field(default_factory=list)

    # ---- case formulation ----
    case_formulation: CaseFormulation = Field(
        default_factory=CaseFormulation,
        description="Case formulation: logic chains plus thought clusters"
    )

    # ---- stage-gating properties ----
    @property
    def auto_thought_turn_count(self) -> int:
        """Count distinct user turns that contain automatic thoughts."""
        return len({
            thought.turn_id
            for thought in self.auto_thoughts
            if thought.turn_id is not None
        })

    @property
    def ready_for_education(self) -> bool:
        """Diagnostic flag only. The main graph can invite at two thoughts."""
        return len(self.auto_thoughts) >= 3

    @property
    def ready_for_intervention(self) -> bool:
        """Education -> intervention readiness based on awareness signals."""
        return (
            self.awareness.understanding_proof or
            self.awareness.self_identification or
            len(self.awareness.insight_signals) > 0
        )

    @property
    def ready_for_homework(self) -> bool:
        """Intervention -> homework readiness: at least one cognitive restructure."""
        return len(self.restructures) >= 1

    @property
    def has_resistance(self) -> bool:
        """Whether resistance is present (explicit flag or 3 consecutive 'I don't know')."""
        return self.snapshot.resistance or self.snapshot.dont_know_count >= 3

    def get_stage_summary(self) -> dict:
        """Get a compact summary of stage-relevant signals."""
        return {
            "auto_thoughts_count": len(self.auto_thoughts),
            "auto_thought_turn_count": self.auto_thought_turn_count,
            "ready_for_education": self.ready_for_education,
            "ready_for_intervention": self.ready_for_intervention,
            "ready_for_homework": self.ready_for_homework,
            "has_resistance": self.has_resistance,
            "distress_level": self.snapshot.distress_level
        }


# ============================================================================
# Dialogue message structure
# ============================================================================

class Message(BaseModel):
    """Single dialogue message."""
    speaker: Literal["seeker", "supporter"] = Field(description="Speaker")
    content: str = Field(description="Message content")
    turn_id: int = Field(description="Dialogue turn id")
    strategy: Optional[str] = Field(default=None, description="Optional supporter strategy label")
    feedback: Optional[int] = Field(default=None, description="Optional seeker feedback score (1-5)")


# ============================================================================
# PersonaGraph State - subgraph state
# ============================================================================

class PersonaGraphState(TypedDict):
    """
    PersonaGraph state definition.

    LangGraph subgraph state containing inputs, internal state, and outputs.
    """
    # ---- inputs ----
    messages: List[Message]           # full dialogue history
    current_turn: int                 # current turn

    # ---- internal state ----
    buffer: List[Message]             # analysis buffer (3-turn window)
    last_analysis_turn: int           # last analyzed turn

    # ---- outputs ----
    persona_tree: PersonaTree         # core output: user persona
    analysis_triggered: bool          # whether analysis was triggered this run
    extracted_markers: dict           # extracted markers for debugging
    force_synthesis: bool             # whether to force case formulation synthesis


# ============================================================================
# CBT stage definitions
# ============================================================================

CBT_STAGES = Literal["assessment", "education", "intervention", "homework", "followup"]

class StageHint(BaseModel):
    """CBT stage hint used for display and prompt context."""
    stage: CBT_STAGES = Field(default="assessment")
    stage_name_cn: str = Field(default="Assessment")
    recommended_strategies: List[str] = Field(default_factory=list)

    @classmethod
    def _create(cls, stage: str) -> "StageHint":
        """Create stage metadata from config mappings."""
        return cls(
            stage=stage,
            stage_name_cn=CBT_STAGE_NAMES_ZH.get(stage, stage),
            recommended_strategies=CBT_STAGE_STRATEGIES.get(stage, [])
        )

    @classmethod
    def from_persona_tree(cls, tree: PersonaTree) -> "StageHint":
        """Infer the current CBT stage from PersonaTree signals."""
        # Homework has highest priority.
        if tree.ready_for_homework:
            return cls._create("homework")

        # Intervention
        if tree.ready_for_intervention:
            return cls._create("intervention")

        # Education
        if tree.ready_for_education:
            return cls._create("education")

        # Default: assessment
        return cls._create("assessment")
