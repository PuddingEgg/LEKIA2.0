"""
PersonaGraph - user persona subgraph.

A LangGraph-based CBT clinical marker extraction system.

Core features:
- Trigger deeper analysis every 3 turns
- Extract 4 classes of clinical markers: snapshot, automatic thoughts, cognitive traps, awareness
- Update PersonaTree dynamically to support CBT stage transitions

Example:
```python
from persona_graph import (
    persona_graph,
    process_conversation,
    print_persona_tree,
    Message
)

messages = [
    Message(speaker="supporter", content="Hi, how have you been lately?", turn_id=0),
    Message(speaker="seeker", content="I've been anxious and work has been overwhelming.", turn_id=1),
]

result = process_conversation(
    persona_graph,
    messages,
    problem_type="job stress",
    emotion_type="anxiety",
    situation="Work stress is causing anxiety"
)
print_persona_tree(result["persona_tree"])
```

Modules:
- state.py: state definitions (PersonaTree, Message, PersonaGraphState)
- prompts.py: LLM prompt templates
- nodes.py: graph node implementations
- graph.py: LangGraph construction
- utils.py: formatting and inspection helpers
"""

# Core state classes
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
    CaseFormulation,
    NarrativeClaim,
)
from .routing import (
    StageDecision,
    decide_stage,
)

# Graph construction
from .graph import (
    create_persona_graph,
    create_initial_state,
    process_message,
    process_conversation,
    persona_graph  # default instance
)

# Utility functions
from .utils import (
    print_persona_tree,
    print_case_formulation,
)

# Prompt-related exports
from .prompts import (
    build_extraction_prompt,
    build_synthesis_prompt,
    build_merge_decision_prompt,
    ExtractedMarkers,
    # Case formulation schemas
    SynthesizedThoughtCluster,
    SynthesizedClaim,
    SynthesisResult,
    MergeDecisionResult
)

# Configuration
from .config import (
    ANALYSIS_BUFFER_THRESHOLD,
    SYNTHESIS_THRESHOLD,
    COGNITIVE_TRAP_TYPES,
    DEFAULT_MODEL,
)

__all__ = [
    # State
    "PersonaGraphState",
    "PersonaTree",
    "Message",
    "ClinicalSnapshot",
    "AutoThought",
    "CognitiveTrap",
    "AwarenessLevel",
    "CognitiveRestructure",
    "StageHint",
    # Case formulation models
    "ThoughtCluster",
    "ClusteredThoughts",
    "LogicChainNode",
    "CoreLogicChain",
    "MergeDecision",
    "CaseFormulation",
    "StageDecision",
    "decide_stage",

    # Graph
    "create_persona_graph",
    "create_initial_state",
    "process_message",
    "process_conversation",
    "persona_graph",

    # Utils
    "print_persona_tree",
    "print_case_formulation",

    # Prompts
    "build_extraction_prompt",
    "build_synthesis_prompt",
    "build_merge_decision_prompt",
    "ExtractedMarkers",
    "SynthesizedThoughtCluster",
    "SynthesizedClaim",
    "NarrativeClaim",
    "SynthesisResult",
    "MergeDecisionResult"
]

__version__ = "0.1.0"
