"""
PersonaGraph configuration.

Centralized constants, thresholds, and mapping tables.
"""

from typing import Dict

# ============================================================================
# Analysis thresholds
# ============================================================================

ANALYSIS_BUFFER_THRESHOLD = 3         # Minimum seeker messages required to trigger analysis
SYNTHESIS_THRESHOLD = 2               # Automatic-thought threshold for first narrative synthesis
INCREMENTAL_SYNTHESIS_THRESHOLD = 3   # New-evidence threshold for incremental synthesis
DISTRESS_DEFAULT_FOR_ROUTING = 3      # Default routing distress before user self-rating is integrated

# ============================================================================
# Cognitive trap mappings (Chinese -> English)
# ============================================================================

COGNITIVE_TRAP_TYPES = [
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
    "other",
]

TRAP_TYPE_ZH_TO_EN: Dict[str, str] = {
    "灾难化": "catastrophizing",
    "非黑即白": "black_white",
    "读心术": "mind_reading",
    "预言未来": "fortune_telling",
    "情绪推理": "emotional_reasoning",
    "应该化": "should_statements",
    "贴标签": "labeling",
    "放大缩小": "magnification",
    "个人化": "personalization",
    "过度概括": "overgeneralization",
}

TRAP_TYPE_EN_TO_ZH: Dict[str, str] = {v: k for k, v in TRAP_TYPE_ZH_TO_EN.items()}

# ============================================================================
# CBT stage metadata
# ============================================================================

CBT_STAGE_STRATEGIES = {
    "assessment": ["Questions", "Reflection of feelings"],
    "education": ["Information", "Self-disclosure"],
    "intervention": ["Providing Suggestions", "Affirmation and Reassurance"],
    "homework": ["Providing Suggestions", "Questions"],
}

CBT_STAGE_NAMES_ZH = {
    "assessment": "Assessment",
    "education": "Education",
    "intervention": "Intervention",
    "homework": "Homework",
    "followup": "Follow-up",
}

# ============================================================================
# Distress labels
# ============================================================================

DISTRESS_LABELS = {
    1: "calm",
    2: "mild discomfort",
    3: "moderate distress",
    4: "severe distress",
    5: "extreme distress",
}

# ============================================================================
# LLM configuration
# ============================================================================

# LLM Configuration
DEFAULT_MODEL = "deepseek-chat"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
EXTRACTION_TEMPERATURE = 0.1    # Lower temperature for extraction tasks
SYNTHESIS_TEMPERATURE = 0.2     # Slightly higher temperature for synthesis tasks
