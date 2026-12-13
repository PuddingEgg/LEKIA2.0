from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ExpressionPreset:
    key: str
    label: str
    file_name: str


EXPRESSION_PRESETS: dict[str, ExpressionPreset] = {
    "warm": ExpressionPreset(key="warm", label="害羞", file_name="害羞.exp3.json"),
    "curious": ExpressionPreset(key="curious", label="疑惑", file_name="疑惑.exp3.json"),
    "sad_empathy": ExpressionPreset(key="sad_empathy", label="哭哭", file_name="哭哭.exp3.json"),
}
