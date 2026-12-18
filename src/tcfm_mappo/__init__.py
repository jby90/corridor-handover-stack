"""Task-conditioned formation morphing environments and models."""

from __future__ import annotations

from typing import Any

__all__ = ["Scenario", "SetAttentionConfig"]


def __getattr__(name: str) -> Any:
    """Keep lightweight reference utilities usable without the RL stack."""
    if name == "Scenario":
        from .scenario import Scenario

        return Scenario
    if name == "SetAttentionConfig":
        from .set_attention import SetAttentionConfig

        return SetAttentionConfig
    raise AttributeError(name)
