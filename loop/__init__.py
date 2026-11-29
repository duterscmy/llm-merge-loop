"""Utilities for evaluating parameter-shared layer looping."""

from .execution_plan import (
    build_merge_aware_plan,
    build_random_control_plan,
    build_uniform_control_plan,
    final_merge_mapping,
)
from .adapters import LoopAdapters, adapter_layers
from .runtime import temporary_execution_plan

__all__ = [
    "LoopAdapters",
    "adapter_layers",
    "build_merge_aware_plan",
    "build_random_control_plan",
    "build_uniform_control_plan",
    "final_merge_mapping",
    "temporary_execution_plan",
]
