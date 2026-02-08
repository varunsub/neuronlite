"""
Optimization Passes for NeuronLite.

This module contains all compiler optimization passes.
"""

from neuronlite.passes.base import (
    Pass,
    PassResult,
    AnalysisPass,
    TransformPass,
    FunctionPass,
    NodePass,
)
from neuronlite.passes.constant_folding import ConstantFoldingPass
from neuronlite.passes.dead_code_elimination import (
    DeadCodeEliminationPass,
    AggressiveDCEPass,
)
from neuronlite.passes.operator_fusion import (
    OperatorFusionPass,
    AttentionFusionPass,
    FusionCandidate,
)
from neuronlite.passes.pass_manager import (
    PassManager,
    PassStatistics,
    PassPipeline,
    create_default_pass_pipeline,
)

__all__ = [
    # Base classes
    "Pass",
    "PassResult",
    "AnalysisPass",
    "TransformPass",
    "FunctionPass",
    "NodePass",
    # Passes
    "ConstantFoldingPass",
    "DeadCodeEliminationPass",
    "AggressiveDCEPass",
    "OperatorFusionPass",
    "AttentionFusionPass",
    "FusionCandidate",
    # Pass management
    "PassManager",
    "PassStatistics",
    "PassPipeline",
    "create_default_pass_pipeline",
]
