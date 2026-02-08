"""
Pass Manager for NeuronLite.

Orchestrates the execution of optimization passes on IR graphs.
"""

from typing import Dict, List, Optional, Callable
from dataclasses import dataclass, field
import time

from neuronlite.ir.graph import Graph
from neuronlite.passes.base import Pass, PassResult


@dataclass
class PassStatistics:
    """Statistics from running a pass pipeline."""

    total_time: float = 0.0
    pass_results: Dict[str, PassResult] = field(default_factory=dict)
    total_changes: int = 0

    def summary(self) -> str:
        """Return a human-readable summary."""
        lines = [f"Pass Pipeline Statistics (total: {self.total_time:.4f}s)"]
        lines.append("-" * 50)

        for name, result in self.pass_results.items():
            status = "✓" if result.changed else "○"
            lines.append(f"  {status} {name}: {result.execution_time:.4f}s")
            if result.stats:
                for key, value in result.stats.items():
                    lines.append(f"      {key}: {value}")

        lines.append("-" * 50)
        lines.append(f"Total changes: {self.total_changes}")
        return "\n".join(lines)


class PassManager:
    """
    Manages and executes optimization passes on IR graphs.

    Features:
    - Pass registration and ordering
    - Pass dependencies
    - Statistics collection
    - Validation between passes
    - Optimization levels
    """

    def __init__(self, validate_after_each: bool = False, verbose: bool = False):
        """
        Initialize the pass manager.

        Args:
            validate_after_each: Validate graph after each pass
            verbose: Print progress information
        """
        self._passes: List[Pass] = []
        self._pass_map: Dict[str, Pass] = {}
        self.validate_after_each = validate_after_each
        self.verbose = verbose

    def add_pass(self, pass_instance: Pass) -> "PassManager":
        """
        Add a pass to the pipeline.

        Args:
            pass_instance: The pass to add

        Returns:
            self for method chaining
        """
        self._passes.append(pass_instance)
        self._pass_map[pass_instance.name] = pass_instance
        return self

    def add_passes(self, passes: List[Pass]) -> "PassManager":
        """Add multiple passes to the pipeline."""
        for p in passes:
            self.add_pass(p)
        return self

    def remove_pass(self, name: str) -> "PassManager":
        """Remove a pass by name."""
        if name in self._pass_map:
            pass_to_remove = self._pass_map[name]
            self._passes.remove(pass_to_remove)
            del self._pass_map[name]
        return self

    def clear(self) -> "PassManager":
        """Remove all passes."""
        self._passes.clear()
        self._pass_map.clear()
        return self

    def run(self, graph: Graph) -> PassStatistics:
        """
        Run all registered passes on the graph.

        Args:
            graph: The IR graph to optimize (modified in place)

        Returns:
            Statistics from the pass execution
        """
        stats = PassStatistics()
        start_time = time.time()

        if self.verbose:
            print(f"Running {len(self._passes)} passes on graph '{graph.name}'")
            print(f"Initial nodes: {graph.num_nodes}")

        for pass_instance in self._passes:
            if self.verbose:
                print(f"  Running {pass_instance.name}...", end=" ")

            # Run the pass
            result = pass_instance(graph)
            stats.pass_results[pass_instance.name] = result

            if result.changed:
                stats.total_changes += result.num_changes

            if self.verbose:
                status = "changed" if result.changed else "unchanged"
                print(f"{status} ({result.execution_time:.4f}s)")

            # Validate after pass if enabled
            if self.validate_after_each:
                errors = graph.validate()
                if errors:
                    raise RuntimeError(
                        f"Graph validation failed after {pass_instance.name}: {errors}"
                    )

        stats.total_time = time.time() - start_time

        if self.verbose:
            print(f"Final nodes: {graph.num_nodes}")
            print(f"Total time: {stats.total_time:.4f}s")

        return stats

    def __len__(self) -> int:
        return len(self._passes)

    def __iter__(self):
        return iter(self._passes)


def create_default_pass_pipeline(optimization_level: int = 2) -> PassManager:
    """
    Create a default optimization pass pipeline.

    Args:
        optimization_level:
            0: No optimizations
            1: Basic optimizations (constant folding, DCE)
            2: Full optimizations (+ operator fusion)
            3: Aggressive optimizations (+ attention fusion)

    Returns:
        Configured PassManager
    """
    from neuronlite.passes.constant_folding import ConstantFoldingPass
    from neuronlite.passes.dead_code_elimination import (
        DeadCodeEliminationPass,
        AggressiveDCEPass,
    )
    from neuronlite.passes.operator_fusion import OperatorFusionPass, AttentionFusionPass

    pm = PassManager()

    if optimization_level == 0:
        return pm

    # Level 1: Basic optimizations
    pm.add_pass(ConstantFoldingPass())
    pm.add_pass(DeadCodeEliminationPass())

    if optimization_level == 1:
        return pm

    # Level 2: Add operator fusion
    pm.add_pass(OperatorFusionPass())
    pm.add_pass(DeadCodeEliminationPass())  # Clean up after fusion
    pm.add_pass(ConstantFoldingPass())  # Fold any new constants

    if optimization_level == 2:
        return pm

    # Level 3: Aggressive optimizations
    pm.add_pass(AttentionFusionPass())
    pm.add_pass(AggressiveDCEPass())

    return pm


class PassPipeline:
    """
    A reusable, named pass pipeline configuration.

    Useful for defining standard optimization configurations.
    """

    def __init__(self, name: str, passes: Optional[List[Pass]] = None):
        self.name = name
        self.passes = passes or []

    def add(self, pass_instance: Pass) -> "PassPipeline":
        """Add a pass to this pipeline."""
        self.passes.append(pass_instance)
        return self

    def create_manager(
        self, validate: bool = False, verbose: bool = False
    ) -> PassManager:
        """Create a PassManager configured with this pipeline."""
        pm = PassManager(validate_after_each=validate, verbose=verbose)
        pm.add_passes(self.passes)
        return pm


# Pre-defined pipelines
PIPELINE_MINIMAL = PassPipeline("minimal")
PIPELINE_DEFAULT = PassPipeline("default")
PIPELINE_AGGRESSIVE = PassPipeline("aggressive")


def _init_pipelines():
    """Initialize the pre-defined pipelines."""
    from neuronlite.passes.constant_folding import ConstantFoldingPass
    from neuronlite.passes.dead_code_elimination import (
        DeadCodeEliminationPass,
        AggressiveDCEPass,
    )
    from neuronlite.passes.operator_fusion import OperatorFusionPass, AttentionFusionPass

    PIPELINE_MINIMAL.add(ConstantFoldingPass()).add(DeadCodeEliminationPass())

    PIPELINE_DEFAULT.add(ConstantFoldingPass()).add(DeadCodeEliminationPass()).add(
        OperatorFusionPass()
    ).add(DeadCodeEliminationPass())

    PIPELINE_AGGRESSIVE.add(ConstantFoldingPass()).add(DeadCodeEliminationPass()).add(
        OperatorFusionPass()
    ).add(AttentionFusionPass()).add(AggressiveDCEPass())
