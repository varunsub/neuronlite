"""
Base classes for compiler optimization passes.

Defines the interface that all optimization passes must implement.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
from dataclasses import dataclass, field
import time

from neuronlite.ir.graph import Graph


@dataclass
class PassResult:
    """Result of running an optimization pass."""

    # Whether the pass made any changes
    changed: bool = False
    # Number of modifications made
    num_changes: int = 0
    # Execution time in seconds
    execution_time: float = 0.0
    # Additional statistics
    stats: Dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        status = "modified" if self.changed else "unchanged"
        return f"PassResult({status}, changes={self.num_changes}, time={self.execution_time:.4f}s)"


class Pass(ABC):
    """
    Base class for all optimization passes.

    A pass transforms an IR graph, potentially optimizing it.
    Passes should be idempotent when possible.
    """

    def __init__(self, name: Optional[str] = None):
        """
        Initialize the pass.

        Args:
            name: Optional name for the pass. Defaults to class name.
        """
        self.name = name or self.__class__.__name__

    @abstractmethod
    def run(self, graph: Graph) -> PassResult:
        """
        Run the optimization pass on a graph.

        Args:
            graph: The IR graph to optimize (modified in place)

        Returns:
            PassResult indicating whether changes were made
        """
        pass

    def __call__(self, graph: Graph) -> PassResult:
        """Allow passes to be called directly."""
        start_time = time.time()
        result = self.run(graph)
        result.execution_time = time.time() - start_time
        return result

    def __str__(self) -> str:
        return f"Pass({self.name})"

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}')"


class AnalysisPass(Pass):
    """
    Base class for analysis passes that don't modify the graph.

    Analysis passes compute information about the graph that can be
    used by subsequent transformation passes.
    """

    @abstractmethod
    def analyze(self, graph: Graph) -> Dict[str, Any]:
        """
        Analyze the graph and return computed information.

        Args:
            graph: The IR graph to analyze

        Returns:
            Dictionary containing analysis results
        """
        pass

    def run(self, graph: Graph) -> PassResult:
        """Run analysis and store results in graph metadata."""
        analysis_result = self.analyze(graph)
        graph._metadata[self.name] = analysis_result
        return PassResult(
            changed=False,
            num_changes=0,
            stats={"analysis_keys": list(analysis_result.keys())},
        )


class TransformPass(Pass):
    """
    Base class for transformation passes that modify the graph.

    Transformation passes should implement the `transform` method
    to make modifications to the graph.
    """

    def __init__(self, name: Optional[str] = None, max_iterations: int = 10):
        """
        Initialize the transform pass.

        Args:
            name: Pass name
            max_iterations: Maximum iterations for iterative passes
        """
        super().__init__(name)
        self.max_iterations = max_iterations

    @abstractmethod
    def transform(self, graph: Graph) -> bool:
        """
        Apply transformations to the graph.

        Args:
            graph: The IR graph to transform (modified in place)

        Returns:
            True if any changes were made, False otherwise
        """
        pass

    def run(self, graph: Graph) -> PassResult:
        """Run the transformation pass, potentially multiple iterations."""
        total_changes = 0
        iterations = 0

        while iterations < self.max_iterations:
            changed = self.transform(graph)
            iterations += 1

            if changed:
                total_changes += 1
            else:
                break

        return PassResult(
            changed=total_changes > 0,
            num_changes=total_changes,
            stats={"iterations": iterations},
        )


class FunctionPass(TransformPass):
    """
    Pass that operates on each function/subgraph independently.

    Useful for passes that don't need inter-procedural analysis.
    """

    @abstractmethod
    def run_on_function(self, graph: Graph) -> bool:
        """
        Transform a single function.

        Args:
            graph: A function graph to transform

        Returns:
            True if changes were made
        """
        pass

    def transform(self, graph: Graph) -> bool:
        """Transform the main graph (and any subgraphs)."""
        return self.run_on_function(graph)


class NodePass(TransformPass):
    """
    Pass that visits each node in the graph.

    Convenient for simple per-node transformations.
    """

    @abstractmethod
    def visit_node(self, node: "Node", graph: Graph) -> bool:
        """
        Visit and potentially transform a single node.

        Args:
            node: The node to visit
            graph: The parent graph

        Returns:
            True if the node was modified
        """
        pass

    def transform(self, graph: Graph) -> bool:
        """Visit all nodes in topological order."""
        from neuronlite.ir.node import Node

        changed = False
        # Work on a copy of node list since we may modify during iteration
        nodes = list(graph.nodes_in_topological_order())

        for node in nodes:
            if graph.has_node(node.name):  # Node might have been removed
                if self.visit_node(node, graph):
                    changed = True

        return changed
