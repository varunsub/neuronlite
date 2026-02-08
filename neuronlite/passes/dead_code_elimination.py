"""
Dead Code Elimination (DCE) Pass for NeuronLite.

Removes nodes whose outputs are never used.
"""

from typing import Set

from neuronlite.ir.graph import Graph
from neuronlite.ir.node import Node, OpType
from neuronlite.passes.base import TransformPass, PassResult


class DeadCodeEliminationPass(TransformPass):
    """
    Remove nodes that don't contribute to any output.

    A node is "dead" if:
    1. It has no users (no other node uses its output), AND
    2. It is not an output node or has side effects

    This pass performs a backward reachability analysis from outputs
    and removes all unreachable nodes.

    Example:
        input_1 = PLACEHOLDER()
        dead_1 = MUL(input_1, 2)  # Result never used
        result_1 = ADD(input_1, 1)
        output_1 = OUTPUT(result_1)

        After DCE:
        input_1 = PLACEHOLDER()
        result_1 = ADD(input_1, 1)
        output_1 = OUTPUT(result_1)
        # dead_1 is removed
    """

    def __init__(self):
        super().__init__(name="DeadCodeElimination", max_iterations=1)
        self._removed_count = 0

    def transform(self, graph: Graph) -> bool:
        """Remove dead code from the graph."""
        self._removed_count = 0

        # Find all live nodes (reachable from outputs)
        live_nodes = self._find_live_nodes(graph)

        # Find dead nodes (not live and can be removed)
        dead_nodes = []
        for node in graph.nodes():
            if node.name not in live_nodes and self._can_remove(node):
                dead_nodes.append(node.name)

        # Remove dead nodes
        for node_name in dead_nodes:
            if graph.has_node(node_name):
                graph.remove_node(node_name)
                self._removed_count += 1

        return len(dead_nodes) > 0

    def _find_live_nodes(self, graph: Graph) -> Set[str]:
        """
        Find all nodes that are reachable from outputs.

        Uses backward traversal from output nodes.
        """
        live: Set[str] = set()
        worklist = []

        # Start from output nodes
        for output_node in graph.outputs:
            worklist.append(output_node.name)

        # Backward traversal
        while worklist:
            node_name = worklist.pop()
            if node_name in live:
                continue

            live.add(node_name)

            # Add all inputs to worklist
            if graph.has_node(node_name):
                node = graph.get_node(node_name)
                for input_name in node.inputs:
                    if input_name not in live:
                        worklist.append(input_name)

        return live

    def _can_remove(self, node: Node) -> bool:
        """
        Check if a node can be safely removed.

        Some nodes have side effects and should not be removed
        even if they appear dead.
        """
        # Don't remove input placeholders (they're entry points)
        if node.op == OpType.PLACEHOLDER:
            return False

        # Don't remove output nodes
        if node.op == OpType.OUTPUT:
            return False

        # Most operations are pure and can be removed
        return True

    def run(self, graph: Graph) -> PassResult:
        """Run the dead code elimination pass."""
        result = super().run(graph)
        result.stats["nodes_removed"] = self._removed_count
        return result


class AggressiveDCEPass(DeadCodeEliminationPass):
    """
    More aggressive dead code elimination.

    Also removes:
    - Unused constants
    - Chains of operations leading to dead nodes
    """

    def __init__(self):
        super().__init__()
        self.name = "AggressiveDCE"
        self.max_iterations = 10  # May need multiple passes

    def transform(self, graph: Graph) -> bool:
        """Apply aggressive DCE."""
        changed = False

        # First, run standard DCE
        if super().transform(graph):
            changed = True

        # Then, remove unused constants
        removed_consts = self._remove_unused_constants(graph)
        if removed_consts > 0:
            changed = True
            self._removed_count += removed_consts

        return changed

    def _remove_unused_constants(self, graph: Graph) -> int:
        """Remove constant nodes with no users."""
        to_remove = []

        for node in graph.nodes():
            if node.op == OpType.CONSTANT and node.num_users == 0:
                to_remove.append(node.name)

        for name in to_remove:
            if graph.has_node(name):
                graph.remove_node(name)

        return len(to_remove)
