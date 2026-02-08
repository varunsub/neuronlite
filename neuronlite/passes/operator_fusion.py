"""
Operator Fusion Pass for NeuronLite.

Fuses multiple operations into single optimized kernels.
"""

from typing import Dict, List, Optional, Set, Tuple
from dataclasses import dataclass

from neuronlite.ir.graph import Graph
from neuronlite.ir.node import Node, OpType, FUSABLE_ELEMENTWISE_OPS
from neuronlite.ir.types import TensorType
from neuronlite.passes.base import TransformPass, PassResult


@dataclass
class FusionCandidate:
    """Represents a group of nodes that can be fused together."""

    nodes: List[str]
    fusion_type: str  # "elementwise", "matmul_bias", "matmul_activation", etc.
    estimated_speedup: float = 1.0


class OperatorFusionPass(TransformPass):
    """
    Fuse compatible operations into single optimized operations.

    Supported fusion patterns:
    1. Elementwise chains: ADD -> RELU -> MUL -> ADD
    2. MatMul + Bias: MATMUL -> ADD (where ADD is bias)
    3. MatMul + Activation: MATMUL -> RELU/GELU/etc.
    4. LayerNorm patterns: normalization fusions

    Fusion reduces memory traffic by keeping intermediate results
    in registers/cache rather than writing to memory.
    """

    def __init__(self, enable_elementwise: bool = True, enable_matmul: bool = True):
        super().__init__(name="OperatorFusion", max_iterations=3)
        self.enable_elementwise = enable_elementwise
        self.enable_matmul = enable_matmul
        self._fusion_count = 0

    def transform(self, graph: Graph) -> bool:
        """Apply operator fusion to the graph."""
        self._fusion_count = 0
        changed = False

        # Find fusion candidates
        candidates = self._find_fusion_candidates(graph)

        # Apply fusions (sorted by estimated benefit)
        candidates.sort(key=lambda c: -c.estimated_speedup)

        for candidate in candidates:
            # Check if candidate is still valid (nodes might have been modified)
            if self._is_valid_candidate(candidate, graph):
                if self._apply_fusion(candidate, graph):
                    changed = True
                    self._fusion_count += 1

        return changed

    def _find_fusion_candidates(self, graph: Graph) -> List[FusionCandidate]:
        """Find all fusion opportunities in the graph."""
        candidates = []

        if self.enable_elementwise:
            candidates.extend(self._find_elementwise_chains(graph))

        if self.enable_matmul:
            candidates.extend(self._find_matmul_fusions(graph))

        return candidates

    def _find_elementwise_chains(self, graph: Graph) -> List[FusionCandidate]:
        """
        Find chains of elementwise operations that can be fused.

        A chain is a sequence of elementwise ops where each op has
        exactly one user (the next op in the chain).
        """
        candidates = []
        visited: Set[str] = set()

        for node in graph.nodes_in_topological_order():
            if node.name in visited:
                continue

            if node.op not in FUSABLE_ELEMENTWISE_OPS:
                continue

            # Try to build a chain starting from this node
            chain = self._build_elementwise_chain(node, graph, visited)

            if len(chain) >= 2:  # Need at least 2 ops to fuse
                speedup = self._estimate_elementwise_speedup(chain, graph)
                candidates.append(
                    FusionCandidate(
                        nodes=chain,
                        fusion_type="elementwise",
                        estimated_speedup=speedup,
                    )
                )
                visited.update(chain)

        return candidates

    def _build_elementwise_chain(
        self, start: Node, graph: Graph, visited: Set[str]
    ) -> List[str]:
        """Build a chain of fusable elementwise operations."""
        chain = [start.name]
        current = start

        while True:
            # Check if current node has exactly one user
            if current.num_users != 1:
                break

            # Get the single user
            user_name = current._users[0]
            if user_name in visited:
                break

            user = graph.get_node(user_name)

            # Check if user is also elementwise and fusable
            if user.op not in FUSABLE_ELEMENTWISE_OPS:
                break

            # Check if user only depends on current (or constants)
            can_fuse = True
            for input_name in user.inputs:
                if input_name == current.name:
                    continue
                input_node = graph.get_node(input_name)
                if input_node.op not in {OpType.CONSTANT, OpType.PLACEHOLDER}:
                    # User has other non-trivial inputs
                    # We can still fuse if it's binary elementwise
                    pass

            if can_fuse:
                chain.append(user_name)
                current = user
            else:
                break

        return chain

    def _find_matmul_fusions(self, graph: Graph) -> List[FusionCandidate]:
        """Find MatMul operations that can be fused with bias/activation."""
        candidates = []

        for node in graph.nodes():
            if node.op != OpType.MATMUL:
                continue

            # Check for MatMul -> Bias pattern
            if node.num_users == 1:
                user_name = node._users[0]
                user = graph.get_node(user_name)

                # MatMul + Bias (ADD where one input is a constant/small tensor)
                if user.op == OpType.ADD:
                    # Check if one input is bias-like
                    for input_name in user.inputs:
                        if input_name == node.name:
                            continue
                        input_node = graph.get_node(input_name)
                        if self._is_bias_like(input_node):
                            candidates.append(
                                FusionCandidate(
                                    nodes=[node.name, user_name],
                                    fusion_type="matmul_bias",
                                    estimated_speedup=1.3,
                                )
                            )

                            # Check for MatMul + Bias + Activation
                            if user.num_users == 1:
                                act_name = user._users[0]
                                act = graph.get_node(act_name)
                                if act.op in {
                                    OpType.RELU,
                                    OpType.GELU,
                                    OpType.SILU,
                                    OpType.TANH,
                                    OpType.SIGMOID,
                                }:
                                    candidates.append(
                                        FusionCandidate(
                                            nodes=[node.name, user_name, act_name],
                                            fusion_type="matmul_bias_activation",
                                            estimated_speedup=1.5,
                                        )
                                    )
                            break

                # MatMul + Activation (no bias)
                elif user.op in {
                    OpType.RELU,
                    OpType.GELU,
                    OpType.SILU,
                    OpType.TANH,
                    OpType.SIGMOID,
                }:
                    candidates.append(
                        FusionCandidate(
                            nodes=[node.name, user_name],
                            fusion_type="matmul_activation",
                            estimated_speedup=1.2,
                        )
                    )

        return candidates

    def _is_bias_like(self, node: Node) -> bool:
        """Check if a node looks like a bias tensor (1D, broadcastable)."""
        if node.op == OpType.CONSTANT:
            return True

        if node.output_type is None:
            return False

        # 1D tensors are typically bias
        if len(node.output_type.shape) == 1:
            return True

        return False

    def _estimate_elementwise_speedup(self, chain: List[str], graph: Graph) -> float:
        """
        Estimate speedup from fusing an elementwise chain.

        Longer chains generally give better speedup due to reduced
        memory traffic.
        """
        base_speedup = 1.0 + 0.2 * (len(chain) - 1)  # 20% per additional fused op
        return min(base_speedup, 3.0)  # Cap at 3x

    def _is_valid_candidate(self, candidate: FusionCandidate, graph: Graph) -> bool:
        """Check if a fusion candidate is still valid."""
        for node_name in candidate.nodes:
            if not graph.has_node(node_name):
                return False
        return True

    def _apply_fusion(self, candidate: FusionCandidate, graph: Graph) -> bool:
        """Apply a fusion by replacing nodes with a fused operation."""
        if candidate.fusion_type == "elementwise":
            return self._apply_elementwise_fusion(candidate, graph)
        elif candidate.fusion_type in ("matmul_bias", "matmul_activation", "matmul_bias_activation"):
            return self._apply_matmul_fusion(candidate, graph)
        return False

    def _apply_elementwise_fusion(
        self, candidate: FusionCandidate, graph: Graph
    ) -> bool:
        """Fuse a chain of elementwise operations."""
        if len(candidate.nodes) < 2:
            return False

        # Get the nodes in the chain
        nodes = [graph.get_node(name) for name in candidate.nodes]
        first_node = nodes[0]
        last_node = nodes[-1]

        # Collect all inputs that come from outside the chain
        external_inputs = []
        chain_set = set(candidate.nodes)

        for node in nodes:
            for input_name in node.inputs:
                if input_name not in chain_set:
                    if input_name not in [i for i, _ in external_inputs]:
                        input_node = graph.get_node(input_name)
                        external_inputs.append((input_name, input_node))

        # Build the fused operation descriptor
        fused_ops = [(node.op, node.attrs) for node in nodes]

        # Create the fused node
        input_nodes = [graph.get_node(name) for name, _ in external_inputs]
        fused_node = graph.create_op(
            OpType.FUSED_OP,
            input_nodes,
            attrs={
                "fused_ops": fused_ops,
                "fusion_type": "elementwise_chain",
                "original_nodes": candidate.nodes,
            },
            name=f"fused_{first_node.name}",
            output_type=last_node.output_type,
        )

        # Replace uses of the last node with the fused node
        graph.replace_all_uses(last_node.name, fused_node.name)

        # Remove the original nodes (in reverse order to handle dependencies)
        for node_name in reversed(candidate.nodes):
            if graph.has_node(node_name):
                # Only remove if all users have been updated
                node = graph.get_node(node_name)
                if node.num_users == 0 or all(
                    u in chain_set for u in node._users
                ):
                    graph.remove_node(node_name)

        return True

    def _apply_matmul_fusion(self, candidate: FusionCandidate, graph: Graph) -> bool:
        """Fuse MatMul with bias and/or activation."""
        nodes = [graph.get_node(name) for name in candidate.nodes]
        matmul_node = nodes[0]
        last_node = nodes[-1]

        # Collect inputs
        input_nodes = [graph.get_node(name) for name in matmul_node.inputs]

        # Build attrs
        attrs = dict(matmul_node.attrs)
        attrs["fusion_type"] = candidate.fusion_type

        # Add bias if present
        if "bias" in candidate.fusion_type:
            bias_node = nodes[1]  # ADD node
            for input_name in bias_node.inputs:
                if input_name != matmul_node.name:
                    bias_input = graph.get_node(input_name)
                    input_nodes.append(bias_input)
                    attrs["has_bias"] = True
                    break

        # Add activation if present
        if "activation" in candidate.fusion_type:
            act_node = nodes[-1]
            attrs["activation"] = act_node.op.name

        # Create fused node
        fused_node = graph.create_op(
            OpType.FUSED_OP,
            input_nodes,
            attrs=attrs,
            name=f"fused_{matmul_node.name}",
            output_type=last_node.output_type,
        )

        # Replace uses and remove old nodes
        graph.replace_all_uses(last_node.name, fused_node.name)

        for node_name in reversed(candidate.nodes):
            if graph.has_node(node_name):
                node = graph.get_node(node_name)
                if node.num_users == 0:
                    graph.remove_node(node_name)

        return True

    def run(self, graph: Graph) -> PassResult:
        """Run the operator fusion pass."""
        result = super().run(graph)
        result.stats["fusions_applied"] = self._fusion_count
        return result


class AttentionFusionPass(TransformPass):
    """
    Fuse attention patterns into optimized attention operations.

    Recognizes patterns like:
    Q @ K.T -> scale -> softmax -> @ V

    And replaces with a single fused attention operation that can
    use optimized implementations (Flash Attention, etc.)
    """

    def __init__(self):
        super().__init__(name="AttentionFusion", max_iterations=1)

    def transform(self, graph: Graph) -> bool:
        """Find and fuse attention patterns."""
        # This is a simplified implementation
        # Real attention fusion would need more sophisticated pattern matching
        changed = False

        for node in list(graph.nodes()):
            if node.op == OpType.SOFTMAX:
                # Look for Q @ K.T -> softmax -> @ V pattern
                if self._is_attention_pattern(node, graph):
                    if self._fuse_attention(node, graph):
                        changed = True

        return changed

    def _is_attention_pattern(self, softmax_node: Node, graph: Graph) -> bool:
        """Check if this softmax is part of an attention pattern."""
        # Check input is matmul (Q @ K.T)
        if len(softmax_node.inputs) != 1:
            return False

        input_node = graph.get_node(softmax_node.inputs[0])
        if input_node.op != OpType.MATMUL:
            return False

        # Check output goes to another matmul (@ V)
        if softmax_node.num_users != 1:
            return False

        user_name = softmax_node._users[0]
        user = graph.get_node(user_name)
        if user.op != OpType.MATMUL:
            return False

        return True

    def _fuse_attention(self, softmax_node: Node, graph: Graph) -> bool:
        """Fuse attention pattern into single op."""
        # Get the nodes
        qk_matmul = graph.get_node(softmax_node.inputs[0])
        attn_v_matmul = graph.get_node(softmax_node._users[0])

        # Get Q, K, V
        q_name = qk_matmul.inputs[0]
        k_name = qk_matmul.inputs[1]
        v_name = None
        for inp in attn_v_matmul.inputs:
            if inp != softmax_node.name:
                v_name = inp
                break

        if v_name is None:
            return False

        # Create fused attention node
        input_nodes = [
            graph.get_node(q_name),
            graph.get_node(k_name),
            graph.get_node(v_name),
        ]

        fused = graph.create_op(
            OpType.ATTENTION,
            input_nodes,
            attrs={
                "scale": qk_matmul.attrs.get("scale", None),
                "causal": False,  # Would need more analysis
            },
            name=f"attention_{qk_matmul.name}",
            output_type=attn_v_matmul.output_type,
        )

        # Replace uses
        graph.replace_all_uses(attn_v_matmul.name, fused.name)

        # Remove old nodes
        for node_name in [attn_v_matmul.name, softmax_node.name, qk_matmul.name]:
            if graph.has_node(node_name):
                node = graph.get_node(node_name)
                if node.num_users == 0:
                    graph.remove_node(node_name)

        return True
