"""
Constant Folding Pass for NeuronLite.

Evaluates operations with constant inputs at compile time.
"""

from typing import Any, Dict, Optional, Set
import numpy as np

from neuronlite.ir.graph import Graph
from neuronlite.ir.node import Node, OpType
from neuronlite.ir.types import DataType, TensorType
from neuronlite.passes.base import TransformPass, PassResult


class ConstantFoldingPass(TransformPass):
    """
    Fold operations with constant inputs into constant nodes.

    This pass evaluates operations at compile time when all inputs
    are constants, replacing the operation with a single constant node.

    Example:
        const_1 = CONSTANT(2.0)
        const_2 = CONSTANT(3.0)
        add_1 = ADD(const_1, const_2)

        Becomes:
        const_3 = CONSTANT(5.0)  # Folded result
    """

    # Operations that can be folded
    FOLDABLE_OPS: Set[OpType] = {
        # Unary
        OpType.NEG,
        OpType.ABS,
        OpType.SQRT,
        OpType.EXP,
        OpType.LOG,
        OpType.SIN,
        OpType.COS,
        OpType.TANH,
        OpType.SIGMOID,
        OpType.RELU,
        # Binary
        OpType.ADD,
        OpType.SUB,
        OpType.MUL,
        OpType.DIV,
        OpType.POW,
        OpType.MAX,
        OpType.MIN,
        # Reshape
        OpType.RESHAPE,
        OpType.TRANSPOSE,
        # Reductions
        OpType.REDUCE_SUM,
        OpType.REDUCE_MEAN,
        OpType.REDUCE_MAX,
        OpType.REDUCE_MIN,
    }

    def __init__(self):
        super().__init__(name="ConstantFolding")
        self._folded_count = 0

    def transform(self, graph: Graph) -> bool:
        """Apply constant folding to the graph."""
        self._folded_count = 0
        changed = False

        # Process nodes in topological order
        for node in list(graph.nodes_in_topological_order()):
            if not graph.has_node(node.name):
                continue

            if self._can_fold(node, graph):
                if self._fold_node(node, graph):
                    changed = True
                    self._folded_count += 1

        return changed

    def _can_fold(self, node: Node, graph: Graph) -> bool:
        """Check if a node can be constant folded."""
        # Must be a foldable operation
        if node.op not in self.FOLDABLE_OPS:
            return False

        # All inputs must be constants
        for input_name in node.inputs:
            input_node = graph.get_node(input_name)
            if input_node.op != OpType.CONSTANT:
                return False

        return True

    def _fold_node(self, node: Node, graph: Graph) -> bool:
        """Fold a node into a constant."""
        try:
            # Get constant input values
            input_values = []
            for input_name in node.inputs:
                input_node = graph.get_node(input_name)
                value = input_node.attrs.get("value")
                if value is None:
                    return False
                input_values.append(np.asarray(value))

            # Evaluate the operation
            result = self._evaluate_op(node.op, input_values, node.attrs)
            if result is None:
                return False

            # Create a new constant node
            result_shape = tuple(result.shape) if hasattr(result, "shape") else ()
            result_type = TensorType(
                shape=result_shape,
                dtype=node.output_type.dtype if node.output_type else DataType.FLOAT32,
                device="accelerator",
            )

            # Create constant with folded result
            const_node = graph.create_constant(
                result,
                result_shape,
                result_type.dtype,
            )

            # Replace all uses of the original node
            graph.replace_all_uses(node.name, const_node.name)

            # Remove the original node (but keep input constants if they have other users)
            graph.remove_node(node.name)

            return True

        except Exception as e:
            # If evaluation fails, don't fold
            return False

    def _evaluate_op(
        self, op: OpType, inputs: list, attrs: Dict[str, Any]
    ) -> Optional[np.ndarray]:
        """Evaluate an operation with numpy."""
        try:
            if op == OpType.NEG:
                return -inputs[0]
            elif op == OpType.ABS:
                return np.abs(inputs[0])
            elif op == OpType.SQRT:
                return np.sqrt(inputs[0])
            elif op == OpType.EXP:
                return np.exp(inputs[0])
            elif op == OpType.LOG:
                return np.log(inputs[0])
            elif op == OpType.SIN:
                return np.sin(inputs[0])
            elif op == OpType.COS:
                return np.cos(inputs[0])
            elif op == OpType.TANH:
                return np.tanh(inputs[0])
            elif op == OpType.SIGMOID:
                return 1.0 / (1.0 + np.exp(-inputs[0]))
            elif op == OpType.RELU:
                return np.maximum(inputs[0], 0)

            elif op == OpType.ADD:
                return inputs[0] + inputs[1]
            elif op == OpType.SUB:
                return inputs[0] - inputs[1]
            elif op == OpType.MUL:
                return inputs[0] * inputs[1]
            elif op == OpType.DIV:
                return inputs[0] / inputs[1]
            elif op == OpType.POW:
                return np.power(inputs[0], inputs[1])
            elif op == OpType.MAX:
                return np.maximum(inputs[0], inputs[1])
            elif op == OpType.MIN:
                return np.minimum(inputs[0], inputs[1])

            elif op == OpType.RESHAPE:
                shape = attrs.get("shape")
                if shape:
                    return inputs[0].reshape(shape)
            elif op == OpType.TRANSPOSE:
                perm = attrs.get("perm")
                if perm:
                    return np.transpose(inputs[0], perm)
                else:
                    return np.transpose(inputs[0])

            elif op == OpType.REDUCE_SUM:
                axis = attrs.get("axis")
                keepdims = attrs.get("keepdims", False)
                return np.sum(inputs[0], axis=axis, keepdims=keepdims)
            elif op == OpType.REDUCE_MEAN:
                axis = attrs.get("axis")
                keepdims = attrs.get("keepdims", False)
                return np.mean(inputs[0], axis=axis, keepdims=keepdims)
            elif op == OpType.REDUCE_MAX:
                axis = attrs.get("axis")
                keepdims = attrs.get("keepdims", False)
                return np.max(inputs[0], axis=axis, keepdims=keepdims)
            elif op == OpType.REDUCE_MIN:
                axis = attrs.get("axis")
                keepdims = attrs.get("keepdims", False)
                return np.min(inputs[0], axis=axis, keepdims=keepdims)

            return None

        except Exception:
            return None

    def run(self, graph: Graph) -> PassResult:
        """Run the constant folding pass."""
        result = super().run(graph)
        result.stats["nodes_folded"] = self._folded_count
        return result
