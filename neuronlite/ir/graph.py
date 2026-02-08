"""
Graph-based Intermediate Representation for NeuronLite.

The Graph class is the central data structure for representing
neural network computations in a form suitable for optimization
and code generation.
"""

from collections import OrderedDict
from typing import Any, Callable, Dict, Iterator, List, Optional, Set, Tuple
import copy

from neuronlite.ir.node import Node, OpType, create_placeholder, create_constant, create_output
from neuronlite.ir.types import TensorType, DataType


class Graph:
    """
    A directed acyclic graph (DAG) representing a neural network computation.

    The graph consists of:
    - Nodes: Operations (ops) with inputs and outputs
    - Edges: Data flow dependencies between nodes

    Nodes are stored in topological order when possible.
    """

    def __init__(self, name: str = "main"):
        """
        Initialize an empty graph.

        Args:
            name: Name of this graph/function
        """
        self.name = name
        self._nodes: OrderedDict[str, Node] = OrderedDict()
        self._inputs: List[str] = []  # Names of input placeholder nodes
        self._outputs: List[str] = []  # Names of output nodes
        self._node_counter: int = 0
        self._metadata: Dict[str, Any] = {}

    @property
    def num_nodes(self) -> int:
        """Total number of nodes in the graph."""
        return len(self._nodes)

    @property
    def num_inputs(self) -> int:
        """Number of graph inputs."""
        return len(self._inputs)

    @property
    def num_outputs(self) -> int:
        """Number of graph outputs."""
        return len(self._outputs)

    @property
    def inputs(self) -> List[Node]:
        """List of input placeholder nodes."""
        return [self._nodes[name] for name in self._inputs]

    @property
    def outputs(self) -> List[Node]:
        """List of output nodes."""
        return [self._nodes[name] for name in self._outputs]

    def _generate_name(self, prefix: str = "node") -> str:
        """Generate a unique node name."""
        self._node_counter += 1
        return f"{prefix}_{self._node_counter}"

    def add_node(self, node: Node) -> Node:
        """
        Add a node to the graph.

        Updates user lists for input nodes automatically.
        """
        if node.name in self._nodes:
            raise ValueError(f"Node with name '{node.name}' already exists")

        node.graph = self
        self._nodes[node.name] = node

        # Update user lists for inputs
        for input_name in node.inputs:
            if input_name in self._nodes:
                self._nodes[input_name].add_user(node.name)

        return node

    def remove_node(self, name: str) -> None:
        """
        Remove a node from the graph.

        Also updates user lists for any nodes this node used as inputs.
        """
        if name not in self._nodes:
            raise ValueError(f"Node '{name}' not found in graph")

        node = self._nodes[name]

        # Remove this node from user lists of its inputs
        for input_name in node.inputs:
            if input_name in self._nodes:
                self._nodes[input_name].remove_user(name)

        # Remove from inputs/outputs lists if applicable
        if name in self._inputs:
            self._inputs.remove(name)
        if name in self._outputs:
            self._outputs.remove(name)

        del self._nodes[name]

    def get_node(self, name: str) -> Node:
        """Get a node by name."""
        if name not in self._nodes:
            raise KeyError(f"Node '{name}' not found in graph")
        return self._nodes[name]

    def has_node(self, name: str) -> bool:
        """Check if a node exists."""
        return name in self._nodes

    def create_input(
        self, name: Optional[str], shape: Tuple[int, ...], dtype: DataType = DataType.FLOAT32
    ) -> Node:
        """
        Create and add an input placeholder node.

        Args:
            name: Optional name (auto-generated if None)
            shape: Shape of the input tensor
            dtype: Data type of the input

        Returns:
            The created placeholder node
        """
        if name is None:
            name = self._generate_name("input")

        tensor_type = TensorType(shape=shape, dtype=dtype, device="accelerator")
        node = create_placeholder(name, tensor_type)
        self.add_node(node)
        self._inputs.append(name)
        return node

    def create_output(self, input_node: Node, name: Optional[str] = None) -> Node:
        """
        Create and add an output node.

        Args:
            input_node: Node whose output becomes a graph output
            name: Optional name for the output node

        Returns:
            The created output node
        """
        if name is None:
            name = self._generate_name("output")

        node = create_output(name, input_node.name, input_node.output_type)
        self.add_node(node)
        self._outputs.append(name)
        return node

    def create_constant(
        self, value: Any, shape: Tuple[int, ...], dtype: DataType = DataType.FLOAT32
    ) -> Node:
        """Create and add a constant node."""
        name = self._generate_name("const")
        tensor_type = TensorType(shape=shape, dtype=dtype, device="accelerator")
        node = create_constant(name, value, tensor_type)
        self.add_node(node)
        return node

    def create_op(
        self,
        op: OpType,
        inputs: List[Node],
        attrs: Optional[Dict[str, Any]] = None,
        name: Optional[str] = None,
        output_type: Optional[TensorType] = None,
    ) -> Node:
        """
        Create and add an operation node.

        Args:
            op: The operation type
            inputs: List of input nodes
            attrs: Operation-specific attributes
            name: Optional node name
            output_type: Optional output type (inferred if not provided)

        Returns:
            The created node
        """
        if name is None:
            name = self._generate_name(op.name.lower())

        # Infer output type if not provided
        if output_type is None and inputs:
            output_type = self._infer_output_type(op, inputs, attrs or {})

        node = Node(
            name=name,
            op=op,
            inputs=[n.name for n in inputs],
            attrs=attrs or {},
            output_type=output_type,
        )
        self.add_node(node)
        return node

    def _infer_output_type(
        self, op: OpType, inputs: List[Node], attrs: Dict[str, Any]
    ) -> Optional[TensorType]:
        """Infer output type based on operation and inputs."""
        if not inputs or inputs[0].output_type is None:
            return None

        first_type = inputs[0].output_type

        # Elementwise ops: output shape is broadcast of inputs
        if op in {
            OpType.ADD,
            OpType.SUB,
            OpType.MUL,
            OpType.DIV,
            OpType.POW,
            OpType.MAX,
            OpType.MIN,
        }:
            if len(inputs) == 2 and inputs[1].output_type:
                return first_type.broadcast_with(inputs[1].output_type)
            return first_type

        # Unary elementwise: same shape as input
        if op in {
            OpType.NEG,
            OpType.ABS,
            OpType.SQRT,
            OpType.EXP,
            OpType.LOG,
            OpType.RELU,
            OpType.GELU,
            OpType.SILU,
            OpType.SIGMOID,
            OpType.TANH,
        }:
            return TensorType(
                shape=first_type.shape,
                dtype=first_type.dtype,
                device=first_type.device,
            )

        # Matmul: (M, K) @ (K, N) -> (M, N)
        if op == OpType.MATMUL:
            if len(inputs) == 2 and inputs[1].output_type:
                shape1 = first_type.shape
                shape2 = list(inputs[1].output_type.shape)

                # Handle transpose_b attribute
                if attrs.get("transpose_b", False) and len(shape2) >= 2:
                    shape2[-2], shape2[-1] = shape2[-1], shape2[-2]
                shape2 = tuple(shape2)

                if len(shape1) >= 2 and len(shape2) >= 2:
                    # Batch dimensions
                    batch_dims = shape1[:-2] if len(shape1) > 2 else ()
                    new_shape = batch_dims + (shape1[-2], shape2[-1])
                    return TensorType(
                        shape=new_shape,
                        dtype=first_type.dtype,
                        device=first_type.device,
                    )

        # Transpose
        if op == OpType.TRANSPOSE:
            perm = attrs.get("perm")
            if perm and first_type.shape:
                new_shape = tuple(first_type.shape[i] for i in perm)
                return TensorType(
                    shape=new_shape,
                    dtype=first_type.dtype,
                    device=first_type.device,
                )

        # Reshape
        if op == OpType.RESHAPE:
            new_shape = attrs.get("shape")
            if new_shape:
                return TensorType(
                    shape=tuple(new_shape),
                    dtype=first_type.dtype,
                    device=first_type.device,
                )

        # Reduction ops
        if op in {
            OpType.REDUCE_SUM,
            OpType.REDUCE_MEAN,
            OpType.REDUCE_MAX,
            OpType.REDUCE_MIN,
        }:
            axis = attrs.get("axis")
            keepdims = attrs.get("keepdims", False)
            shape = list(first_type.shape)

            if axis is not None:
                axes = [axis] if isinstance(axis, int) else list(axis)
                # Normalize negative axes
                axes = [a if a >= 0 else len(shape) + a for a in axes]

                if keepdims:
                    for a in axes:
                        shape[a] = 1
                else:
                    shape = [s for i, s in enumerate(shape) if i not in axes]

                return TensorType(
                    shape=tuple(shape) if shape else (),
                    dtype=first_type.dtype,
                    device=first_type.device,
                )

        # Softmax: same shape as input
        if op == OpType.SOFTMAX:
            return first_type

        # Default: return first input's type
        return first_type

    def nodes(self) -> Iterator[Node]:
        """Iterate over all nodes in the graph."""
        return iter(self._nodes.values())

    def nodes_in_topological_order(self) -> List[Node]:
        """
        Return nodes in topological order.

        This ensures that for any node N, all of N's inputs appear before N.
        """
        visited: Set[str] = set()
        result: List[Node] = []

        def visit(node_name: str):
            if node_name in visited:
                return
            visited.add(node_name)

            node = self._nodes[node_name]
            for input_name in node.inputs:
                if input_name in self._nodes:
                    visit(input_name)

            result.append(node)

        # Start from outputs and work backwards
        for output_name in self._outputs:
            visit(output_name)

        # Also visit any nodes not reachable from outputs
        for node_name in self._nodes:
            visit(node_name)

        return result

    def replace_all_uses(self, old_name: str, new_name: str) -> None:
        """Replace all uses of a node with another node."""
        if old_name not in self._nodes:
            return

        old_node = self._nodes[old_name]

        for user_name in list(old_node._users):
            user = self._nodes[user_name]
            user.replace_input(old_name, new_name)
            if new_name in self._nodes:
                self._nodes[new_name].add_user(user_name)

        old_node._users.clear()

    def clone(self) -> "Graph":
        """Create a deep copy of this graph."""
        new_graph = Graph(name=self.name)
        new_graph._node_counter = self._node_counter
        new_graph._metadata = copy.deepcopy(self._metadata)

        # Clone all nodes
        for name, node in self._nodes.items():
            new_node = node.clone(name)
            new_node._users = node._users.copy()
            new_graph._nodes[name] = new_node
            new_node.graph = new_graph

        new_graph._inputs = self._inputs.copy()
        new_graph._outputs = self._outputs.copy()

        return new_graph

    def validate(self) -> List[str]:
        """
        Validate the graph structure.

        Returns:
            List of error messages (empty if valid)
        """
        errors = []

        # Check all input references are valid
        for node in self._nodes.values():
            for input_name in node.inputs:
                if input_name not in self._nodes:
                    errors.append(f"Node '{node.name}' references unknown input '{input_name}'")

        # Check inputs list
        for input_name in self._inputs:
            if input_name not in self._nodes:
                errors.append(f"Input '{input_name}' not found in graph")
            elif self._nodes[input_name].op != OpType.PLACEHOLDER:
                errors.append(f"Input '{input_name}' is not a PLACEHOLDER")

        # Check outputs list
        for output_name in self._outputs:
            if output_name not in self._nodes:
                errors.append(f"Output '{output_name}' not found in graph")

        return errors

    def to_dot(self) -> str:
        """
        Generate DOT format visualization of the graph.

        Can be rendered with Graphviz.
        """
        lines = ["digraph G {"]
        lines.append("  rankdir=TB;")
        lines.append("  node [shape=box];")

        # Define node styles
        for name, node in self._nodes.items():
            label = f"{name}\\n{node.op.name}"
            if node.output_type:
                label += f"\\n{node.output_type}"

            if node.op == OpType.PLACEHOLDER:
                style = 'style=filled,fillcolor="lightblue"'
            elif node.op == OpType.OUTPUT:
                style = 'style=filled,fillcolor="lightgreen"'
            elif node.op == OpType.CONSTANT:
                style = 'style=filled,fillcolor="lightyellow"'
            else:
                style = ""

            lines.append(f'  "{name}" [label="{label}",{style}];')

        # Define edges
        for name, node in self._nodes.items():
            for input_name in node.inputs:
                lines.append(f'  "{input_name}" -> "{name}";')

        lines.append("}")
        return "\n".join(lines)

    def summary(self) -> str:
        """Return a human-readable summary of the graph."""
        lines = [f"Graph: {self.name}"]
        lines.append(f"  Inputs: {self.num_inputs}")
        lines.append(f"  Outputs: {self.num_outputs}")
        lines.append(f"  Total nodes: {self.num_nodes}")

        # Count operations by type
        op_counts: Dict[OpType, int] = {}
        for node in self._nodes.values():
            op_counts[node.op] = op_counts.get(node.op, 0) + 1

        lines.append("  Operation counts:")
        for op, count in sorted(op_counts.items(), key=lambda x: -x[1]):
            lines.append(f"    {op.name}: {count}")

        return "\n".join(lines)

    def __str__(self) -> str:
        lines = [f"Graph '{self.name}':"]
        for node in self.nodes_in_topological_order():
            lines.append(f"  {node}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"Graph(name='{self.name}', nodes={self.num_nodes})"
