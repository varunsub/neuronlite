"""
IR Node definitions for NeuronLite.

Each Node represents an operation in the computation graph.
"""

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

from neuronlite.ir.types import TensorType, DataType

if TYPE_CHECKING:
    from neuronlite.ir.graph import Graph


class OpType(Enum):
    """
    Enumeration of all supported operations in NeuronLite IR.

    Operations are categorized by type:
    - Input/Output operations
    - Elementwise operations
    - Reduction operations
    - Matrix operations
    - Neural network operations
    - Memory operations
    - Control flow
    """

    # Input/Output
    PLACEHOLDER = auto()  # Graph input
    CONSTANT = auto()  # Constant tensor
    OUTPUT = auto()  # Graph output

    # Elementwise unary
    NEG = auto()
    ABS = auto()
    SQRT = auto()
    RSQRT = auto()
    EXP = auto()
    LOG = auto()
    SIN = auto()
    COS = auto()
    TANH = auto()
    SIGMOID = auto()
    RELU = auto()
    GELU = auto()
    SILU = auto()  # SiLU/Swish activation

    # Elementwise binary
    ADD = auto()
    SUB = auto()
    MUL = auto()
    DIV = auto()
    POW = auto()
    MAX = auto()
    MIN = auto()

    # Comparison
    EQ = auto()
    NE = auto()
    LT = auto()
    LE = auto()
    GT = auto()
    GE = auto()

    # Reduction
    REDUCE_SUM = auto()
    REDUCE_MEAN = auto()
    REDUCE_MAX = auto()
    REDUCE_MIN = auto()
    REDUCE_PROD = auto()

    # Matrix operations
    MATMUL = auto()
    TRANSPOSE = auto()
    RESHAPE = auto()
    BROADCAST = auto()
    CONCAT = auto()
    SPLIT = auto()
    SLICE = auto()
    GATHER = auto()
    SCATTER = auto()

    # Neural network ops
    CONV2D = auto()
    CONV2D_BACKWARD = auto()
    BATCH_NORM = auto()
    LAYER_NORM = auto()
    SOFTMAX = auto()
    DROPOUT = auto()
    EMBEDDING = auto()

    # Attention (important for transformers)
    ATTENTION = auto()  # Fused attention op
    SCALED_DOT_PRODUCT_ATTENTION = auto()

    # Memory operations
    COPY = auto()
    CONTIGUOUS = auto()

    # Control flow
    IF = auto()
    LOOP = auto()

    # Custom/fused operations
    FUSED_OP = auto()  # Container for fused operations


# Operations that can be fused together
FUSABLE_ELEMENTWISE_OPS = {
    OpType.ADD,
    OpType.SUB,
    OpType.MUL,
    OpType.DIV,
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
}


@dataclass
class Node:
    """
    Represents a single operation in the computation graph.

    Attributes:
        name: Unique identifier for this node
        op: Operation type
        inputs: List of input node names
        attrs: Operation-specific attributes (e.g., axis for reduce)
        output_type: Type of the output tensor
        graph: Reference to parent graph
    """

    name: str
    op: OpType
    inputs: List[str] = field(default_factory=list)
    attrs: Dict[str, Any] = field(default_factory=dict)
    output_type: Optional[TensorType] = None
    graph: Optional["Graph"] = field(default=None, repr=False)

    # Metadata for analysis and optimization
    _users: List[str] = field(default_factory=list, repr=False)
    _is_dead: bool = field(default=False, repr=False)

    def __post_init__(self):
        """Validate node after initialization."""
        if not self.name:
            raise ValueError("Node must have a name")

    @property
    def num_inputs(self) -> int:
        """Number of input tensors."""
        return len(self.inputs)

    @property
    def num_users(self) -> int:
        """Number of nodes that use this node's output."""
        return len(self._users)

    @property
    def is_input(self) -> bool:
        """True if this is a graph input (placeholder)."""
        return self.op == OpType.PLACEHOLDER

    @property
    def is_output(self) -> bool:
        """True if this is a graph output."""
        return self.op == OpType.OUTPUT

    @property
    def is_constant(self) -> bool:
        """True if this is a constant."""
        return self.op == OpType.CONSTANT

    @property
    def is_elementwise(self) -> bool:
        """True if this is an elementwise operation."""
        return self.op in FUSABLE_ELEMENTWISE_OPS

    @property
    def is_fusable(self) -> bool:
        """True if this operation can participate in fusion."""
        return self.op in FUSABLE_ELEMENTWISE_OPS

    def add_user(self, user_name: str) -> None:
        """Register a node that uses this node's output."""
        if user_name not in self._users:
            self._users.append(user_name)

    def remove_user(self, user_name: str) -> None:
        """Remove a user from this node."""
        if user_name in self._users:
            self._users.remove(user_name)

    def replace_input(self, old_name: str, new_name: str) -> None:
        """Replace an input with a different node."""
        self.inputs = [new_name if x == old_name else x for x in self.inputs]

    def get_input_nodes(self) -> List["Node"]:
        """Get the actual input Node objects (requires graph reference)."""
        if self.graph is None:
            raise ValueError("Node not attached to a graph")
        return [self.graph.get_node(name) for name in self.inputs]

    def get_user_nodes(self) -> List["Node"]:
        """Get nodes that use this node's output."""
        if self.graph is None:
            raise ValueError("Node not attached to a graph")
        return [self.graph.get_node(name) for name in self._users]

    def clone(self, new_name: Optional[str] = None) -> "Node":
        """Create a copy of this node with a new name."""
        return Node(
            name=new_name or f"{self.name}_clone",
            op=self.op,
            inputs=self.inputs.copy(),
            attrs=self.attrs.copy(),
            output_type=self.output_type,
        )

    def __str__(self) -> str:
        inputs_str = ", ".join(self.inputs)
        type_str = f" : {self.output_type}" if self.output_type else ""
        return f"{self.name} = {self.op.name}({inputs_str}){type_str}"

    def __hash__(self) -> int:
        return hash(self.name)

    def __eq__(self, other) -> bool:
        if not isinstance(other, Node):
            return False
        return self.name == other.name


def create_placeholder(name: str, tensor_type: TensorType) -> Node:
    """Create a placeholder node for graph input."""
    return Node(
        name=name,
        op=OpType.PLACEHOLDER,
        inputs=[],
        attrs={},
        output_type=tensor_type,
    )


def create_constant(name: str, value: Any, tensor_type: TensorType) -> Node:
    """Create a constant node."""
    return Node(
        name=name,
        op=OpType.CONSTANT,
        inputs=[],
        attrs={"value": value},
        output_type=tensor_type,
    )


def create_output(name: str, input_name: str, tensor_type: TensorType) -> Node:
    """Create an output node."""
    return Node(
        name=name,
        op=OpType.OUTPUT,
        inputs=[input_name],
        attrs={},
        output_type=tensor_type,
    )
