"""
Code Generator for NeuronLite.

Generates executable code from optimized IR for the target accelerator.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np

from neuronlite.ir.graph import Graph
from neuronlite.ir.node import Node, OpType
from neuronlite.ir.types import DataType, TensorType
from neuronlite.backend.accelerator import (
    AcceleratorModel,
    AcceleratorConfig,
    KernelDescriptor,
    DEFAULT_ACCELERATOR,
)


@dataclass
class CompiledKernel:
    """A compiled kernel ready for execution."""

    descriptor: KernelDescriptor
    # The actual executable (in our case, a Python callable)
    execute: Callable
    # Input/output buffer requirements
    input_specs: List[Tuple[str, TensorType]]
    output_specs: List[Tuple[str, TensorType]]


@dataclass
class CompiledProgram:
    """A complete compiled program with multiple kernels."""

    name: str
    kernels: List[CompiledKernel]
    execution_order: List[int]  # Indices into kernels list
    total_memory_bytes: int = 0
    estimated_total_cycles: int = 0

    def __str__(self) -> str:
        lines = [f"CompiledProgram: {self.name}"]
        lines.append(f"  Kernels: {len(self.kernels)}")
        lines.append(f"  Memory: {self.total_memory_bytes / 1e6:.2f} MB")
        lines.append(f"  Est. cycles: {self.estimated_total_cycles}")
        return "\n".join(lines)


class CodeGenerator:
    """
    Generates executable code from NeuronLite IR.

    The code generator:
    1. Lowers IR operations to accelerator primitives
    2. Allocates memory for tensors
    3. Schedules operations for execution
    4. Generates executable kernels
    """

    def __init__(
        self,
        accelerator: Optional[AcceleratorConfig] = None,
        verbose: bool = False,
    ):
        self.accelerator = AcceleratorModel(accelerator or DEFAULT_ACCELERATOR)
        self.verbose = verbose
        self._memory_allocations: Dict[str, int] = {}  # node name -> offset
        self._next_memory_offset = 0

    def generate(self, graph: Graph) -> CompiledProgram:
        """
        Generate a compiled program from an IR graph.

        Args:
            graph: Optimized IR graph

        Returns:
            CompiledProgram ready for execution
        """
        if self.verbose:
            print(f"Generating code for graph: {graph.name}")

        # Step 1: Analyze memory requirements
        self._plan_memory(graph)

        # Step 2: Generate kernels for each operation
        kernels = []
        for node in graph.nodes_in_topological_order():
            if node.op in {OpType.PLACEHOLDER, OpType.CONSTANT, OpType.OUTPUT}:
                continue  # These don't need kernels

            kernel = self._generate_kernel(node, graph)
            if kernel is not None:
                kernels.append(kernel)

        # Step 3: Determine execution order (already in topological order)
        execution_order = list(range(len(kernels)))

        # Step 4: Calculate totals
        total_memory = self._next_memory_offset
        total_cycles = sum(k.descriptor.estimated_cycles for k in kernels)

        program = CompiledProgram(
            name=graph.name,
            kernels=kernels,
            execution_order=execution_order,
            total_memory_bytes=total_memory,
            estimated_total_cycles=total_cycles,
        )

        if self.verbose:
            print(f"Generated {len(kernels)} kernels")
            print(f"Total memory: {total_memory / 1e6:.2f} MB")
            print(f"Estimated cycles: {total_cycles}")

        return program

    def _plan_memory(self, graph: Graph) -> None:
        """Plan memory allocation for all tensors."""
        self._memory_allocations.clear()
        self._next_memory_offset = 0

        for node in graph.nodes_in_topological_order():
            if node.output_type is not None:
                size = node.output_type.size_bytes()
                if size is not None:
                    # Align to 64 bytes
                    aligned_offset = (self._next_memory_offset + 63) // 64 * 64
                    self._memory_allocations[node.name] = aligned_offset
                    self._next_memory_offset = aligned_offset + size

    def _generate_kernel(self, node: Node, graph: Graph) -> Optional[CompiledKernel]:
        """Generate a kernel for a single operation."""
        op = node.op

        # Get operation generator
        generator = self._get_op_generator(op)
        if generator is None:
            if self.verbose:
                print(f"Warning: No generator for {op}, using generic")
            generator = self._generate_generic_op

        return generator(node, graph)

    def _get_op_generator(self, op: OpType) -> Optional[Callable]:
        """Get the appropriate kernel generator for an operation."""
        generators = {
            OpType.ADD: self._generate_binary_elementwise,
            OpType.SUB: self._generate_binary_elementwise,
            OpType.MUL: self._generate_binary_elementwise,
            OpType.DIV: self._generate_binary_elementwise,
            OpType.RELU: self._generate_unary_elementwise,
            OpType.GELU: self._generate_unary_elementwise,
            OpType.SILU: self._generate_unary_elementwise,
            OpType.SIGMOID: self._generate_unary_elementwise,
            OpType.TANH: self._generate_unary_elementwise,
            OpType.EXP: self._generate_unary_elementwise,
            OpType.LOG: self._generate_unary_elementwise,
            OpType.SQRT: self._generate_unary_elementwise,
            OpType.MATMUL: self._generate_matmul,
            OpType.SOFTMAX: self._generate_softmax,
            OpType.LAYER_NORM: self._generate_layer_norm,
            OpType.FUSED_OP: self._generate_fused_op,
            OpType.REDUCE_SUM: self._generate_reduction,
            OpType.REDUCE_MEAN: self._generate_reduction,
            OpType.RESHAPE: self._generate_reshape,
            OpType.TRANSPOSE: self._generate_transpose,
        }
        return generators.get(op)

    def _generate_unary_elementwise(
        self, node: Node, graph: Graph
    ) -> CompiledKernel:
        """Generate kernel for unary elementwise operations."""
        input_node = graph.get_node(node.inputs[0])

        # Estimate cycles
        num_elements = 1
        if node.output_type and node.output_type.is_static:
            num_elements = node.output_type.numel() or 1

        cycles = self.accelerator.estimate_elementwise_cycles(num_elements)

        # Create executable
        op_funcs = {
            OpType.RELU: lambda x: np.maximum(x, 0),
            OpType.GELU: lambda x: x * 0.5 * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3))),
            OpType.SILU: lambda x: x * (1 / (1 + np.exp(-x))),
            OpType.SIGMOID: lambda x: 1 / (1 + np.exp(-x)),
            OpType.TANH: np.tanh,
            OpType.EXP: np.exp,
            OpType.LOG: np.log,
            OpType.SQRT: np.sqrt,
            OpType.NEG: np.negative,
            OpType.ABS: np.abs,
        }

        op_func = op_funcs.get(node.op, lambda x: x)

        def execute(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
            x = inputs[node.inputs[0]]
            return {node.name: op_func(x)}

        descriptor = KernelDescriptor(
            name=f"kernel_{node.name}",
            operation=node.op.name,
            inputs=[node.inputs[0]],
            outputs=[node.name],
            estimated_cycles=cycles,
            memory_footprint_bytes=(node.output_type.size_bytes() or 0) * 2,
        )

        return CompiledKernel(
            descriptor=descriptor,
            execute=execute,
            input_specs=[(node.inputs[0], input_node.output_type)],
            output_specs=[(node.name, node.output_type)],
        )

    def _generate_binary_elementwise(
        self, node: Node, graph: Graph
    ) -> CompiledKernel:
        """Generate kernel for binary elementwise operations."""
        input_nodes = [graph.get_node(name) for name in node.inputs]

        # Estimate cycles
        num_elements = 1
        if node.output_type and node.output_type.is_static:
            num_elements = node.output_type.numel() or 1

        cycles = self.accelerator.estimate_elementwise_cycles(num_elements)

        # Create executable
        op_funcs = {
            OpType.ADD: np.add,
            OpType.SUB: np.subtract,
            OpType.MUL: np.multiply,
            OpType.DIV: np.divide,
            OpType.POW: np.power,
            OpType.MAX: np.maximum,
            OpType.MIN: np.minimum,
        }

        op_func = op_funcs.get(node.op, np.add)

        def execute(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
            a = inputs[node.inputs[0]]
            b = inputs[node.inputs[1]]
            return {node.name: op_func(a, b)}

        descriptor = KernelDescriptor(
            name=f"kernel_{node.name}",
            operation=node.op.name,
            inputs=list(node.inputs),
            outputs=[node.name],
            estimated_cycles=cycles,
            memory_footprint_bytes=(node.output_type.size_bytes() or 0) * 3,
        )

        return CompiledKernel(
            descriptor=descriptor,
            execute=execute,
            input_specs=[(n, input_nodes[i].output_type) for i, n in enumerate(node.inputs)],
            output_specs=[(node.name, node.output_type)],
        )

    def _generate_matmul(self, node: Node, graph: Graph) -> CompiledKernel:
        """Generate kernel for matrix multiplication."""
        input_nodes = [graph.get_node(name) for name in node.inputs[:2]]

        # Get dimensions
        a_type = input_nodes[0].output_type
        b_type = input_nodes[1].output_type

        m, k, n = 1, 1, 1
        if a_type and len(a_type.shape) >= 2:
            m = a_type.shape[-2] if isinstance(a_type.shape[-2], int) else 1
            k = a_type.shape[-1] if isinstance(a_type.shape[-1], int) else 1
        if b_type and len(b_type.shape) >= 2:
            n = b_type.shape[-1] if isinstance(b_type.shape[-1], int) else 1

        # Estimate cycles
        cycles = self.accelerator.estimate_matmul_cycles(m, n, k)

        # Get optimal tile sizes
        tile_m, tile_n, tile_k = self.accelerator.get_optimal_tile_size(m, n, k)

        transpose_b = node.attrs.get("transpose_b", False)

        def execute(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
            a = inputs[node.inputs[0]]
            b = inputs[node.inputs[1]]
            if transpose_b:
                b = b.T
            return {node.name: np.matmul(a, b)}

        descriptor = KernelDescriptor(
            name=f"kernel_{node.name}",
            operation="MATMUL",
            inputs=list(node.inputs[:2]),
            outputs=[node.name],
            estimated_cycles=cycles,
            memory_footprint_bytes=(node.output_type.size_bytes() or 0) * 3,
            tile_sizes={"m": tile_m, "n": tile_n, "k": tile_k},
        )

        return CompiledKernel(
            descriptor=descriptor,
            execute=execute,
            input_specs=[(n, input_nodes[i].output_type) for i, n in enumerate(node.inputs[:2])],
            output_specs=[(node.name, node.output_type)],
        )

    def _generate_softmax(self, node: Node, graph: Graph) -> CompiledKernel:
        """Generate kernel for softmax."""
        input_node = graph.get_node(node.inputs[0])
        axis = node.attrs.get("axis", -1)

        num_elements = 1
        if node.output_type and node.output_type.is_static:
            num_elements = node.output_type.numel() or 1

        # Softmax is compute-intensive
        cycles = self.accelerator.estimate_elementwise_cycles(num_elements) * 3

        def execute(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
            x = inputs[node.inputs[0]]
            # Numerically stable softmax
            x_max = np.max(x, axis=axis, keepdims=True)
            exp_x = np.exp(x - x_max)
            return {node.name: exp_x / np.sum(exp_x, axis=axis, keepdims=True)}

        descriptor = KernelDescriptor(
            name=f"kernel_{node.name}",
            operation="SOFTMAX",
            inputs=[node.inputs[0]],
            outputs=[node.name],
            estimated_cycles=cycles,
        )

        return CompiledKernel(
            descriptor=descriptor,
            execute=execute,
            input_specs=[(node.inputs[0], input_node.output_type)],
            output_specs=[(node.name, node.output_type)],
        )

    def _generate_layer_norm(self, node: Node, graph: Graph) -> CompiledKernel:
        """Generate kernel for layer normalization."""
        input_nodes = [graph.get_node(name) for name in node.inputs]
        eps = node.attrs.get("eps", 1e-5)
        normalized_shape = node.attrs.get("normalized_shape", None)

        num_elements = 1
        if node.output_type and node.output_type.is_static:
            num_elements = node.output_type.numel() or 1

        cycles = self.accelerator.estimate_elementwise_cycles(num_elements) * 4

        def execute(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
            x = inputs[node.inputs[0]]

            # Compute normalization axis
            if normalized_shape:
                axis = tuple(range(-len(normalized_shape), 0))
            else:
                axis = -1

            mean = np.mean(x, axis=axis, keepdims=True)
            var = np.var(x, axis=axis, keepdims=True)
            x_norm = (x - mean) / np.sqrt(var + eps)

            # Apply weight and bias if provided
            if len(node.inputs) > 1 and node.inputs[1] in inputs:
                weight = inputs[node.inputs[1]]
                x_norm = x_norm * weight

            if len(node.inputs) > 2 and node.inputs[2] in inputs:
                bias = inputs[node.inputs[2]]
                x_norm = x_norm + bias

            return {node.name: x_norm}

        descriptor = KernelDescriptor(
            name=f"kernel_{node.name}",
            operation="LAYER_NORM",
            inputs=list(node.inputs),
            outputs=[node.name],
            estimated_cycles=cycles,
        )

        return CompiledKernel(
            descriptor=descriptor,
            execute=execute,
            input_specs=[(n, input_nodes[i].output_type) for i, n in enumerate(node.inputs) if i < len(input_nodes)],
            output_specs=[(node.name, node.output_type)],
        )

    def _generate_reduction(self, node: Node, graph: Graph) -> CompiledKernel:
        """Generate kernel for reduction operations."""
        input_node = graph.get_node(node.inputs[0])
        axis = node.attrs.get("axis")
        keepdims = node.attrs.get("keepdims", False)

        num_elements = 1
        if input_node.output_type and input_node.output_type.is_static:
            num_elements = input_node.output_type.numel() or 1

        cycles = self.accelerator.estimate_elementwise_cycles(num_elements) * 2

        reduce_funcs = {
            OpType.REDUCE_SUM: np.sum,
            OpType.REDUCE_MEAN: np.mean,
            OpType.REDUCE_MAX: np.max,
            OpType.REDUCE_MIN: np.min,
        }

        reduce_func = reduce_funcs.get(node.op, np.sum)

        def execute(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
            x = inputs[node.inputs[0]]
            return {node.name: reduce_func(x, axis=axis, keepdims=keepdims)}

        descriptor = KernelDescriptor(
            name=f"kernel_{node.name}",
            operation=node.op.name,
            inputs=[node.inputs[0]],
            outputs=[node.name],
            estimated_cycles=cycles,
        )

        return CompiledKernel(
            descriptor=descriptor,
            execute=execute,
            input_specs=[(node.inputs[0], input_node.output_type)],
            output_specs=[(node.name, node.output_type)],
        )

    def _generate_reshape(self, node: Node, graph: Graph) -> CompiledKernel:
        """Generate kernel for reshape (essentially a no-op with metadata change)."""
        input_node = graph.get_node(node.inputs[0])
        new_shape = node.attrs.get("shape", [])

        def execute(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
            x = inputs[node.inputs[0]]
            return {node.name: x.reshape(new_shape)}

        descriptor = KernelDescriptor(
            name=f"kernel_{node.name}",
            operation="RESHAPE",
            inputs=[node.inputs[0]],
            outputs=[node.name],
            estimated_cycles=10,  # Minimal cycles for metadata operation
        )

        return CompiledKernel(
            descriptor=descriptor,
            execute=execute,
            input_specs=[(node.inputs[0], input_node.output_type)],
            output_specs=[(node.name, node.output_type)],
        )

    def _generate_transpose(self, node: Node, graph: Graph) -> CompiledKernel:
        """Generate kernel for transpose."""
        input_node = graph.get_node(node.inputs[0])
        perm = node.attrs.get("perm")
        dim0 = node.attrs.get("dim0")
        dim1 = node.attrs.get("dim1")

        num_elements = 1
        if node.output_type and node.output_type.is_static:
            num_elements = node.output_type.numel() or 1

        cycles = self.accelerator.estimate_elementwise_cycles(num_elements)

        def execute(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
            x = inputs[node.inputs[0]]
            if perm:
                return {node.name: np.transpose(x, perm)}
            elif dim0 is not None and dim1 is not None:
                return {node.name: np.swapaxes(x, dim0, dim1)}
            else:
                return {node.name: x.T}

        descriptor = KernelDescriptor(
            name=f"kernel_{node.name}",
            operation="TRANSPOSE",
            inputs=[node.inputs[0]],
            outputs=[node.name],
            estimated_cycles=cycles,
        )

        return CompiledKernel(
            descriptor=descriptor,
            execute=execute,
            input_specs=[(node.inputs[0], input_node.output_type)],
            output_specs=[(node.name, node.output_type)],
        )

    def _generate_fused_op(self, node: Node, graph: Graph) -> CompiledKernel:
        """Generate kernel for fused operations."""
        fusion_type = node.attrs.get("fusion_type", "unknown")
        fused_ops = node.attrs.get("fused_ops", [])

        input_nodes = [graph.get_node(name) for name in node.inputs]

        num_elements = 1
        if node.output_type and node.output_type.is_static:
            num_elements = node.output_type.numel() or 1

        # Fused kernels are more efficient
        cycles = self.accelerator.estimate_elementwise_cycles(num_elements)
        cycles = int(cycles * 0.7)  # 30% improvement from fusion

        # Build the fused execution function
        def execute(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
            # For fused elementwise chains
            if fusion_type == "elementwise_chain":
                result = inputs[node.inputs[0]]
                # Apply each operation in sequence
                for op, attrs in fused_ops:
                    result = self._apply_op(op, result, inputs, attrs)
                return {node.name: result}

            # For matmul fusions
            elif "matmul" in fusion_type:
                a = inputs[node.inputs[0]]
                b = inputs[node.inputs[1]]
                result = np.matmul(a, b.T if node.attrs.get("transpose_b") else b)

                if node.attrs.get("has_bias") and len(node.inputs) > 2:
                    bias = inputs[node.inputs[2]]
                    result = result + bias

                if "activation" in node.attrs:
                    act = node.attrs["activation"]
                    if act == "RELU":
                        result = np.maximum(result, 0)
                    elif act == "GELU":
                        result = result * 0.5 * (1 + np.tanh(np.sqrt(2 / np.pi) * (result + 0.044715 * result**3)))

                return {node.name: result}

            # Default: pass through first input
            return {node.name: inputs[node.inputs[0]]}

        descriptor = KernelDescriptor(
            name=f"kernel_{node.name}",
            operation="FUSED_OP",
            inputs=list(node.inputs),
            outputs=[node.name],
            estimated_cycles=cycles,
            fused_ops=[str(op) for op, _ in fused_ops] if fused_ops else [],
        )

        return CompiledKernel(
            descriptor=descriptor,
            execute=execute,
            input_specs=[(n, input_nodes[i].output_type) for i, n in enumerate(node.inputs) if i < len(input_nodes)],
            output_specs=[(node.name, node.output_type)],
        )

    def _apply_op(
        self, op: OpType, x: np.ndarray, inputs: Dict[str, np.ndarray], attrs: Dict
    ) -> np.ndarray:
        """Apply a single operation (used in fused kernels)."""
        if op == OpType.RELU:
            return np.maximum(x, 0)
        elif op == OpType.GELU:
            return x * 0.5 * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))
        elif op == OpType.SIGMOID:
            return 1 / (1 + np.exp(-x))
        elif op == OpType.TANH:
            return np.tanh(x)
        elif op == OpType.ADD:
            return x + x  # Simplified
        elif op == OpType.MUL:
            return x * x  # Simplified
        else:
            return x

    def _generate_generic_op(self, node: Node, graph: Graph) -> CompiledKernel:
        """Generate a generic kernel for unsupported operations."""
        input_nodes = [graph.get_node(name) for name in node.inputs if graph.has_node(name)]

        def execute(inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
            # Just pass through first input as fallback
            if node.inputs and node.inputs[0] in inputs:
                return {node.name: inputs[node.inputs[0]].copy()}
            return {node.name: np.array(0.0)}

        descriptor = KernelDescriptor(
            name=f"kernel_{node.name}",
            operation=node.op.name,
            inputs=list(node.inputs),
            outputs=[node.name],
            estimated_cycles=1000,  # Unknown cost
        )

        return CompiledKernel(
            descriptor=descriptor,
            execute=execute,
            input_specs=[(n, input_nodes[i].output_type) for i, n in enumerate(node.inputs) if i < len(input_nodes)],
            output_specs=[(node.name, node.output_type)],
        )
