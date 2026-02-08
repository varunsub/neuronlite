"""
PyTorch Frontend for NeuronLite.

Converts PyTorch models to NeuronLite IR using torch.fx tracing.
"""

from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.fx as fx

from neuronlite.ir.graph import Graph
from neuronlite.ir.node import Node, OpType
from neuronlite.ir.types import DataType, TensorType


# Mapping from torch.fx operator names to NeuronLite OpTypes
TORCH_OP_MAP: Dict[str, OpType] = {
    # Arithmetic
    "add": OpType.ADD,
    "sub": OpType.SUB,
    "mul": OpType.MUL,
    "div": OpType.DIV,
    "neg": OpType.NEG,
    "abs": OpType.ABS,
    "pow": OpType.POW,
    # Math functions
    "sqrt": OpType.SQRT,
    "rsqrt": OpType.RSQRT,
    "exp": OpType.EXP,
    "log": OpType.LOG,
    "sin": OpType.SIN,
    "cos": OpType.COS,
    "tanh": OpType.TANH,
    "sigmoid": OpType.SIGMOID,
    # Activations
    "relu": OpType.RELU,
    "gelu": OpType.GELU,
    "silu": OpType.SILU,
    # Matrix operations
    "matmul": OpType.MATMUL,
    "mm": OpType.MATMUL,
    "bmm": OpType.MATMUL,
    "linear": OpType.MATMUL,
    "t": OpType.TRANSPOSE,
    "transpose": OpType.TRANSPOSE,
    "permute": OpType.TRANSPOSE,
    "reshape": OpType.RESHAPE,
    "view": OpType.RESHAPE,
    "flatten": OpType.RESHAPE,
    "cat": OpType.CONCAT,
    "split": OpType.SPLIT,
    "slice": OpType.SLICE,
    # Reductions
    "sum": OpType.REDUCE_SUM,
    "mean": OpType.REDUCE_MEAN,
    "max": OpType.REDUCE_MAX,
    "min": OpType.REDUCE_MIN,
    # Neural network ops
    "softmax": OpType.SOFTMAX,
    "layer_norm": OpType.LAYER_NORM,
    "batch_norm": OpType.BATCH_NORM,
    "conv2d": OpType.CONV2D,
    "dropout": OpType.DROPOUT,
    "embedding": OpType.EMBEDDING,
    # Attention
    "scaled_dot_product_attention": OpType.SCALED_DOT_PRODUCT_ATTENTION,
}

# Functions that map to specific ops
TORCH_FUNCTION_MAP: Dict[Callable, str] = {
    torch.add: "add",
    torch.sub: "sub",
    torch.mul: "mul",
    torch.div: "div",
    torch.neg: "neg",
    torch.abs: "abs",
    torch.pow: "pow",
    torch.sqrt: "sqrt",
    torch.rsqrt: "rsqrt",
    torch.exp: "exp",
    torch.log: "log",
    torch.sin: "sin",
    torch.cos: "cos",
    torch.tanh: "tanh",
    torch.sigmoid: "sigmoid",
    torch.relu: "relu",
    torch.nn.functional.relu: "relu",
    torch.nn.functional.gelu: "gelu",
    torch.nn.functional.silu: "silu",
    torch.matmul: "matmul",
    torch.mm: "mm",
    torch.bmm: "bmm",
    torch.transpose: "transpose",
    torch.reshape: "reshape",
    torch.cat: "cat",
    torch.sum: "sum",
    torch.mean: "mean",
    torch.nn.functional.softmax: "softmax",
    torch.nn.functional.layer_norm: "layer_norm",
    torch.nn.functional.scaled_dot_product_attention: "scaled_dot_product_attention",
}


class TorchImporter:
    """
    Imports PyTorch models into NeuronLite IR.

    Uses torch.fx for symbolic tracing to capture the computation graph.
    """

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self._node_map: Dict[str, str] = {}  # fx node name -> ir node name
        self._constant_counter = 0

    def import_model(
        self,
        model: nn.Module,
        example_inputs: Tuple[torch.Tensor, ...],
        graph_name: str = "main",
    ) -> Graph:
        """
        Import a PyTorch model to NeuronLite IR.

        Args:
            model: PyTorch nn.Module to import
            example_inputs: Example input tensors for tracing
            graph_name: Name for the resulting graph

        Returns:
            NeuronLite Graph representing the model
        """
        model.eval()

        # Use torch.fx to trace the model
        try:
            traced = fx.symbolic_trace(model)
        except Exception as e:
            if self.verbose:
                print(f"symbolic_trace failed, trying concrete_args: {e}")
            # Some models need concrete args for dynamic control flow
            traced = fx.symbolic_trace(model)

        if self.verbose:
            print("Traced FX Graph:")
            traced.graph.print_tabular()

        # Convert FX graph to NeuronLite IR
        ir_graph = Graph(name=graph_name)
        self._node_map.clear()
        self._constant_counter = 0

        # Process each node in the FX graph
        for fx_node in traced.graph.nodes:
            self._process_fx_node(fx_node, ir_graph, example_inputs, traced)

        # Validate the resulting graph
        errors = ir_graph.validate()
        if errors:
            raise ValueError(f"Invalid IR graph: {errors}")

        return ir_graph

    def _process_fx_node(
        self,
        fx_node: fx.Node,
        ir_graph: Graph,
        example_inputs: Tuple[torch.Tensor, ...],
        traced_module: fx.GraphModule,
    ) -> Optional[Node]:
        """Process a single FX node and add it to the IR graph."""

        if fx_node.op == "placeholder":
            # Input placeholder
            return self._handle_placeholder(fx_node, ir_graph, example_inputs)

        elif fx_node.op == "get_attr":
            # Model parameter or buffer
            return self._handle_get_attr(fx_node, ir_graph, traced_module)

        elif fx_node.op == "call_function":
            # Function call (torch.add, torch.matmul, etc.)
            return self._handle_call_function(fx_node, ir_graph)

        elif fx_node.op == "call_method":
            # Tensor method call (x.view, x.reshape, etc.)
            return self._handle_call_method(fx_node, ir_graph)

        elif fx_node.op == "call_module":
            # Module call (nn.Linear, nn.ReLU, etc.)
            return self._handle_call_module(fx_node, ir_graph, traced_module)

        elif fx_node.op == "output":
            # Graph output
            return self._handle_output(fx_node, ir_graph)

        else:
            if self.verbose:
                print(f"Unknown FX node op: {fx_node.op}")
            return None

    def _handle_placeholder(
        self,
        fx_node: fx.Node,
        ir_graph: Graph,
        example_inputs: Tuple[torch.Tensor, ...],
    ) -> Node:
        """Handle input placeholder nodes."""
        # Find corresponding example input
        input_idx = 0
        for node in ir_graph.inputs:
            input_idx += 1

        if input_idx < len(example_inputs):
            example = example_inputs[input_idx]
            shape = tuple(example.shape)
            dtype = DataType.from_torch(example.dtype)
        else:
            # Default shape/dtype if no example available
            shape = ()
            dtype = DataType.FLOAT32

        ir_node = ir_graph.create_input(fx_node.name, shape, dtype)
        self._node_map[fx_node.name] = ir_node.name
        return ir_node

    def _handle_get_attr(
        self,
        fx_node: fx.Node,
        ir_graph: Graph,
        traced_module: fx.GraphModule,
    ) -> Node:
        """Handle parameter/buffer access."""
        # Get the actual parameter value
        attr_path = fx_node.target
        param = traced_module
        for part in str(attr_path).split("."):
            param = getattr(param, part)

        if isinstance(param, torch.Tensor):
            shape = tuple(param.shape)
            dtype = DataType.from_torch(param.dtype)
            value = param.detach().cpu().numpy()
        else:
            shape = ()
            dtype = DataType.FLOAT32
            value = param

        ir_node = ir_graph.create_constant(value, shape, dtype)
        self._node_map[fx_node.name] = ir_node.name
        return ir_node

    def _handle_call_function(self, fx_node: fx.Node, ir_graph: Graph) -> Optional[Node]:
        """Handle function calls like torch.add, torch.matmul."""
        func = fx_node.target

        # Get the operation name
        if func in TORCH_FUNCTION_MAP:
            op_name = TORCH_FUNCTION_MAP[func]
        elif hasattr(func, "__name__"):
            op_name = func.__name__
        else:
            op_name = str(func)

        # Map to NeuronLite op
        if op_name in TORCH_OP_MAP:
            op_type = TORCH_OP_MAP[op_name]
        else:
            if self.verbose:
                print(f"Unknown function: {op_name}, using FUSED_OP as fallback")
            op_type = OpType.FUSED_OP

        # Get input nodes
        inputs = self._get_input_nodes(fx_node.args, ir_graph)

        # Extract attributes from kwargs
        attrs = self._extract_attrs(fx_node, op_name)

        # Create the IR node
        ir_node = ir_graph.create_op(op_type, inputs, attrs, name=fx_node.name)
        self._node_map[fx_node.name] = ir_node.name
        return ir_node

    def _handle_call_method(self, fx_node: fx.Node, ir_graph: Graph) -> Optional[Node]:
        """Handle tensor method calls like x.view(), x.reshape()."""
        method_name = fx_node.target

        # Map to NeuronLite op
        if method_name in TORCH_OP_MAP:
            op_type = TORCH_OP_MAP[method_name]
        else:
            if self.verbose:
                print(f"Unknown method: {method_name}, using FUSED_OP as fallback")
            op_type = OpType.FUSED_OP

        # Get input nodes (first arg is self)
        inputs = self._get_input_nodes(fx_node.args, ir_graph)

        # Extract attributes
        attrs = self._extract_attrs(fx_node, method_name)

        ir_node = ir_graph.create_op(op_type, inputs, attrs, name=fx_node.name)
        self._node_map[fx_node.name] = ir_node.name
        return ir_node

    def _handle_call_module(
        self,
        fx_node: fx.Node,
        ir_graph: Graph,
        traced_module: fx.GraphModule,
    ) -> Optional[Node]:
        """Handle nn.Module calls like nn.Linear, nn.ReLU."""
        module_path = fx_node.target
        module = traced_module.get_submodule(module_path)

        # Get input nodes
        inputs = self._get_input_nodes(fx_node.args, ir_graph)

        # Handle specific module types
        if isinstance(module, nn.Linear):
            return self._handle_linear(fx_node, ir_graph, module, inputs)
        elif isinstance(module, nn.ReLU):
            ir_node = ir_graph.create_op(OpType.RELU, inputs, name=fx_node.name)
        elif isinstance(module, nn.GELU):
            ir_node = ir_graph.create_op(OpType.GELU, inputs, name=fx_node.name)
        elif isinstance(module, nn.SiLU):
            ir_node = ir_graph.create_op(OpType.SILU, inputs, name=fx_node.name)
        elif isinstance(module, nn.Tanh):
            ir_node = ir_graph.create_op(OpType.TANH, inputs, name=fx_node.name)
        elif isinstance(module, nn.Sigmoid):
            ir_node = ir_graph.create_op(OpType.SIGMOID, inputs, name=fx_node.name)
        elif isinstance(module, nn.Softmax):
            attrs = {"axis": module.dim}
            ir_node = ir_graph.create_op(OpType.SOFTMAX, inputs, attrs, name=fx_node.name)
        elif isinstance(module, nn.LayerNorm):
            return self._handle_layer_norm(fx_node, ir_graph, module, inputs)
        elif isinstance(module, nn.Dropout):
            # Dropout is identity at inference
            ir_node = ir_graph.create_op(OpType.COPY, inputs, name=fx_node.name)
        elif isinstance(module, nn.Conv2d):
            return self._handle_conv2d(fx_node, ir_graph, module, inputs)
        else:
            if self.verbose:
                print(f"Unknown module type: {type(module)}, using FUSED_OP")
            ir_node = ir_graph.create_op(
                OpType.FUSED_OP, inputs, {"module_type": str(type(module))}, name=fx_node.name
            )

        self._node_map[fx_node.name] = ir_node.name
        return ir_node

    def _handle_linear(
        self,
        fx_node: fx.Node,
        ir_graph: Graph,
        module: nn.Linear,
        inputs: List[Node],
    ) -> Node:
        """Handle nn.Linear module."""
        # Add weight as constant
        weight = module.weight.detach().cpu().numpy()
        weight_shape = tuple(module.weight.shape)
        weight_dtype = DataType.from_torch(module.weight.dtype)
        weight_node = ir_graph.create_constant(weight, weight_shape, weight_dtype)

        # MatMul: input @ weight.T
        matmul_inputs = inputs + [weight_node]
        matmul_node = ir_graph.create_op(
            OpType.MATMUL,
            matmul_inputs,
            {"transpose_b": True},
            name=f"{fx_node.name}_matmul",
        )

        # Add bias if present
        if module.bias is not None:
            bias = module.bias.detach().cpu().numpy()
            bias_shape = tuple(module.bias.shape)
            bias_dtype = DataType.from_torch(module.bias.dtype)
            bias_node = ir_graph.create_constant(bias, bias_shape, bias_dtype)

            ir_node = ir_graph.create_op(
                OpType.ADD, [matmul_node, bias_node], name=fx_node.name
            )
        else:
            ir_node = matmul_node

        self._node_map[fx_node.name] = ir_node.name
        return ir_node

    def _handle_layer_norm(
        self,
        fx_node: fx.Node,
        ir_graph: Graph,
        module: nn.LayerNorm,
        inputs: List[Node],
    ) -> Node:
        """Handle nn.LayerNorm module."""
        attrs = {
            "normalized_shape": module.normalized_shape,
            "eps": module.eps,
        }

        # Add weight and bias as constants if present
        if module.weight is not None:
            weight = module.weight.detach().cpu().numpy()
            weight_node = ir_graph.create_constant(
                weight, tuple(module.weight.shape), DataType.from_torch(module.weight.dtype)
            )
            inputs.append(weight_node)

        if module.bias is not None:
            bias = module.bias.detach().cpu().numpy()
            bias_node = ir_graph.create_constant(
                bias, tuple(module.bias.shape), DataType.from_torch(module.bias.dtype)
            )
            inputs.append(bias_node)

        ir_node = ir_graph.create_op(OpType.LAYER_NORM, inputs, attrs, name=fx_node.name)
        self._node_map[fx_node.name] = ir_node.name
        return ir_node

    def _handle_conv2d(
        self,
        fx_node: fx.Node,
        ir_graph: Graph,
        module: nn.Conv2d,
        inputs: List[Node],
    ) -> Node:
        """Handle nn.Conv2d module."""
        # Add weight as constant
        weight = module.weight.detach().cpu().numpy()
        weight_node = ir_graph.create_constant(
            weight, tuple(module.weight.shape), DataType.from_torch(module.weight.dtype)
        )
        inputs.append(weight_node)

        attrs = {
            "stride": module.stride,
            "padding": module.padding,
            "dilation": module.dilation,
            "groups": module.groups,
        }

        # Add bias if present
        if module.bias is not None:
            bias = module.bias.detach().cpu().numpy()
            bias_node = ir_graph.create_constant(
                bias, tuple(module.bias.shape), DataType.from_torch(module.bias.dtype)
            )
            inputs.append(bias_node)
            attrs["has_bias"] = True

        ir_node = ir_graph.create_op(OpType.CONV2D, inputs, attrs, name=fx_node.name)
        self._node_map[fx_node.name] = ir_node.name
        return ir_node

    def _handle_output(self, fx_node: fx.Node, ir_graph: Graph) -> None:
        """Handle output node."""
        # Output node args contain the return values
        for arg in fx_node.args[0] if isinstance(fx_node.args[0], tuple) else [fx_node.args[0]]:
            if isinstance(arg, fx.Node) and arg.name in self._node_map:
                ir_name = self._node_map[arg.name]
                ir_node = ir_graph.get_node(ir_name)
                ir_graph.create_output(ir_node)

    def _get_input_nodes(self, args: tuple, ir_graph: Graph) -> List[Node]:
        """Get IR nodes corresponding to FX node arguments."""
        inputs = []
        for arg in args:
            if isinstance(arg, fx.Node):
                if arg.name in self._node_map:
                    ir_name = self._node_map[arg.name]
                    inputs.append(ir_graph.get_node(ir_name))
            elif isinstance(arg, (list, tuple)):
                # Handle nested arguments
                for item in arg:
                    if isinstance(item, fx.Node) and item.name in self._node_map:
                        ir_name = self._node_map[item.name]
                        inputs.append(ir_graph.get_node(ir_name))
        return inputs

    def _extract_attrs(self, fx_node: fx.Node, op_name: str) -> Dict[str, Any]:
        """Extract operation attributes from FX node."""
        attrs = {}

        # Handle specific operations
        if op_name in ("reshape", "view"):
            # Shape is usually in args after the tensor
            if len(fx_node.args) > 1:
                shape_args = fx_node.args[1:]
                if len(shape_args) == 1 and isinstance(shape_args[0], (list, tuple)):
                    attrs["shape"] = list(shape_args[0])
                else:
                    attrs["shape"] = [a for a in shape_args if isinstance(a, int)]

        elif op_name in ("transpose", "permute"):
            if len(fx_node.args) > 1:
                if op_name == "transpose":
                    # transpose takes two dimension indices
                    dim0 = fx_node.args[1] if len(fx_node.args) > 1 else 0
                    dim1 = fx_node.args[2] if len(fx_node.args) > 2 else 1
                    attrs["dim0"] = dim0
                    attrs["dim1"] = dim1
                else:
                    # permute takes a full permutation
                    perm = fx_node.args[1]
                    if isinstance(perm, (list, tuple)):
                        attrs["perm"] = list(perm)

        elif op_name in ("sum", "mean", "max", "min"):
            # Reduction axis
            if len(fx_node.args) > 1:
                attrs["axis"] = fx_node.args[1]
            if "keepdim" in fx_node.kwargs:
                attrs["keepdims"] = fx_node.kwargs["keepdim"]
            elif "keepdims" in fx_node.kwargs:
                attrs["keepdims"] = fx_node.kwargs["keepdims"]

        elif op_name == "softmax":
            if "dim" in fx_node.kwargs:
                attrs["axis"] = fx_node.kwargs["dim"]
            elif len(fx_node.args) > 1:
                attrs["axis"] = fx_node.args[1]

        elif op_name == "cat":
            if "dim" in fx_node.kwargs:
                attrs["axis"] = fx_node.kwargs["dim"]
            elif len(fx_node.args) > 1:
                attrs["axis"] = fx_node.args[1]

        # Add any remaining kwargs
        for key, value in fx_node.kwargs.items():
            if key not in attrs and not callable(value):
                attrs[key] = value

        return attrs


def import_from_torch(
    model: nn.Module,
    example_inputs: Tuple[torch.Tensor, ...],
    graph_name: str = "main",
    verbose: bool = False,
) -> Graph:
    """
    Convenience function to import a PyTorch model to NeuronLite IR.

    Args:
        model: PyTorch nn.Module to import
        example_inputs: Example input tensors for tracing
        graph_name: Name for the resulting graph
        verbose: Print debug information

    Returns:
        NeuronLite Graph representing the model
    """
    importer = TorchImporter(verbose=verbose)
    return importer.import_model(model, example_inputs, graph_name)
