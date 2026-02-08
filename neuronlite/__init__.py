"""
NeuronLite: A Mini ML Compiler for Simulated Accelerators

This package demonstrates the core concepts of ML compilation:
- Frontend: Importing models from PyTorch
- IR: Graph-based intermediate representation
- Passes: Optimization transformations
- Backend: Code generation for simulated accelerator
- Runtime: Execution engine

Example usage:
    >>> import torch
    >>> from neuronlite import compile_model, execute
    >>>
    >>> # Define a simple model
    >>> class SimpleNet(torch.nn.Module):
    ...     def __init__(self):
    ...         super().__init__()
    ...         self.linear = torch.nn.Linear(10, 5)
    ...     def forward(self, x):
    ...         return torch.relu(self.linear(x))
    >>>
    >>> # Compile and execute
    >>> model = SimpleNet()
    >>> compiled = compile_model(model, example_inputs=(torch.randn(1, 10),))
    >>> result = execute(compiled, torch.randn(1, 10))
"""

__version__ = "0.1.0"
__author__ = "Varun Subramanyan"

from neuronlite.ir.graph import Graph
from neuronlite.ir.node import Node, OpType
from neuronlite.frontend.torch_importer import import_from_torch
from neuronlite.passes.pass_manager import PassManager
from neuronlite.backend.codegen import CodeGenerator
from neuronlite.runtime.executor import Executor


def compile_model(
    model,
    example_inputs: tuple,
    optimization_level: int = 2,
    target: str = "accelerator",
    verbose: bool = False,
) -> "CompiledModel":
    """
    Compile a PyTorch model to optimized accelerator code.

    Args:
        model: A PyTorch nn.Module
        example_inputs: Tuple of example input tensors for tracing
        optimization_level: 0=none, 1=basic, 2=full optimizations
        target: Target backend ("accelerator" or "reference")
        verbose: Print compilation stages

    Returns:
        CompiledModel object ready for execution
    """
    from neuronlite.compiler import Compiler

    compiler = Compiler(
        optimization_level=optimization_level,
        target=target,
        verbose=verbose,
    )
    return compiler.compile(model, example_inputs)


def execute(compiled_model, *inputs):
    """Execute a compiled model with the given inputs."""
    return compiled_model.execute(*inputs)


__all__ = [
    "Graph",
    "Node",
    "OpType",
    "import_from_torch",
    "PassManager",
    "CodeGenerator",
    "Executor",
    "compile_model",
    "execute",
]
