"""
Main Compiler class for NeuronLite.

Orchestrates the complete compilation pipeline from PyTorch models
to executable code for the simulated accelerator.
"""

from typing import Any, Dict, List, Optional, Tuple
import time
import numpy as np

from neuronlite.ir.graph import Graph
from neuronlite.ir.node import OpType
from neuronlite.frontend.torch_importer import TorchImporter
from neuronlite.passes.pass_manager import PassManager, create_default_pass_pipeline
from neuronlite.backend.codegen import CodeGenerator
from neuronlite.backend.accelerator import AcceleratorConfig, DEFAULT_ACCELERATOR
from neuronlite.runtime.executor import CompiledModel


class CompilationResult:
    """Result of a compilation, including timing and statistics."""

    def __init__(
        self,
        compiled_model: CompiledModel,
        original_graph: Graph,
        optimized_graph: Graph,
        compilation_time_ms: float,
        pass_stats: Optional[Any] = None,
    ):
        self.compiled_model = compiled_model
        self.original_graph = original_graph
        self.optimized_graph = optimized_graph
        self.compilation_time_ms = compilation_time_ms
        self.pass_stats = pass_stats

    def summary(self) -> str:
        """Return a summary of compilation results."""
        lines = ["Compilation Results:"]
        lines.append(f"  Compilation time: {self.compilation_time_ms:.2f} ms")
        lines.append(f"  Original nodes: {self.original_graph.num_nodes}")
        lines.append(f"  Optimized nodes: {self.optimized_graph.num_nodes}")
        reduction = (
            1 - self.optimized_graph.num_nodes / max(self.original_graph.num_nodes, 1)
        ) * 100
        lines.append(f"  Node reduction: {reduction:.1f}%")
        lines.append(f"  Kernels generated: {len(self.compiled_model.program.kernels)}")
        return "\n".join(lines)


class Compiler:
    """
    Main compiler class for NeuronLite.

    The compiler performs the following stages:
    1. Frontend: Import model from PyTorch
    2. Optimization: Apply optimization passes
    3. Backend: Generate code for target accelerator
    4. Package: Create executable CompiledModel

    Example usage:
        >>> compiler = Compiler(optimization_level=2, verbose=True)
        >>> model = torch.nn.Linear(10, 5)
        >>> compiled = compiler.compile(model, (torch.randn(1, 10),))
        >>> result = compiled.execute(torch.randn(1, 10))
    """

    def __init__(
        self,
        optimization_level: int = 2,
        target: str = "accelerator",
        accelerator_config: Optional[AcceleratorConfig] = None,
        verbose: bool = False,
    ):
        """
        Initialize the compiler.

        Args:
            optimization_level: 0-3, higher = more aggressive optimization
            target: Target backend ("accelerator" or "reference")
            accelerator_config: Custom accelerator configuration
            verbose: Print compilation progress
        """
        self.optimization_level = optimization_level
        self.target = target
        self.accelerator_config = accelerator_config or DEFAULT_ACCELERATOR
        self.verbose = verbose

        # Initialize components
        self._importer = TorchImporter(verbose=verbose)
        self._pass_manager = create_default_pass_pipeline(optimization_level)
        if verbose:
            self._pass_manager.verbose = True
        self._codegen = CodeGenerator(
            accelerator=self.accelerator_config, verbose=verbose
        )

    def compile(
        self,
        model,
        example_inputs: Tuple,
        graph_name: str = "main",
    ) -> CompiledModel:
        """
        Compile a PyTorch model.

        Args:
            model: PyTorch nn.Module to compile
            example_inputs: Tuple of example input tensors for tracing
            graph_name: Name for the compiled graph

        Returns:
            CompiledModel ready for execution
        """
        start_time = time.time()

        if self.verbose:
            print("=" * 60)
            print(f"NeuronLite Compiler v0.1.0")
            print(f"Compiling model: {type(model).__name__}")
            print("=" * 60)

        # Stage 1: Frontend - Import from PyTorch
        if self.verbose:
            print("\n[1/3] Frontend: Importing from PyTorch...")

        graph = self._importer.import_model(model, example_inputs, graph_name)
        original_graph = graph.clone()

        if self.verbose:
            print(f"  Imported {graph.num_nodes} nodes")
            print(f"  Inputs: {graph.num_inputs}, Outputs: {graph.num_outputs}")

        # Stage 2: Optimization - Apply passes
        if self.verbose:
            print(f"\n[2/3] Optimization: Running {len(self._pass_manager)} passes...")

        pass_stats = self._pass_manager.run(graph)

        if self.verbose:
            print(f"  Optimized to {graph.num_nodes} nodes")
            if pass_stats.total_changes > 0:
                print(f"  Total transformations: {pass_stats.total_changes}")

        # Stage 3: Backend - Generate code
        if self.verbose:
            print("\n[3/3] Backend: Generating accelerator code...")

        program = self._codegen.generate(graph)

        if self.verbose:
            print(f"  Generated {len(program.kernels)} kernels")
            print(f"  Estimated memory: {program.total_memory_bytes / 1e6:.2f} MB")

        # Extract constants from the graph
        constants = self._extract_constants(graph)

        # Get input/output names
        input_names = [node.name for node in graph.inputs]
        output_names = [node.inputs[0] for node in graph.outputs]

        compiled_model = CompiledModel(
            graph=graph,
            program=program,
            input_names=input_names,
            output_names=output_names,
            constants=constants,
        )

        compilation_time = (time.time() - start_time) * 1000

        if self.verbose:
            print("\n" + "=" * 60)
            print(f"Compilation completed in {compilation_time:.2f} ms")
            print("=" * 60)

        return compiled_model

    def compile_with_result(
        self,
        model,
        example_inputs: Tuple,
        graph_name: str = "main",
    ) -> CompilationResult:
        """
        Compile and return detailed compilation results.

        Same as compile() but returns additional compilation metadata.
        """
        start_time = time.time()

        # Import
        graph = self._importer.import_model(model, example_inputs, graph_name)
        original_graph = graph.clone()

        # Optimize
        pass_stats = self._pass_manager.run(graph)

        # Generate
        program = self._codegen.generate(graph)
        constants = self._extract_constants(graph)

        input_names = [node.name for node in graph.inputs]
        output_names = [node.inputs[0] for node in graph.outputs]

        compiled_model = CompiledModel(
            graph=graph,
            program=program,
            input_names=input_names,
            output_names=output_names,
            constants=constants,
        )

        compilation_time = (time.time() - start_time) * 1000

        return CompilationResult(
            compiled_model=compiled_model,
            original_graph=original_graph,
            optimized_graph=graph,
            compilation_time_ms=compilation_time,
            pass_stats=pass_stats,
        )

    def _extract_constants(self, graph: Graph) -> Dict[str, np.ndarray]:
        """Extract constant values from the graph."""
        constants = {}
        for node in graph.nodes():
            if node.op == OpType.CONSTANT:
                value = node.attrs.get("value")
                if value is not None:
                    constants[node.name] = np.asarray(value)
        return constants


def compile_model(
    model,
    example_inputs: Tuple,
    optimization_level: int = 2,
    target: str = "accelerator",
    verbose: bool = False,
) -> CompiledModel:
    """
    Convenience function to compile a PyTorch model.

    Args:
        model: PyTorch nn.Module to compile
        example_inputs: Tuple of example input tensors
        optimization_level: 0-3, higher = more optimization
        target: Target backend
        verbose: Print progress

    Returns:
        CompiledModel ready for execution
    """
    compiler = Compiler(
        optimization_level=optimization_level,
        target=target,
        verbose=verbose,
    )
    return compiler.compile(model, example_inputs)
