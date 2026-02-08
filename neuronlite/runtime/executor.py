"""
Runtime Executor for NeuronLite.

Executes compiled programs on the simulated accelerator.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
import time
import numpy as np

from neuronlite.ir.graph import Graph
from neuronlite.ir.node import OpType
from neuronlite.backend.codegen import CompiledProgram, CompiledKernel


@dataclass
class ExecutionStats:
    """Statistics from executing a compiled program."""

    total_time_ms: float = 0.0
    kernel_times_ms: Dict[str, float] = field(default_factory=dict)
    memory_peak_bytes: int = 0
    num_kernels_executed: int = 0

    def summary(self) -> str:
        """Return a human-readable summary."""
        lines = ["Execution Statistics:"]
        lines.append(f"  Total time: {self.total_time_ms:.3f} ms")
        lines.append(f"  Kernels executed: {self.num_kernels_executed}")
        lines.append(f"  Peak memory: {self.memory_peak_bytes / 1e6:.2f} MB")

        if self.kernel_times_ms:
            lines.append("  Kernel times:")
            sorted_kernels = sorted(
                self.kernel_times_ms.items(), key=lambda x: -x[1]
            )
            for name, time_ms in sorted_kernels[:5]:  # Top 5
                lines.append(f"    {name}: {time_ms:.3f} ms")

        return "\n".join(lines)


class Executor:
    """
    Executes compiled programs.

    The executor:
    1. Manages tensor memory
    2. Executes kernels in order
    3. Handles data movement
    4. Collects execution statistics
    """

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self._tensor_storage: Dict[str, np.ndarray] = {}
        self._stats: Optional[ExecutionStats] = None

    def execute(
        self,
        program: CompiledProgram,
        inputs: Dict[str, np.ndarray],
        collect_stats: bool = True,
    ) -> Tuple[Dict[str, np.ndarray], Optional[ExecutionStats]]:
        """
        Execute a compiled program.

        Args:
            program: Compiled program to execute
            inputs: Dictionary mapping input names to numpy arrays
            collect_stats: Whether to collect execution statistics

        Returns:
            Tuple of (outputs dict, optional stats)
        """
        start_time = time.time()

        # Initialize storage with inputs
        self._tensor_storage.clear()
        self._tensor_storage.update(inputs)

        stats = ExecutionStats() if collect_stats else None

        if self.verbose:
            print(f"Executing program: {program.name}")
            print(f"  Inputs: {list(inputs.keys())}")

        # Execute kernels in order
        for kernel_idx in program.execution_order:
            kernel = program.kernels[kernel_idx]
            self._execute_kernel(kernel, stats)

        # Collect outputs
        outputs = {}
        for kernel in program.kernels:
            for output_name, _ in kernel.output_specs:
                if output_name in self._tensor_storage:
                    outputs[output_name] = self._tensor_storage[output_name]

        if stats:
            stats.total_time_ms = (time.time() - start_time) * 1000
            stats.num_kernels_executed = len(program.execution_order)
            stats.memory_peak_bytes = sum(
                arr.nbytes for arr in self._tensor_storage.values()
            )

        if self.verbose:
            print(f"  Outputs: {list(outputs.keys())}")
            if stats:
                print(f"  Total time: {stats.total_time_ms:.3f} ms")

        return outputs, stats

    def _execute_kernel(
        self, kernel: CompiledKernel, stats: Optional[ExecutionStats]
    ) -> None:
        """Execute a single kernel."""
        kernel_start = time.time()

        # Gather inputs
        kernel_inputs = {}
        for input_name, _ in kernel.input_specs:
            if input_name in self._tensor_storage:
                kernel_inputs[input_name] = self._tensor_storage[input_name]
            else:
                if self.verbose:
                    print(f"Warning: Missing input {input_name} for kernel {kernel.descriptor.name}")

        # Execute kernel
        outputs = kernel.execute(kernel_inputs)

        # Store outputs
        self._tensor_storage.update(outputs)

        # Record stats
        if stats:
            kernel_time_ms = (time.time() - kernel_start) * 1000
            stats.kernel_times_ms[kernel.descriptor.name] = kernel_time_ms


class CompiledModel:
    """
    A compiled model ready for inference.

    Wraps the compilation result and provides a simple interface
    for running inference.
    """

    def __init__(
        self,
        graph: Graph,
        program: CompiledProgram,
        input_names: List[str],
        output_names: List[str],
        constants: Dict[str, np.ndarray],
    ):
        self.graph = graph
        self.program = program
        self.input_names = input_names
        self.output_names = output_names
        self.constants = constants
        self._executor = Executor()

    def execute(self, *args, **kwargs) -> Union[np.ndarray, Tuple[np.ndarray, ...]]:
        """
        Execute the compiled model.

        Args:
            *args: Positional input tensors (in order of input_names)
            **kwargs: Named input tensors

        Returns:
            Output tensor(s)
        """
        # Build inputs dict
        inputs = dict(self.constants)

        # Add positional args
        for i, arg in enumerate(args):
            if i < len(self.input_names):
                name = self.input_names[i]
                inputs[name] = self._to_numpy(arg)

        # Add keyword args
        for name, value in kwargs.items():
            inputs[name] = self._to_numpy(value)

        # Execute
        outputs, _ = self._executor.execute(self.program, inputs)

        # Return outputs
        result_values = []
        for name in self.output_names:
            # Find the output in the results
            for key, value in outputs.items():
                if key == name or key.startswith(name):
                    result_values.append(value)
                    break

        if len(result_values) == 1:
            return result_values[0]
        return tuple(result_values)

    def _to_numpy(self, x: Any) -> np.ndarray:
        """Convert input to numpy array."""
        if isinstance(x, np.ndarray):
            return x

        # Try converting from PyTorch tensor
        if hasattr(x, "detach") and hasattr(x, "cpu") and hasattr(x, "numpy"):
            return x.detach().cpu().numpy()

        return np.asarray(x)

    def benchmark(
        self, *args, warmup: int = 3, iterations: int = 10, **kwargs
    ) -> Dict[str, float]:
        """
        Benchmark the compiled model.

        Args:
            *args: Input tensors
            warmup: Number of warmup iterations
            iterations: Number of benchmark iterations
            **kwargs: Named input tensors

        Returns:
            Dictionary with timing statistics
        """
        # Build inputs
        inputs = dict(self.constants)
        for i, arg in enumerate(args):
            if i < len(self.input_names):
                inputs[self.input_names[i]] = self._to_numpy(arg)
        inputs.update({k: self._to_numpy(v) for k, v in kwargs.items()})

        # Warmup
        for _ in range(warmup):
            self._executor.execute(self.program, inputs, collect_stats=False)

        # Benchmark
        times = []
        for _ in range(iterations):
            start = time.time()
            self._executor.execute(self.program, inputs, collect_stats=False)
            times.append((time.time() - start) * 1000)

        return {
            "mean_ms": np.mean(times),
            "std_ms": np.std(times),
            "min_ms": np.min(times),
            "max_ms": np.max(times),
            "iterations": iterations,
        }

    def profile(self, *args, **kwargs) -> ExecutionStats:
        """
        Profile a single execution.

        Returns detailed timing information for each kernel.
        """
        inputs = dict(self.constants)
        for i, arg in enumerate(args):
            if i < len(self.input_names):
                inputs[self.input_names[i]] = self._to_numpy(arg)
        inputs.update({k: self._to_numpy(v) for k, v in kwargs.items()})

        _, stats = self._executor.execute(self.program, inputs, collect_stats=True)
        return stats

    def summary(self) -> str:
        """Return a summary of the compiled model."""
        lines = [f"CompiledModel: {self.graph.name}"]
        lines.append(f"  Inputs: {self.input_names}")
        lines.append(f"  Outputs: {self.output_names}")
        lines.append(f"  Kernels: {len(self.program.kernels)}")
        lines.append(f"  Est. memory: {self.program.total_memory_bytes / 1e6:.2f} MB")
        lines.append(f"  Est. cycles: {self.program.estimated_total_cycles}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()

    def __repr__(self) -> str:
        return f"CompiledModel(graph='{self.graph.name}', kernels={len(self.program.kernels)})"
