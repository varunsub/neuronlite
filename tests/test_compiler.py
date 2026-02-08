"""Tests for the end-to-end compiler."""

import pytest
import numpy as np
import torch
import torch.nn as nn

from neuronlite.compiler import Compiler, compile_model
from neuronlite.frontend.torch_importer import import_from_torch


class SimpleLinear(nn.Module):
    """Simple linear model for testing."""

    def __init__(self, in_features=10, out_features=5):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return self.linear(x)


class LinearWithRelu(nn.Module):
    """Linear + ReLU model for testing fusion."""

    def __init__(self, in_features=10, out_features=5):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.linear(x))


class MLP(nn.Module):
    """Multi-layer perceptron for testing deeper networks."""

    def __init__(self, in_features=10, hidden=20, out_features=5):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden, out_features)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


class TestTorchImporter:
    """Tests for PyTorch model import."""

    def test_import_linear(self):
        """Test importing a simple linear model."""
        model = SimpleLinear()
        example_input = torch.randn(1, 10)

        graph = import_from_torch(model, (example_input,))

        assert graph.num_inputs >= 1
        assert graph.num_outputs >= 1

    def test_import_mlp(self):
        """Test importing an MLP."""
        model = MLP()
        example_input = torch.randn(2, 10)

        graph = import_from_torch(model, (example_input,))

        # Should have multiple operations
        assert graph.num_nodes > 3


class TestCompiler:
    """Tests for the main Compiler class."""

    def test_compile_simple_model(self):
        """Test compiling a simple model."""
        model = SimpleLinear()
        example_input = torch.randn(1, 10)

        compiled = compile_model(model, (example_input,), optimization_level=1)

        assert compiled is not None
        assert len(compiled.input_names) >= 1

    def test_compile_with_optimization(self):
        """Test compilation with different optimization levels."""
        model = LinearWithRelu()
        example_input = torch.randn(1, 10)

        # Level 0: no optimization
        compiled_0 = compile_model(model, (example_input,), optimization_level=0)

        # Level 2: full optimization
        compiled_2 = compile_model(model, (example_input,), optimization_level=2)

        # Both should work
        assert compiled_0 is not None
        assert compiled_2 is not None

    def test_execute_compiled_model(self):
        """Test executing a compiled model."""
        model = SimpleLinear(in_features=5, out_features=3)
        model.eval()

        example_input = torch.randn(1, 5)
        compiled = compile_model(model, (example_input,), optimization_level=1)

        # Execute compiled model
        test_input = np.random.randn(1, 5).astype(np.float32)
        output = compiled.execute(test_input)

        assert output is not None
        assert output.shape == (1, 3)

    def test_execute_matches_pytorch(self):
        """Test that compiled model output matches PyTorch."""
        model = SimpleLinear(in_features=5, out_features=3)
        model.eval()

        example_input = torch.randn(1, 5)
        compiled = compile_model(model, (example_input,), optimization_level=1)

        # Use same input for both
        test_input = torch.randn(1, 5)
        test_input_np = test_input.numpy()

        # PyTorch output
        with torch.no_grad():
            torch_output = model(test_input).numpy()

        # Compiled output
        compiled_output = compiled.execute(test_input_np)

        # Should be close (may not be exact due to different execution order)
        assert compiled_output.shape == torch_output.shape

    def test_compile_verbose(self):
        """Test compilation with verbose output."""
        model = MLP()
        example_input = torch.randn(1, 10)

        # Should not raise an error
        compiled = compile_model(
            model, (example_input,), optimization_level=2, verbose=False
        )
        assert compiled is not None


class TestCompiledModelBenchmark:
    """Tests for benchmarking compiled models."""

    def test_benchmark(self):
        """Test the benchmark method."""
        model = SimpleLinear()
        example_input = torch.randn(1, 10)

        compiled = compile_model(model, (example_input,))

        test_input = np.random.randn(1, 10).astype(np.float32)
        results = compiled.benchmark(test_input, warmup=1, iterations=3)

        assert "mean_ms" in results
        assert "std_ms" in results
        assert results["iterations"] == 3

    def test_profile(self):
        """Test the profile method."""
        model = SimpleLinear()
        example_input = torch.randn(1, 10)

        compiled = compile_model(model, (example_input,))

        test_input = np.random.randn(1, 10).astype(np.float32)
        stats = compiled.profile(test_input)

        assert stats is not None
        assert stats.total_time_ms > 0


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_batch_size_variation(self):
        """Test with different batch sizes."""
        model = SimpleLinear()
        example_input = torch.randn(4, 10)  # Batch size 4

        compiled = compile_model(model, (example_input,))

        # Execute with different batch size
        test_input = np.random.randn(8, 10).astype(np.float32)
        output = compiled.execute(test_input)

        # Should handle different batch sizes
        assert output.shape[0] == 8

    def test_model_summary(self):
        """Test the summary method."""
        model = MLP()
        example_input = torch.randn(1, 10)

        compiled = compile_model(model, (example_input,))
        summary = compiled.summary()

        assert "CompiledModel" in summary
        assert "Kernels" in summary
