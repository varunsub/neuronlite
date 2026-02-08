"""
Basic Usage Example for NeuronLite ML Compiler

This example demonstrates how to:
1. Define a PyTorch model
2. Compile it with NeuronLite
3. Execute the compiled model
4. Benchmark performance
"""

import torch
import torch.nn as nn
import numpy as np

from neuronlite import compile_model


# Define a simple neural network
class SimpleNN(nn.Module):
    """A simple feedforward neural network."""

    def __init__(self, input_size=784, hidden_size=256, output_size=10):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


def main():
    print("=" * 60)
    print("NeuronLite ML Compiler - Basic Usage Example")
    print("=" * 60)

    # Create model
    model = SimpleNN(input_size=784, hidden_size=256, output_size=10)
    model.eval()
    print(f"\n1. Created model: {model.__class__.__name__}")

    # Create example input for tracing
    batch_size = 1
    example_input = torch.randn(batch_size, 784)
    print(f"   Input shape: {example_input.shape}")

    # Compile the model
    print("\n2. Compiling model...")
    compiled = compile_model(
        model,
        example_inputs=(example_input,),
        optimization_level=2,
        verbose=True,
    )

    # Print model summary
    print("\n3. Compiled Model Summary:")
    print(compiled.summary())

    # Execute the compiled model
    print("\n4. Executing compiled model...")
    test_input = np.random.randn(batch_size, 784).astype(np.float32)
    output = compiled.execute(test_input)
    print(f"   Output shape: {output.shape}")
    print(f"   Output sample: {output[0, :5]}...")

    # Compare with PyTorch
    print("\n5. Comparing with PyTorch output...")
    with torch.no_grad():
        torch_output = model(torch.from_numpy(test_input)).numpy()

    print(f"   PyTorch output: {torch_output[0, :5]}...")
    print(f"   Shapes match: {output.shape == torch_output.shape}")

    # Benchmark
    print("\n6. Benchmarking...")
    benchmark_input = np.random.randn(32, 784).astype(np.float32)  # Larger batch
    results = compiled.benchmark(benchmark_input, warmup=5, iterations=20)
    print(f"   Mean time: {results['mean_ms']:.3f} ms")
    print(f"   Std dev: {results['std_ms']:.3f} ms")
    print(f"   Min time: {results['min_ms']:.3f} ms")
    print(f"   Max time: {results['max_ms']:.3f} ms")

    # Profile single execution
    print("\n7. Profiling single execution...")
    stats = compiled.profile(test_input)
    print(stats.summary())

    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
