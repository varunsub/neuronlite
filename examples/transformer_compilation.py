"""
Transformer Model Compilation Example for NeuronLite

This example demonstrates compiling a transformer-like model,
showcasing the compiler's ability to handle attention patterns
and complex operations common in modern ML models.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from neuronlite import compile_model
from neuronlite.compiler import Compiler


class MultiHeadAttention(nn.Module):
    """Simplified multi-head attention module."""

    def __init__(self, d_model=64, n_heads=4):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.out_linear = nn.Linear(d_model, d_model)

    def forward(self, x):
        batch_size, seq_len, _ = x.shape

        # Linear projections
        q = self.q_linear(x)
        k = self.k_linear(x)
        v = self.v_linear(x)

        # Reshape for multi-head attention
        q = q.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.d_k**0.5)
        attn = F.softmax(scores, dim=-1)
        context = torch.matmul(attn, v)

        # Reshape and project output
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return self.out_linear(context)


class TransformerBlock(nn.Module):
    """A single transformer block with attention and FFN."""

    def __init__(self, d_model=64, n_heads=4, d_ff=256):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, n_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        # Self-attention with residual
        attn_out = self.attention(x)
        x = self.norm1(x + attn_out)

        # FFN with residual
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)

        return x


class SmallTransformer(nn.Module):
    """A small transformer model for demonstration."""

    def __init__(self, d_model=64, n_heads=4, n_layers=2, d_ff=256, n_classes=10):
        super().__init__()
        self.embedding = nn.Linear(d_model, d_model)  # Simplified
        self.layers = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        )
        self.classifier = nn.Linear(d_model, n_classes)

    def forward(self, x):
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x)
        # Global average pooling
        x = x.mean(dim=1)
        return self.classifier(x)


def analyze_compilation(model, example_input, name="Model"):
    """Analyze compilation at different optimization levels."""
    print(f"\n{'='*60}")
    print(f"Analyzing: {name}")
    print(f"{'='*60}")

    for opt_level in [0, 1, 2]:
        compiler = Compiler(optimization_level=opt_level, verbose=False)
        result = compiler.compile_with_result(model, (example_input,))

        print(f"\nOptimization Level {opt_level}:")
        print(f"  Compilation time: {result.compilation_time_ms:.2f} ms")
        print(f"  Original nodes: {result.original_graph.num_nodes}")
        print(f"  Optimized nodes: {result.optimized_graph.num_nodes}")
        print(f"  Kernels: {len(result.compiled_model.program.kernels)}")

        reduction = (
            1 - result.optimized_graph.num_nodes / max(result.original_graph.num_nodes, 1)
        ) * 100
        print(f"  Node reduction: {reduction:.1f}%")


def main():
    print("=" * 60)
    print("NeuronLite - Transformer Model Compilation Example")
    print("=" * 60)

    # Create a small transformer
    d_model = 64
    seq_len = 16
    batch_size = 2

    model = SmallTransformer(d_model=d_model, n_heads=4, n_layers=2)
    model.eval()

    print(f"\nModel: SmallTransformer")
    print(f"  d_model: {d_model}")
    print(f"  n_heads: 4")
    print(f"  n_layers: 2")

    # Example input
    example_input = torch.randn(batch_size, seq_len, d_model)
    print(f"\nInput shape: {example_input.shape}")

    # Analyze compilation at different optimization levels
    analyze_compilation(model, example_input, "SmallTransformer")

    # Full compilation with verbose output
    print("\n" + "=" * 60)
    print("Full Compilation (Level 2)")
    print("=" * 60)

    compiled = compile_model(
        model,
        example_inputs=(example_input,),
        optimization_level=2,
        verbose=True,
    )

    # Test execution
    print("\n" + "=" * 60)
    print("Execution Test")
    print("=" * 60)

    test_input = np.random.randn(batch_size, seq_len, d_model).astype(np.float32)

    # Compiled execution
    compiled_output = compiled.execute(test_input)
    print(f"\nCompiled output shape: {compiled_output.shape}")

    # PyTorch execution
    with torch.no_grad():
        torch_output = model(torch.from_numpy(test_input)).numpy()
    print(f"PyTorch output shape: {torch_output.shape}")

    # Benchmark
    print("\n" + "=" * 60)
    print("Benchmark")
    print("=" * 60)

    results = compiled.benchmark(test_input, warmup=3, iterations=10)
    print(f"\nExecution time: {results['mean_ms']:.3f} ± {results['std_ms']:.3f} ms")

    # Show kernel breakdown
    print("\n" + "=" * 60)
    print("Kernel Analysis")
    print("=" * 60)

    print(f"\nTotal kernels: {len(compiled.program.kernels)}")
    print("\nTop kernels by estimated cycles:")

    sorted_kernels = sorted(
        compiled.program.kernels,
        key=lambda k: k.descriptor.estimated_cycles,
        reverse=True,
    )

    for i, kernel in enumerate(sorted_kernels[:10]):
        print(f"  {i+1}. {kernel.descriptor.name}")
        print(f"     Op: {kernel.descriptor.operation}")
        print(f"     Cycles: {kernel.descriptor.estimated_cycles}")
        if kernel.descriptor.fused_ops:
            print(f"     Fused: {kernel.descriptor.fused_ops}")

    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
