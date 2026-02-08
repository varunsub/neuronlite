# NeuronLite: A Mini ML Compiler for Simulated Accelerators

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**NeuronLite** is a mini ML compiler that demonstrates the core concepts of compiling deep learning models for custom accelerators. It takes PyTorch models, converts them to an intermediate representation (IR), applies optimization passes, and generates executable code for a simulated tensor accelerator.

This project was built to demonstrate skills relevant to ML Compiler Engineering roles, similar to those on teams like AWS Neuron, Google XLA, or NVIDIA TensorRT.

## 🎯 Key Features

- **PyTorch Frontend**: Import models using `torch.fx` symbolic tracing
- **Graph-based IR**: Typed intermediate representation with comprehensive operation support
- **Optimization Passes**:
  - Constant folding
  - Dead code elimination
  - Operator fusion (elementwise chains, matmul+bias+activation)
  - Attention pattern recognition
- **Simulated Accelerator Backend**: Models hardware characteristics of tensor accelerators
- **Memory-Aware Scheduling**: ASAP, ALAP, and memory-aware scheduling policies
- **Code Generation**: Generates executable kernels with performance estimates
- **Execution Runtime**: Execute compiled models with profiling and benchmarking

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         PyTorch Model                           │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                     Frontend (torch.fx)                         │
│   • Symbolic tracing                                            │
│   • Operation mapping                                           │
│   • Type inference                                              │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│              Intermediate Representation (IR)                    │
│   • Graph: DAG of operations                                    │
│   • Node: Operation with inputs, outputs, attributes            │
│   • Types: TensorType, DataType, MemoryLayout                   │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Optimization Passes                          │
│   • Constant Folding: Evaluate constant expressions             │
│   • DCE: Remove unused operations                               │
│   • Operator Fusion: Combine ops into efficient kernels         │
│   • Attention Fusion: Optimize attention patterns               │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                         Backend                                  │
│   • Accelerator Model: Hardware characteristics                 │
│   • Scheduler: Operation ordering and memory planning           │
│   • Code Generator: Kernel generation with cost estimation      │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                   Compiled Model + Runtime                       │
│   • Execute compiled kernels                                    │
│   • Benchmark and profile                                       │
└─────────────────────────────────────────────────────────────────┘
```

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/varunsub/neuronlite.git
cd neuronlite

# Install in development mode
pip install -e ".[dev]"
```

### Basic Usage

```python
import torch
import torch.nn as nn
from neuronlite import compile_model

# Define a PyTorch model
class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

# Create and compile the model
model = SimpleNet()
example_input = torch.randn(1, 784)

compiled = compile_model(
    model,
    example_inputs=(example_input,),
    optimization_level=2,
    verbose=True
)

# Execute the compiled model
import numpy as np
test_input = np.random.randn(1, 784).astype(np.float32)
output = compiled.execute(test_input)

# Benchmark
results = compiled.benchmark(test_input, warmup=5, iterations=20)
print(f"Mean execution time: {results['mean_ms']:.3f} ms")
```

## 📁 Project Structure

```
neuronlite/
├── neuronlite/
│   ├── __init__.py           # Public API
│   ├── compiler.py           # Main Compiler class
│   ├── ir/                   # Intermediate Representation
│   │   ├── types.py          # Type system (TensorType, DataType)
│   │   ├── node.py           # Node class and OpType enum
│   │   └── graph.py          # Graph class (DAG representation)
│   ├── frontend/             # Model importers
│   │   └── torch_importer.py # PyTorch → IR conversion
│   ├── passes/               # Optimization passes
│   │   ├── base.py           # Pass base classes
│   │   ├── constant_folding.py
│   │   ├── dead_code_elimination.py
│   │   ├── operator_fusion.py
│   │   └── pass_manager.py   # Pass orchestration
│   ├── backend/              # Code generation
│   │   ├── accelerator.py    # Hardware model
│   │   ├── scheduler.py      # Operation scheduling
│   │   └── codegen.py        # Kernel generation
│   └── runtime/              # Execution engine
│       └── executor.py       # Compiled model execution
├── tests/                    # Comprehensive test suite
├── examples/                 # Usage examples
├── pyproject.toml           # Package configuration
└── README.md
```

## 🔧 Optimization Passes

### Constant Folding

Evaluates operations with constant inputs at compile time:

```
Before:
  const_1 = CONSTANT([1, 2, 3])
  const_2 = CONSTANT([4, 5, 6])
  add_1 = ADD(const_1, const_2)

After:
  const_3 = CONSTANT([5, 7, 9])
```

### Dead Code Elimination

Removes operations whose outputs are never used:

```
Before:
  input = PLACEHOLDER()
  dead_op = RELU(input)      # Never used
  used_op = SIGMOID(input)
  output = OUTPUT(used_op)

After:
  input = PLACEHOLDER()
  used_op = SIGMOID(input)
  output = OUTPUT(used_op)
```

### Operator Fusion

Combines multiple operations into single efficient kernels:

```
Before:
  x = MATMUL(input, weight)
  y = ADD(x, bias)
  z = RELU(y)

After:
  z = FUSED_MATMUL_BIAS_RELU(input, weight, bias)
```

## 🖥️ Simulated Accelerator

The accelerator model simulates hardware similar to AWS Inferentia/Trainium:

| Parameter | Default Value |
|-----------|---------------|
| Compute Units | 2 |
| FP16 TFLOPS | 96 per unit |
| HBM Size | 32 GB |
| HBM Bandwidth | 820 GB/s |
| SRAM per Unit | 24 MB |
| Tile Dimensions | 128×128×64 |

## 📊 Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=neuronlite --cov-report=term-missing

# Run specific test file
pytest tests/test_compiler.py -v
```

## 📚 Examples

### Basic Neural Network
```bash
python examples/basic_usage.py
```

### Transformer Model
```bash
python examples/transformer_compilation.py
```

## 🎓 Learning Resources

This project demonstrates concepts covered in:
- [MLIR: Multi-Level IR Compiler Framework](https://mlir.llvm.org/)
- [TVM: End to End Compilation](https://tvm.apache.org/)
- [XLA: Optimizing Compiler for ML](https://www.tensorflow.org/xla)
- [Triton: GPU Programming Language](https://triton-lang.org/)

## 🛠️ Skills Demonstrated

This project showcases the following skills relevant to ML Compiler Engineering:

| Skill | Implementation |
|-------|----------------|
| **Compiler Architecture** | Multi-stage pipeline (frontend → IR → passes → backend) |
| **IR Design** | Typed, graph-based representation with comprehensive ops |
| **Graph Optimizations** | Constant folding, DCE, operator fusion |
| **Framework Integration** | PyTorch model import via torch.fx |
| **Hardware Modeling** | Simulated accelerator with realistic parameters |
| **Memory Management** | Allocation planning, scheduling policies |
| **Code Generation** | Kernel generation with cost estimation |
| **Software Engineering** | Modular design, comprehensive testing, documentation |

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Contact

Varun Subramanyan - varun.subramanyan@gmail.com

---

*Built as a portfolio project demonstrating ML compiler engineering skills.*
