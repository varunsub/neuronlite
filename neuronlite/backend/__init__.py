"""
Backend module for NeuronLite.

Provides code generation and scheduling for the target accelerator.
"""

from neuronlite.backend.accelerator import (
    AcceleratorConfig,
    AcceleratorModel,
    ComputeUnit,
    MemoryType,
    MemoryConfig,
    KernelDescriptor,
    DEFAULT_ACCELERATOR,
)
from neuronlite.backend.codegen import (
    CodeGenerator,
    CompiledKernel,
    CompiledProgram,
)
from neuronlite.backend.scheduler import (
    Scheduler,
    Schedule,
    ScheduledOp,
    SchedulePolicy,
)

__all__ = [
    # Accelerator model
    "AcceleratorConfig",
    "AcceleratorModel",
    "ComputeUnit",
    "MemoryType",
    "MemoryConfig",
    "KernelDescriptor",
    "DEFAULT_ACCELERATOR",
    # Code generation
    "CodeGenerator",
    "CompiledKernel",
    "CompiledProgram",
    # Scheduling
    "Scheduler",
    "Schedule",
    "ScheduledOp",
    "SchedulePolicy",
]
