"""
Simulated Accelerator Model for NeuronLite.

This module defines a simplified model of a tensor accelerator,
similar to AWS Inferentia/Trainium, Google TPU, or other ML accelerators.

The accelerator model is used for:
1. Cost estimation during optimization
2. Memory planning and scheduling
3. Code generation constraints
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set
from enum import Enum, auto


class MemoryType(Enum):
    """Types of memory in the accelerator."""

    HBM = auto()  # High Bandwidth Memory (main memory)
    SRAM = auto()  # On-chip SRAM (scratchpad)
    REGISTERS = auto()  # Register file
    HOST = auto()  # Host CPU memory


@dataclass
class MemoryConfig:
    """Configuration for a memory level."""

    memory_type: MemoryType
    size_bytes: int
    bandwidth_gbps: float  # GB/s
    latency_cycles: int


@dataclass
class ComputeUnit:
    """A single compute unit (tensor core, systolic array cell, etc.)."""

    # FLOPS capability
    fp32_tflops: float = 0.0
    fp16_tflops: float = 0.0
    bf16_tflops: float = 0.0
    int8_tops: float = 0.0  # Tera-ops for int8

    # Supported operations
    supports_matmul: bool = True
    supports_conv: bool = True
    supports_elementwise: bool = True

    # Dimensions
    tile_m: int = 128  # Matrix tile M dimension
    tile_n: int = 128  # Matrix tile N dimension
    tile_k: int = 64  # Matrix tile K dimension


@dataclass
class AcceleratorConfig:
    """
    Configuration for the simulated ML accelerator.

    Models key characteristics of hardware like AWS Inferentia/Trainium.
    """

    name: str = "NeuronLiteAccelerator"

    # Compute configuration
    num_compute_units: int = 4
    compute_unit: ComputeUnit = field(default_factory=ComputeUnit)

    # Memory hierarchy
    hbm_size_gb: float = 16.0
    hbm_bandwidth_gbps: float = 400.0

    sram_size_mb: float = 32.0  # Per compute unit
    sram_bandwidth_gbps: float = 2000.0

    # Clock frequency (for cycle estimation)
    clock_mhz: int = 1000

    # DMA configuration
    max_dma_channels: int = 8
    dma_transfer_overhead_cycles: int = 100

    @property
    def total_fp16_tflops(self) -> float:
        """Total FP16 compute capability."""
        return self.num_compute_units * self.compute_unit.fp16_tflops

    @property
    def total_sram_mb(self) -> float:
        """Total SRAM across all compute units."""
        return self.num_compute_units * self.sram_size_mb


# Default accelerator configuration (similar to AWS Inferentia2)
DEFAULT_ACCELERATOR = AcceleratorConfig(
    name="DefaultAccelerator",
    num_compute_units=2,
    compute_unit=ComputeUnit(
        fp32_tflops=48.0,
        fp16_tflops=96.0,
        bf16_tflops=96.0,
        int8_tops=192.0,
        tile_m=128,
        tile_n=128,
        tile_k=64,
    ),
    hbm_size_gb=32.0,
    hbm_bandwidth_gbps=820.0,
    sram_size_mb=24.0,
    sram_bandwidth_gbps=4000.0,
    clock_mhz=1200,
)


class AcceleratorModel:
    """
    Model of the target accelerator for cost estimation and scheduling.

    Provides methods to estimate:
    - Compute cycles for operations
    - Memory transfer times
    - Whether operations fit in SRAM
    """

    def __init__(self, config: Optional[AcceleratorConfig] = None):
        self.config = config or DEFAULT_ACCELERATOR

    def estimate_matmul_cycles(
        self, m: int, n: int, k: int, dtype: str = "fp16"
    ) -> int:
        """
        Estimate cycles for a matrix multiplication.

        Args:
            m, n, k: Matrix dimensions (M x K) @ (K x N) -> (M x N)
            dtype: Data type ("fp32", "fp16", "bf16", "int8")

        Returns:
            Estimated cycles
        """
        cu = self.config.compute_unit

        # Get TFLOPS for data type
        if dtype == "fp32":
            tflops = cu.fp32_tflops
        elif dtype == "fp16":
            tflops = cu.fp16_tflops
        elif dtype == "bf16":
            tflops = cu.bf16_tflops
        elif dtype == "int8":
            tflops = cu.int8_tops
        else:
            tflops = cu.fp16_tflops  # Default

        # Total operations: 2 * M * N * K (multiply-add)
        total_flops = 2 * m * n * k

        # FLOPS per cycle
        flops_per_cycle = (tflops * 1e12) / (self.config.clock_mhz * 1e6)

        # Number of tiles
        num_tiles_m = (m + cu.tile_m - 1) // cu.tile_m
        num_tiles_n = (n + cu.tile_n - 1) // cu.tile_n
        num_tiles_k = (k + cu.tile_k - 1) // cu.tile_k

        # Cycles for compute (simplified model)
        compute_cycles = int(total_flops / flops_per_cycle)

        # Add overhead for tiling
        tile_overhead = num_tiles_m * num_tiles_n * num_tiles_k * 10

        return compute_cycles + tile_overhead

    def estimate_elementwise_cycles(self, num_elements: int, dtype: str = "fp16") -> int:
        """Estimate cycles for an elementwise operation."""
        # Elementwise is typically memory-bound
        bytes_per_element = 2 if dtype in ("fp16", "bf16") else 4

        # Read + write
        total_bytes = 2 * num_elements * bytes_per_element

        # Time based on bandwidth
        transfer_time_ns = total_bytes / (self.config.hbm_bandwidth_gbps * 1e9 / 1e9)
        cycles = int(transfer_time_ns * self.config.clock_mhz)

        return max(cycles, num_elements // 1000)  # Minimum cycles

    def estimate_memory_transfer_cycles(
        self, size_bytes: int, src: MemoryType, dst: MemoryType
    ) -> int:
        """Estimate cycles for a memory transfer."""
        # Get bandwidth for the transfer
        if src == MemoryType.HBM or dst == MemoryType.HBM:
            bandwidth = self.config.hbm_bandwidth_gbps
        else:
            bandwidth = self.config.sram_bandwidth_gbps

        # Calculate transfer time
        transfer_time_ns = size_bytes / (bandwidth * 1e9 / 1e9)
        cycles = int(transfer_time_ns * self.config.clock_mhz)

        # Add DMA overhead
        return cycles + self.config.dma_transfer_overhead_cycles

    def fits_in_sram(self, size_bytes: int) -> bool:
        """Check if data fits in SRAM."""
        sram_bytes = self.config.sram_size_mb * 1024 * 1024
        return size_bytes <= sram_bytes

    def get_optimal_tile_size(self, m: int, n: int, k: int) -> tuple:
        """
        Determine optimal tile sizes for a matmul operation.

        Considers:
        - Hardware tile dimensions
        - SRAM capacity
        - Memory alignment
        """
        cu = self.config.compute_unit
        sram_bytes = self.config.sram_size_mb * 1024 * 1024

        # Start with hardware tile sizes
        tile_m = min(cu.tile_m, m)
        tile_n = min(cu.tile_n, n)
        tile_k = min(cu.tile_k, k)

        # Adjust for SRAM capacity
        # Need space for: A tile (tile_m x tile_k) + B tile (tile_k x tile_n) + C tile (tile_m x tile_n)
        bytes_per_element = 2  # FP16

        while True:
            tile_bytes = bytes_per_element * (
                tile_m * tile_k + tile_k * tile_n + tile_m * tile_n
            )
            if tile_bytes <= sram_bytes * 0.8:  # Leave 20% headroom
                break

            # Reduce tile sizes
            if tile_k > 32:
                tile_k //= 2
            elif tile_n > 32:
                tile_n //= 2
            elif tile_m > 32:
                tile_m //= 2
            else:
                break

        return tile_m, tile_n, tile_k


@dataclass
class KernelDescriptor:
    """Describes a compiled kernel for the accelerator."""

    name: str
    operation: str
    inputs: List[str]
    outputs: List[str]

    # Execution estimates
    estimated_cycles: int = 0
    memory_footprint_bytes: int = 0

    # Tiling information
    tile_sizes: Optional[Dict[str, int]] = None

    # Fused operations (if any)
    fused_ops: List[str] = field(default_factory=list)

    def __str__(self) -> str:
        return f"Kernel({self.name}, {self.operation}, ~{self.estimated_cycles} cycles)"
