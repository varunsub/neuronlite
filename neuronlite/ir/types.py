"""
Type system for NeuronLite IR.

Defines tensor types, shapes, and data types used throughout the compiler.
"""

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional, Tuple, Union


class DataType(Enum):
    """Supported data types for tensors."""

    FLOAT32 = auto()
    FLOAT16 = auto()
    BFLOAT16 = auto()
    INT32 = auto()
    INT64 = auto()
    INT8 = auto()
    UINT8 = auto()
    BOOL = auto()

    @property
    def size_bytes(self) -> int:
        """Return size in bytes for this data type."""
        sizes = {
            DataType.FLOAT32: 4,
            DataType.FLOAT16: 2,
            DataType.BFLOAT16: 2,
            DataType.INT32: 4,
            DataType.INT64: 8,
            DataType.INT8: 1,
            DataType.UINT8: 1,
            DataType.BOOL: 1,
        }
        return sizes[self]

    @classmethod
    def from_torch(cls, torch_dtype) -> "DataType":
        """Convert PyTorch dtype to NeuronLite DataType."""
        import torch

        mapping = {
            torch.float32: cls.FLOAT32,
            torch.float16: cls.FLOAT16,
            torch.bfloat16: cls.BFLOAT16,
            torch.int32: cls.INT32,
            torch.int64: cls.INT64,
            torch.int8: cls.INT8,
            torch.uint8: cls.UINT8,
            torch.bool: cls.BOOL,
        }
        return mapping.get(torch_dtype, cls.FLOAT32)

    def to_torch(self):
        """Convert to PyTorch dtype."""
        import torch

        mapping = {
            DataType.FLOAT32: torch.float32,
            DataType.FLOAT16: torch.float16,
            DataType.BFLOAT16: torch.bfloat16,
            DataType.INT32: torch.int32,
            DataType.INT64: torch.int64,
            DataType.INT8: torch.int8,
            DataType.UINT8: torch.uint8,
            DataType.BOOL: torch.bool,
        }
        return mapping[self]


# Shape dimension can be a concrete int or a symbolic dimension
Dimension = Union[int, str]
Shape = Tuple[Dimension, ...]


@dataclass
class TensorType:
    """
    Represents the type of a tensor in the IR.

    Attributes:
        shape: Tuple of dimensions (can include symbolic dims like 'batch')
        dtype: Data type of elements
        device: Target device ('accelerator', 'host', etc.)
        layout: Memory layout ('row_major', 'col_major', 'tiled')
    """

    shape: Shape
    dtype: DataType = DataType.FLOAT32
    device: str = "accelerator"
    layout: str = "row_major"

    @property
    def rank(self) -> int:
        """Number of dimensions."""
        return len(self.shape)

    @property
    def is_scalar(self) -> bool:
        """True if this is a 0-d tensor (scalar)."""
        return len(self.shape) == 0

    @property
    def is_static(self) -> bool:
        """True if all dimensions are concrete (not symbolic)."""
        return all(isinstance(d, int) for d in self.shape)

    def numel(self) -> Optional[int]:
        """
        Return number of elements if shape is fully static, else None.
        """
        if not self.is_static:
            return None
        result = 1
        for d in self.shape:
            result *= d
        return result

    def size_bytes(self) -> Optional[int]:
        """Return total size in bytes if shape is static."""
        n = self.numel()
        if n is None:
            return None
        return n * self.dtype.size_bytes

    def broadcast_with(self, other: "TensorType") -> "TensorType":
        """
        Compute the result type after broadcasting with another tensor.

        Follows NumPy broadcasting rules.
        """
        # Pad shapes to same length
        shape1 = list(self.shape)
        shape2 = list(other.shape)

        while len(shape1) < len(shape2):
            shape1.insert(0, 1)
        while len(shape2) < len(shape1):
            shape2.insert(0, 1)

        result_shape = []
        for d1, d2 in zip(shape1, shape2):
            # Handle symbolic dimensions
            if isinstance(d1, str) or isinstance(d2, str):
                # If either is symbolic, result is symbolic
                result_shape.append(d1 if isinstance(d1, str) else d2)
            elif d1 == 1:
                result_shape.append(d2)
            elif d2 == 1:
                result_shape.append(d1)
            elif d1 == d2:
                result_shape.append(d1)
            else:
                raise ValueError(f"Cannot broadcast shapes {self.shape} and {other.shape}")

        return TensorType(
            shape=tuple(result_shape),
            dtype=self.dtype,  # Simplified: use first tensor's dtype
            device=self.device,
        )

    def __str__(self) -> str:
        shape_str = "x".join(str(d) for d in self.shape) if self.shape else "scalar"
        return f"Tensor<{shape_str}, {self.dtype.name}>"

    def __repr__(self) -> str:
        return f"TensorType(shape={self.shape}, dtype={self.dtype}, device='{self.device}')"


@dataclass
class FunctionType:
    """Type signature for a function/subgraph."""

    input_types: Tuple[TensorType, ...]
    output_types: Tuple[TensorType, ...]

    def __str__(self) -> str:
        inputs = ", ".join(str(t) for t in self.input_types)
        outputs = ", ".join(str(t) for t in self.output_types)
        return f"({inputs}) -> ({outputs})"


@dataclass
class MemoryLayout:
    """
    Describes memory layout for a tensor.

    Used by the backend for efficient memory allocation and access patterns.
    """

    # Stride for each dimension (in elements)
    strides: Tuple[int, ...]
    # Offset from base address (in elements)
    offset: int = 0
    # Alignment requirement (in bytes)
    alignment: int = 64  # 64-byte alignment for SIMD

    @classmethod
    def row_major(cls, shape: Shape) -> "MemoryLayout":
        """Create row-major (C-style) contiguous layout."""
        if not shape:
            return cls(strides=(), offset=0)

        strides = []
        stride = 1
        for dim in reversed(shape):
            strides.insert(0, stride)
            if isinstance(dim, int):
                stride *= dim

        return cls(strides=tuple(strides), offset=0)

    @classmethod
    def col_major(cls, shape: Shape) -> "MemoryLayout":
        """Create column-major (Fortran-style) layout."""
        if not shape:
            return cls(strides=(), offset=0)

        strides = []
        stride = 1
        for dim in shape:
            strides.append(stride)
            if isinstance(dim, int):
                stride *= dim

        return cls(strides=tuple(strides), offset=0)
