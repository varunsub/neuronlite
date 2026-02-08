"""
Intermediate Representation (IR) module for NeuronLite.

This module defines the graph-based IR used throughout the compiler.
"""

from neuronlite.ir.types import DataType, TensorType, FunctionType, MemoryLayout, Shape, Dimension
from neuronlite.ir.node import Node, OpType, FUSABLE_ELEMENTWISE_OPS
from neuronlite.ir.graph import Graph

__all__ = [
    "DataType",
    "TensorType",
    "FunctionType",
    "MemoryLayout",
    "Shape",
    "Dimension",
    "Node",
    "OpType",
    "FUSABLE_ELEMENTWISE_OPS",
    "Graph",
]
