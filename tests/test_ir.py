"""Tests for the Intermediate Representation (IR) module."""

import pytest
import numpy as np

from neuronlite.ir.types import DataType, TensorType, MemoryLayout
from neuronlite.ir.node import Node, OpType, create_placeholder, create_constant
from neuronlite.ir.graph import Graph


class TestDataType:
    """Tests for DataType enum."""

    def test_size_bytes(self):
        """Test data type sizes."""
        assert DataType.FLOAT32.size_bytes == 4
        assert DataType.FLOAT16.size_bytes == 2
        assert DataType.INT8.size_bytes == 1

    def test_from_torch(self):
        """Test conversion from PyTorch dtypes."""
        import torch

        assert DataType.from_torch(torch.float32) == DataType.FLOAT32
        assert DataType.from_torch(torch.float16) == DataType.FLOAT16
        assert DataType.from_torch(torch.int64) == DataType.INT64


class TestTensorType:
    """Tests for TensorType."""

    def test_basic_properties(self):
        """Test basic tensor type properties."""
        t = TensorType(shape=(2, 3, 4), dtype=DataType.FLOAT32)
        assert t.rank == 3
        assert t.is_static
        assert not t.is_scalar
        assert t.numel() == 24
        assert t.size_bytes() == 96

    def test_scalar_type(self):
        """Test scalar tensor type."""
        t = TensorType(shape=(), dtype=DataType.FLOAT32)
        assert t.rank == 0
        assert t.is_scalar
        assert t.numel() == 1

    def test_symbolic_shape(self):
        """Test tensor type with symbolic dimensions."""
        t = TensorType(shape=("batch", 10), dtype=DataType.FLOAT32)
        assert not t.is_static
        assert t.numel() is None

    def test_broadcast(self):
        """Test broadcasting two tensor types."""
        t1 = TensorType(shape=(1, 5), dtype=DataType.FLOAT32)
        t2 = TensorType(shape=(3, 1), dtype=DataType.FLOAT32)
        result = t1.broadcast_with(t2)
        assert result.shape == (3, 5)


class TestNode:
    """Tests for Node class."""

    def test_create_node(self):
        """Test basic node creation."""
        node = Node(
            name="add_1",
            op=OpType.ADD,
            inputs=["a", "b"],
            attrs={},
        )
        assert node.name == "add_1"
        assert node.op == OpType.ADD
        assert node.num_inputs == 2

    def test_placeholder_node(self):
        """Test creating placeholder node."""
        tensor_type = TensorType(shape=(1, 10), dtype=DataType.FLOAT32)
        node = create_placeholder("input_0", tensor_type)
        assert node.is_input
        assert node.op == OpType.PLACEHOLDER

    def test_constant_node(self):
        """Test creating constant node."""
        tensor_type = TensorType(shape=(3, 3), dtype=DataType.FLOAT32)
        value = np.ones((3, 3))
        node = create_constant("const_0", value, tensor_type)
        assert node.is_constant
        assert np.allclose(node.attrs["value"], 1.0)

    def test_elementwise_property(self):
        """Test elementwise operation detection."""
        relu_node = Node(name="relu", op=OpType.RELU, inputs=["x"])
        matmul_node = Node(name="matmul", op=OpType.MATMUL, inputs=["a", "b"])

        assert relu_node.is_elementwise
        assert not matmul_node.is_elementwise


class TestGraph:
    """Tests for Graph class."""

    def test_create_empty_graph(self):
        """Test creating an empty graph."""
        g = Graph(name="test")
        assert g.name == "test"
        assert g.num_nodes == 0
        assert g.num_inputs == 0

    def test_add_input_and_ops(self):
        """Test building a simple graph."""
        g = Graph()

        # Create input
        x = g.create_input("x", shape=(2, 3), dtype=DataType.FLOAT32)

        # Create operations
        relu = g.create_op(OpType.RELU, [x], name="relu")
        output = g.create_output(relu)

        assert g.num_nodes == 3
        assert g.num_inputs == 1
        assert g.num_outputs == 1

    def test_topological_order(self):
        """Test topological ordering of nodes."""
        g = Graph()

        x = g.create_input("x", shape=(10,))
        y = g.create_op(OpType.RELU, [x], name="y")
        z = g.create_op(OpType.SIGMOID, [y], name="z")
        g.create_output(z)

        order = g.nodes_in_topological_order()
        names = [n.name for n in order]

        # x must come before y, y before z
        assert names.index("x") < names.index("y")
        assert names.index("y") < names.index("z")

    def test_replace_all_uses(self):
        """Test replacing uses of a node."""
        g = Graph()

        x = g.create_input("x", shape=(10,))
        y = g.create_op(OpType.RELU, [x], name="y")
        z = g.create_op(OpType.SIGMOID, [y], name="z")

        # Replace y with x in z's inputs
        g.replace_all_uses("y", "x")

        assert "x" in g.get_node("z").inputs

    def test_graph_validation(self):
        """Test graph validation."""
        g = Graph()
        x = g.create_input("x", shape=(10,))
        relu = g.create_op(OpType.RELU, [x])
        g.create_output(relu)

        errors = g.validate()
        assert len(errors) == 0

    def test_clone_graph(self):
        """Test cloning a graph."""
        g = Graph(name="original")
        x = g.create_input("x", shape=(5,))
        relu = g.create_op(OpType.RELU, [x])

        cloned = g.clone()
        assert cloned.name == g.name
        assert cloned.num_nodes == g.num_nodes

        # Modifying clone should not affect original
        cloned.remove_node(relu.name)  # Use actual node name
        assert g.num_nodes == 2
        assert cloned.num_nodes == 1


class TestMemoryLayout:
    """Tests for MemoryLayout class."""

    def test_row_major_layout(self):
        """Test row-major memory layout."""
        layout = MemoryLayout.row_major((2, 3, 4))
        assert layout.strides == (12, 4, 1)

    def test_col_major_layout(self):
        """Test column-major memory layout."""
        layout = MemoryLayout.col_major((2, 3, 4))
        assert layout.strides == (1, 2, 6)
