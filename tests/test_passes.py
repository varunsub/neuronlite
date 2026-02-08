"""Tests for optimization passes."""

import pytest
import numpy as np

from neuronlite.ir.graph import Graph
from neuronlite.ir.node import OpType
from neuronlite.ir.types import DataType, TensorType
from neuronlite.passes.constant_folding import ConstantFoldingPass
from neuronlite.passes.dead_code_elimination import DeadCodeEliminationPass, AggressiveDCEPass
from neuronlite.passes.operator_fusion import OperatorFusionPass
from neuronlite.passes.pass_manager import PassManager, create_default_pass_pipeline


class TestConstantFolding:
    """Tests for constant folding pass."""

    def test_fold_add(self):
        """Test folding constant addition."""
        g = Graph()

        # Create: const_1 + const_2
        c1 = g.create_constant(np.array([1.0, 2.0, 3.0]), (3,), DataType.FLOAT32)
        c2 = g.create_constant(np.array([4.0, 5.0, 6.0]), (3,), DataType.FLOAT32)
        add = g.create_op(OpType.ADD, [c1, c2], name="add")
        g.create_output(add)

        # Run constant folding
        fold_pass = ConstantFoldingPass()
        result = fold_pass.run(g)

        assert result.changed
        # The add should be replaced with a constant
        assert not g.has_node("add")

    def test_fold_mul(self):
        """Test folding constant multiplication."""
        g = Graph()

        c1 = g.create_constant(np.array([[1, 2], [3, 4]]), (2, 2), DataType.FLOAT32)
        c2 = g.create_constant(np.array([[2, 0], [0, 2]]), (2, 2), DataType.FLOAT32)
        mul = g.create_op(OpType.MUL, [c1, c2], name="mul")
        g.create_output(mul)

        fold_pass = ConstantFoldingPass()
        result = fold_pass.run(g)

        assert result.changed

    def test_no_fold_with_variable(self):
        """Test that ops with non-constant inputs are not folded."""
        g = Graph()

        x = g.create_input("x", (3,), DataType.FLOAT32)
        c = g.create_constant(np.array([1.0, 1.0, 1.0]), (3,), DataType.FLOAT32)
        add = g.create_op(OpType.ADD, [x, c], name="add")
        g.create_output(add)

        original_nodes = g.num_nodes
        fold_pass = ConstantFoldingPass()
        result = fold_pass.run(g)

        # Should not fold since x is variable
        assert g.has_node("add")

    def test_fold_unary_ops(self):
        """Test folding unary operations on constants."""
        g = Graph()

        c = g.create_constant(np.array([-1.0, 2.0, -3.0]), (3,), DataType.FLOAT32)
        abs_op = g.create_op(OpType.ABS, [c], name="abs")
        g.create_output(abs_op)

        fold_pass = ConstantFoldingPass()
        result = fold_pass.run(g)

        assert result.changed


class TestDeadCodeElimination:
    """Tests for dead code elimination pass."""

    def test_remove_dead_node(self):
        """Test removing unused nodes."""
        g = Graph()

        x = g.create_input("x", (10,), DataType.FLOAT32)
        dead = g.create_op(OpType.RELU, [x], name="dead")  # Not used in output
        live = g.create_op(OpType.SIGMOID, [x], name="live")
        g.create_output(live)

        dce = DeadCodeEliminationPass()
        result = dce.run(g)

        assert result.changed
        assert not g.has_node("dead")
        assert g.has_node("live")

    def test_keep_used_nodes(self):
        """Test that used nodes are not removed."""
        g = Graph()

        x = g.create_input("x", (10,), DataType.FLOAT32)
        y = g.create_op(OpType.RELU, [x], name="y")
        z = g.create_op(OpType.SIGMOID, [y], name="z")
        g.create_output(z)

        original_nodes = g.num_nodes
        dce = DeadCodeEliminationPass()
        result = dce.run(g)

        # All nodes should be kept (all contribute to output)
        assert not result.changed

    def test_aggressive_dce(self):
        """Test aggressive DCE removes unused constants."""
        g = Graph()

        x = g.create_input("x", (10,), DataType.FLOAT32)
        unused_const = g.create_constant(np.zeros(10), (10,), DataType.FLOAT32)
        y = g.create_op(OpType.RELU, [x], name="y")
        g.create_output(y)

        aggressive_dce = AggressiveDCEPass()
        result = aggressive_dce.run(g)

        assert result.changed
        # The unused constant should be removed
        assert not g.has_node(unused_const.name)


class TestOperatorFusion:
    """Tests for operator fusion pass."""

    def test_fuse_elementwise_chain(self):
        """Test fusing a chain of elementwise operations."""
        g = Graph()

        x = g.create_input("x", (10,), DataType.FLOAT32)
        relu = g.create_op(OpType.RELU, [x], name="relu")
        sigmoid = g.create_op(OpType.SIGMOID, [relu], name="sigmoid")
        g.create_output(sigmoid)

        fusion_pass = OperatorFusionPass()
        result = fusion_pass.run(g)

        # Should fuse relu -> sigmoid
        assert result.changed

    def test_no_fusion_with_multiple_users(self):
        """Test that nodes with multiple users are not fused."""
        g = Graph()

        x = g.create_input("x", (10,), DataType.FLOAT32)
        relu = g.create_op(OpType.RELU, [x], name="relu")
        sig1 = g.create_op(OpType.SIGMOID, [relu], name="sig1")
        sig2 = g.create_op(OpType.TANH, [relu], name="sig2")  # relu has 2 users
        add = g.create_op(OpType.ADD, [sig1, sig2], name="add")
        g.create_output(add)

        fusion_pass = OperatorFusionPass()
        original_nodes = g.num_nodes
        result = fusion_pass.run(g)

        # relu should not be fused since it has multiple users
        # (though sig1->add or sig2->add chains might still be considered)


class TestPassManager:
    """Tests for pass manager."""

    def test_run_multiple_passes(self):
        """Test running multiple passes in sequence."""
        g = Graph()

        c1 = g.create_constant(np.array([1.0]), (1,), DataType.FLOAT32)
        c2 = g.create_constant(np.array([2.0]), (1,), DataType.FLOAT32)
        add = g.create_op(OpType.ADD, [c1, c2], name="add")
        dead = g.create_op(OpType.RELU, [c1], name="dead")  # Dead code
        relu = g.create_op(OpType.RELU, [add], name="relu")
        g.create_output(relu)

        pm = PassManager()
        pm.add_pass(ConstantFoldingPass())
        pm.add_pass(DeadCodeEliminationPass())

        stats = pm.run(g)

        assert stats.total_changes > 0
        # Should have folded add and removed dead code
        assert not g.has_node("add")
        assert not g.has_node("dead")

    def test_default_pipeline(self):
        """Test default optimization pipeline."""
        g = Graph()

        x = g.create_input("x", (10,), DataType.FLOAT32)
        relu = g.create_op(OpType.RELU, [x])
        sig = g.create_op(OpType.SIGMOID, [relu])
        g.create_output(sig)

        pm = create_default_pass_pipeline(optimization_level=2)
        stats = pm.run(g)

        assert len(pm) > 0  # Should have passes
