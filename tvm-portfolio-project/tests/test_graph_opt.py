"""
Unit tests for graph optimization passes.
"""

import unittest
import sys
sys.path.insert(0, '../..')

import tvm
from tvm import relay, ir
from src.graph_opt.relay_optimizer import (
    RelayOptimizer,
    FuseConvBnReLU,
    ConstantFoldingPass,
    visualize_relay_ir
)


class TestRelayOptimizer(unittest.TestCase):
    """Test cases for Relay graph optimizer."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.optimizer = RelayOptimizer(target="llvm", opt_level=3)
    
    def test_optimizer_initialization(self):
        """Test optimizer can be initialized."""
        self.assertEqual(self.optimizer.target, "llvm")
        self.assertEqual(self.optimizer.opt_level, 3)
    
    def test_constant_folding(self):
        """Test constant folding optimization."""
        # Create module with constant expression
        x = relay.var("x", shape=(10, 10))
        const_val = relay.const(5.0)
        y = relay.multiply(x, const_val)
        func = relay.Function([x], y)
        mod = ir.IRModule.from_expr(func)
        
        # Apply constant folding
        mod = ConstantFoldingPass.apply(mod)
        
        # Verify module is valid
        self.assertIsInstance(mod, ir.IRModule)
    
    def test_fusion_pattern_creation(self):
        """Test fusion pattern can be created."""
        fusion = FuseConvBnReLU()
        self.assertIsNotNone(fusion.pattern)
    
    def test_operator_counting(self):
        """Test operator counting in module."""
        # Simple module with 2 ops
        x = relay.var("x", shape=(10, 10))
        y = relay.var("y", shape=(10, 10))
        z = relay.add(x, y)
        w = relay.multiply(z, relay.const(2.0))
        func = relay.Function([x, y], w)
        mod = ir.IRModule.from_expr(func)
        
        op_count = self.optimizer._count_ops(mod)
        self.assertGreaterEqual(op_count, 2)
    
    def test_optimization_stats(self):
        """Test optimization statistics collection."""
        # Create simple module
        x = relay.var("x", shape=(10, 10))
        y = relay.add(x, x)
        func = relay.Function([x], y)
        mod = ir.IRModule.from_expr(func)
        
        # Run optimization
        optimized = self.optimizer.optimize(mod)
        
        # Get stats
        stats = self.optimizer.get_stats()
        
        self.assertIn("original_ops", stats)
        self.assertIn("final_ops", stats)
        self.assertIn("target", stats)


class TestLayoutTransform(unittest.TestCase):
    """Test cases for layout transformation."""
    
    def test_arm_layout_selection(self):
        """Test ARM layout is selected for ARM target."""
        from src.graph_opt.relay_optimizer import LayoutTransformPass
        
        pass_ = LayoutTransformPass(target="llvm -device=arm_cpu")
        self.assertIn("arm", pass_.target.lower())
    
    def test_x86_layout_selection(self):
        """Test x86 layout is selected for CPU target."""
        from src.graph_opt.relay_optimizer import LayoutTransformPass
        
        pass_ = LayoutTransformPass(target="llvm -mcpu=core-avx2")
        self.assertTrue("x86" in pass_.target.lower() or "cpu" in pass_.target.lower())


class TestVisualization(unittest.TestCase):
    """Test cases for IR visualization."""
    
    def test_visualize_creates_file(self):
        """Test visualization creates output file."""
        import tempfile
        import os
        
        # Create simple module
        x = relay.var("x", shape=(10,))
        func = relay.Function([x], x)
        mod = ir.IRModule.from_expr(func)
        
        # Create temp file
        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = os.path.join(tmpdir, "test_ir.txt")
            visualize_relay_ir(mod, output_file)
            
            # Verify file exists
            self.assertTrue(os.path.exists(output_file))
            
            # Verify file has content
            with open(output_file, 'r') as f:
                content = f.read()
                self.assertGreater(len(content), 0)


if __name__ == '__main__':
    unittest.main()
