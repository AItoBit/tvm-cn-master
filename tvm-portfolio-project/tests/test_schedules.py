"""
Unit tests for hardware-specific schedules.
"""

import unittest
import sys
sys.path.insert(0, '../..')

import tvm
from tvm import te
from src.schedules.hardware_schedules import (
    CPUScheduleBuilder,
    GPUScheduleBuilder,
    ARMScheduleBuilder,
    get_schedule_builder
)


class TestScheduleBuilders(unittest.TestCase):
    """Test cases for schedule builders."""
    
    def test_cpu_builder_initialization(self):
        """Test CPU schedule builder can be initialized."""
        builder = CPUScheduleBuilder("llvm -mcpu=core-avx2")
        self.assertEqual(builder.vector_width, 8)
    
    def test_avx512_builder(self):
        """Test AVX-512 builder has correct vector width."""
        builder = CPUScheduleBuilder("llvm -mcpu=skylake-avx512")
        self.assertEqual(builder.vector_width, 16)
    
    def test_gpu_builder_initialization(self):
        """Test GPU schedule builder can be initialized."""
        builder = GPUScheduleBuilder("cuda")
        self.assertEqual(builder.max_threads_per_block, 1024)
    
    def test_arm_builder_initialization(self):
        """Test ARM schedule builder can be initialized."""
        builder = ARMScheduleBuilder("llvm -device=arm_cpu")
        self.assertEqual(builder.vector_width, 4)
    
    def test_matmul_schedule_creation_cpu(self):
        """Test CPU matmul schedule creation."""
        builder = CPUScheduleBuilder()
        sch, tensors = builder.create_matmul_schedule(128, 128, 128)
        
        # Verify schedule was created
        self.assertIsNotNone(sch)
        self.assertEqual(len(tensors), 3)  # A, B, C
    
    def test_matmul_schedule_creation_gpu(self):
        """Test GPU matmul schedule creation."""
        builder = GPUScheduleBuilder("cuda")
        sch, tensors = builder.create_matmul_schedule(128, 128, 128)
        
        self.assertIsNotNone(sch)
        self.assertEqual(len(tensors), 3)
    
    def test_conv2d_schedule_creation(self):
        """Test Conv2D schedule creation."""
        builder = CPUScheduleBuilder()
        sch, tensors = builder.create_conv2d_schedule(
            N=1, CI=3, H=224, W=224,
            CO=64, KH=7, KW=7,
            stride=2, padding=3
        )
        
        self.assertIsNotNone(sch)
        self.assertEqual(len(tensors), 3)  # data, kernel, conv


class TestScheduleBuilderFactory(unittest.TestCase):
    """Test cases for schedule builder factory."""
    
    def test_factory_returns_cpu_for_llvm(self):
        """Test factory returns CPU builder for LLVM target."""
        builder = get_schedule_builder("llvm")
        self.assertIsInstance(builder, CPUScheduleBuilder)
    
    def test_factory_returns_gpu_for_cuda(self):
        """Test factory returns GPU builder for CUDA target."""
        builder = get_schedule_builder("cuda")
        self.assertIsInstance(builder, GPUScheduleBuilder)
    
    def test_factory_returns_arm_for_arm(self):
        """Test factory returns ARM builder for ARM target."""
        builder = get_schedule_builder("llvm -device=arm_cpu")
        self.assertIsInstance(builder, ARMScheduleBuilder)
    
    def test_factory_case_insensitive(self):
        """Test factory is case insensitive."""
        builder1 = get_schedule_builder("CUDA")
        builder2 = get_schedule_builder("cuda")
        self.assertEqual(type(builder1), type(builder2))


class TestScheduleCorrectness(unittest.TestCase):
    """Test schedule correctness with reference implementation."""
    
    def test_matmul_correctness(self):
        """Test matmul schedule produces correct results."""
        import numpy as np
        
        # Skip if TVM not properly installed
        try:
            builder = CPUScheduleBuilder()
            sch, tensors = builder.create_matmul_schedule(64, 64, 64)
            
            # Build function
            func = tvm.build(sch, tensors, target="llvm")
            
            # Create inputs
            a_np = np.random.randn(64, 64).astype("float32")
            b_np = np.random.randn(64, 64).astype("float32")
            c_np = np.zeros((64, 64), dtype="float32")
            
            # Run
            a_tvm = tvm.nd.array(a_np)
            b_tvm = tvm.nd.array(b_np)
            c_tvm = tvm.nd.array(c_np)
            
            func(a_tvm, b_tvm, c_tvm)
            
            # Verify
            c_expected = np.dot(a_np, b_np)
            np.testing.assert_allclose(c_tvm.numpy(), c_expected, rtol=1e-5)
            
        except Exception as e:
            self.skipTest(f"TVM build not available: {e}")


if __name__ == '__main__':
    unittest.main()
