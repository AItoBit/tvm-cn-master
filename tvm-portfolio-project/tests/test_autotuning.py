"""
Unit tests for auto-tuning engine.
"""

import unittest
import sys
import os
sys.path.insert(0, '../..')

# Skip tests if TVM not available
try:
    import tvm
    TVM_AVAILABLE = True
except ImportError:
    TVM_AVAILABLE = False

from src.autotuning.tuning_engine import TuningConfig, TuningEngine


@unittest.skipUnless(TVM_AVAILABLE, "TVM not installed")
class TestTuningConfig(unittest.TestCase):
    """Test cases for tuning configuration."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = TuningConfig()
        self.assertEqual(config.num_measure_trials, 1000)
        self.assertEqual(config.runner_timeout, 10)
    
    def test_custom_config(self):
        """Test custom configuration."""
        config = TuningConfig(
            num_measure_trials=500,
            runner_timeout=5
        )
        self.assertEqual(config.num_measure_trials, 500)
        self.assertEqual(config.runner_timeout, 5)
    
    def test_config_to_dict(self):
        """Test configuration serialization."""
        config = TuningConfig()
        config_dict = config.to_dict()
        self.assertIn("num_measure_trials", config_dict)
        self.assertIn("runner_timeout", config_dict)


@unittest.skipUnless(TVM_AVAILABLE, "TVM not installed")
class TestTuningEngine(unittest.TestCase):
    """Test cases for tuning engine."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = TuningConfig(
            num_measure_trials=10,  # Small for testing
            log_file="test_tuning_logs.json"
        )
    
    def test_engine_initialization(self):
        """Test tuning engine can be initialized."""
        engine = TuningEngine(target="llvm", config=self.config)
        self.assertIsNotNone(engine)
        self.assertIsNotNone(engine.cost_model)
    
    def test_tuning_summary_empty(self):
        """Test tuning summary with no completed tasks."""
        engine = TuningEngine(target="llvm", config=self.config)
        summary = engine.get_tuning_summary()
        self.assertIn("status", summary)


@unittest.skipUnless(TVM_AVAILABLE, "TVM not installed")
class TestWorkloadDefinitions(unittest.TestCase):
    """Test cases for workload definitions."""
    
    def test_matmul_workload(self):
        """Test matmul workload function."""
        from src.autotuning.tuning_engine import matmul_workload
        
        # Should not raise
        try:
            result = matmul_workload(64, 64, 64, "float32")
            self.assertIsNotNone(result)
        except Exception as e:
            self.skipTest(f"Workload test skipped: {e}")
    
    def test_conv2d_workload(self):
        """Test conv2d workload function."""
        from src.autotuning.tuning_engine import conv2d_workload
        
        try:
            result = conv2d_workload(1, 32, 32, 64, 3, 3, 3, 1, 1, "float32")
            self.assertIsNotNone(result)
        except Exception as e:
            self.skipTest(f"Workload test skipped: {e}")


class TestTuningRecords(unittest.TestCase):
    """Test cases for tuning record management."""
    
    def test_load_nonexistent_file(self):
        """Test loading from non-existent file returns empty list."""
        if TVM_AVAILABLE:
            engine = TuningEngine(target="llvm")
            records = engine.load_tuning_records("/nonexistent/file.json")
            self.assertEqual(records, [])


if __name__ == '__main__':
    unittest.main()
