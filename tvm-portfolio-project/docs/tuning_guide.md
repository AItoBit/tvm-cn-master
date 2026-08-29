# Auto-Tuning Guide

This guide explains how to reproduce the auto-tuning results from the TVM Portfolio Project.

## Overview

The auto-tuning system uses TVM's Ansor/AutoScheduler to search for optimal operator implementations. It consists of:

1. **Search Task Definition**: Specify operator shapes and constraints
2. **Schedule Search**: Explore possible loop transformations
3. **Performance Measurement**: Profile candidate schedules
4. **Cost Model Update**: Learn from measurements to guide search

## Quick Start

### 1. Basic Matmul Tuning

```python
from src.autotuning.tuning_engine import TuningEngine, TuningConfig

# Configure tuning session
config = TuningConfig(
    num_measure_trials=1000,      # Total search iterations
    runner_timeout=10,            # Timeout per measurement (seconds)
    early_stopping_threshold=0.95 # Stop if 95% of best found
)

# Create engine for target
engine = TuningEngine(target="cuda", config=config)

# Tune specific matrix size
schedule = engine.tune_matmul(M=1024, N=1024, K=1024)

# Save best schedules
engine.export_best_schedules("./tuning_results")
```

### 2. Convolution Tuning

```python
# Tune ResNet-50 first convolution
schedule = engine.tune_conv2d(
    N=1, H=224, W=224,      # Input dimensions
    CI=3, CO=64,            # Channels
    KH=7, KW=7,             # Kernel size
    stride=2, padding=3
)
```

### 3. Attention Tuning

```python
# Tune BERT attention layer
schedule = engine.tune_attention(
    batch=1,
    seq_len=128,
    num_heads=12,
    head_dim=64
)
```

## Advanced Configuration

### Custom Cost Model

For better predictions on your specific hardware, train a custom cost model:

```python
from src.autotuning.tuning_engine import CustomCostModel

# Create hardware-specific cost model
cost_model = CustomCostModel(
    target="cuda -model=t4",
    feature_cache_size=10000
)

# Use in tuning engine
engine = TuningEngine(
    target="cuda",
    config=config
)
engine.cost_model = cost_model
```

### Distributed Tuning

Scale tuning across multiple machines:

```python
# On tracker machine
from tvm.auto_scheduler import RequestTracker

tracker = RequestTracker(port=9190)
tracker.start()

# On worker machines
from tvm.auto_scheduler import RPCRunner

runner = RPCRunner(
    key="worker-1",
    host="tracker-ip",
    port=9190,
    number=3,
    repeat=1,
    timeout=10
)

# Use distributed runner in tuning
tune_option = auto_scheduler.TuningOptions(
    num_measure_trials=10000,
    runner=runner,
    measure_callbacks=[auto_scheduler.RecordToFile("distributed_logs.json")]
)
```

## Tuning Records Format

Tuning records are stored in JSON Lines format:

```json
{"i": [["tile_f", [1, 64, 1, 1]], ["tile_y", [1, 1, 8, 1]], ...], "r": [[0.123], 0, 0.456]}
```

- `i`: Instruction vector (schedule decisions)
- `r`: Measurement results `[latency_ms], error_no, compilation_time`

### Loading Historical Records

```python
# Load previous tuning results
records = engine.load_tuning_records("historical_logs.json")

# Transfer learning: use records to bootstrap new search
tune_option = auto_scheduler.TuningOptions(
    num_measure_trials=500,
    runner=runner,
    measure_callbacks=[
        auto_scheduler.RecordToFile("new_logs.json"),
        auto_scheduler.PreloadCustomRule()  # Use historical data
    ]
)
```

## Hardware-Specific Tuning

### CPU (x86 AVX-512)

```bash
# Target string for AVX-512
target = "llvm -mcpu=skylake-avx512 -model=platinum-8180"

# Tune with CPU-specific config
config = TuningConfig(
    num_measure_trials=500,  # Fewer trials for CPU
    runner_timeout=30        # Longer timeout for CPU
)
```

### GPU (NVIDIA)

```bash
# Target strings for different GPUs
# T4: "cuda -model=t4 -arch=sm_75"
# V100: "cuda -model=v100 -arch=sm_70"
# A100: "cuda -model=a100 -arch=sm_80"

target = "cuda -model=t4"
config = TuningConfig(
    num_measure_trials=1000,
    runner_timeout=10
)
```

### ARM (Mobile)

```bash
# Target string for ARM
# Cortex-A72: "llvm -device=arm_cpu -mattr=+neon"
# Cortex-A76: "llvm -device=arm_cpu -mattr=+neon,+dotprod"

target = "llvm -device=arm_cpu -mattr=+neon"
config = TuningConfig(
    num_measure_trials=200,  # Fewer trials for edge
    runner_timeout=60        # Longer timeout for lower power device
)
```

## Validation

After tuning, validate the optimized schedules:

```python
import numpy as np

# Compile tuned schedule
with tvm.transform.PassContext(opt_level=3):
    lib = relay.build(mod, target=target, params=params)

# Create runtime
dev = tvm.device(target, 0)
module = graph_executor.GraphModule(lib["default"](dev))

# Test with random inputs
dtype = "float32"
a_np = np.random.uniform(size=(M, K)).astype(dtype)
b_np = np.random.uniform(size=(K, N)).astype(dtype)

module.set_input("A", a_np)
module.set_input("B", b_np)
module.run()

# Get output
c_tvm = module.get_output(0).numpy()

# Verify correctness
c_np = np.dot(a_np, b_np)
np.testing.assert_allclose(c_tvm, c_np, rtol=1e-5)
print("Validation passed!")
```

## Expected Results

### Tuning Time

| Hardware | MatMul (1024³) | Conv2D (ResNet-50) | Attention (BERT) |
|----------|---------------|-------------------|------------------|
| CPU (AVX2) | 10 min | 15 min | 20 min |
| GPU (T4) | 5 min | 8 min | 12 min |
| ARM (A72) | 20 min | 30 min | 45 min |

### Performance Gains

After tuning, expect these speedups vs. default schedules:

| Operation | Baseline | Tuned | Speedup |
|-----------|----------|-------|---------|
| MatMul 1024³ | 45 GFLOPS | 180 GFLOPS | **4x** |
| Conv2D 3x3 | 60 GFLOPS | 240 GFLOPS | **4x** |
| Attention | 30 GFLOPS | 90 GFLOPS | **3x** |

## Troubleshooting

### Issue: Tuning crashes with "CUDA out of memory"

**Solution**: Reduce `runner_timeout` or batch size in measurements.

```python
config = TuningConfig(
    runner_timeout=5,  # Reduce timeout
    builder_timeout=15
)
```

### Issue: Tuning produces incorrect results

**Solution**: Verify input data types and shapes match between tuning and inference.

```python
# Ensure consistent dtypes
schedule = engine.tune_matmul(1024, 1024, 1024, dtype="float32")
# Must use float32 in inference too
```

### Issue: Slow tuning progress

**Solution**: Enable early stopping or reduce search space.

```python
config = TuningConfig(
    num_measure_trials=500,  # Reduce trials
    early_stopping_threshold=0.90  # Lower threshold
)
```

### Issue: Cannot reproduce results

**Solution**: Use exact same TVM version and target string.

```python
import tvm
print(tvm.__version__)  # Must match between tuning and deployment

# Use explicit target specification
target = tvm.target.Target("cuda -model=t4 -arch=sm_75")
```

## Best Practices

1. **Start with small shapes**: Tune 512³ matrices before 4096³
2. **Reuse tuning records**: Transfer learning reduces tuning time by 50%
3. **Calibrate cost model**: Run 100+ measurements before guided search
4. **Validate on real inputs**: Synthetic data may not represent actual performance
5. **Version control schedules**: Track tuning logs with your model checkpoints
