"""
Layout transformation module - Hardware-aware data layout optimization.
"""

import tvm
from tvm import relay, ir
from tvm.relay import transform
from typing import Dict, List


class LayoutTransformOptimizer:
    """
    Manages layout transformations for different hardware targets.
    """
    
    # Optimal layouts per hardware target
    TARGET_LAYOUTS = {
        "x86_avx2": {
            "conv2d": ("NCHW", "OIHW"),  # Channel-first for SIMD efficiency
            "preferred_vector_width": 8,
        },
        "x86_avx512": {
            "conv2d": ("NCHW", "OIHW"),
            "preferred_vector_width": 16,
        },
        "arm_neon": {
            "conv2d": ("NHWC", "OHWI"),  # Channel-last for mobile
            "preferred_vector_width": 4,
        },
        "arm_neon_fp16": {
            "conv2d": ("NHWC", "OHWI"),
            "preferred_vector_width": 8,  # 8x fp16 in 128-bit NEON
        },
        "cuda": {
            "conv2d": ("NCHW", "OIHW"),  # cuDNN preferred
            "preferred_vector_width": 4,  # CUDA threads
        },
        "cuda_tensorcore": {
            "conv2d": ("NHWC", "OHWI"),  # Tensor Core optimized
            "preferred_vector_width": 8,
        },
    }
    
    def __init__(self, target: str):
        self.target = self._classify_target(target)
        self.layout_config = self.TARGET_LAYOUTS.get(
            self.target, 
            self.TARGET_LAYOUTS["x86_avx2"]  # Default
        )
    
    def _classify_target(self, target: str) -> str:
        """Classify target string into known categories."""
        target_lower = target.lower()
        
        if "arm" in target_lower or "aarch64" in target_lower:
            if "fp16" in target_lower:
                return "arm_neon_fp16"
            return "arm_neon"
        
        if "cuda" in target_lower or "gpu" in target_lower:
            if "tensorcore" in target_lower or "sm_80" in target_lower:
                return "cuda_tensorcore"
            return "cuda"
        
        if "avx512" in target_lower:
            return "x86_avx512"
        
        if "avx" in target_lower or "x86" in target_lower or "llvm" in target_lower:
            return "x86_avx2"
        
        return "x86_avx2"  # Default
    
    def get_optimal_layout(self, op_type: str) -> tuple:
        """Get optimal layout for operation type."""
        return self.layout_config.get(op_type, ("NCHW", "OIHW"))
    
    def create_layout_transform_pass(self) -> transform.Pass:
        """Create a layout transformation pass for the target."""
        
        if self.target.startswith("arm"):
            # ARM prefers NHWC
            desired_layouts = {
                "nn.conv2d": ["NHWC", "default"],
                "nn.conv2d_transpose": ["NHWC", "default"],
            }
        elif self.target == "cuda_tensorcore":
            # Tensor Cores work well with NHWC
            desired_layouts = {
                "nn.conv2d": ["NHWC", "default"],
            }
        else:
            # Default: NCHW for x86 and standard CUDA
            desired_layouts = {
                "nn.conv2d": ["NCHW", "default"],
            }
        
        # Create layout conversion pass
        convert_layout = transform.ConvertLayout(desired_layouts)
        
        return convert_layout
    
    def optimize(self, mod: ir.IRModule) -> ir.IRModule:
        """
        Apply layout optimizations to module.
        
        Args:
            mod: Relay IR module
            
        Returns:
            Optimized module with target-specific layouts
        """
        # Create optimization pipeline
        layout_pass = self.create_layout_transform_pass()
        
        # Additional optimizations
        optimize_pipeline = transform.Sequential([
            layout_pass,
            transform.SimplifyInference(),
            transform.FoldConstant(),
        ])
        
        mod = optimize_pipeline(mod)
        return mod
    
    def get_vectorization_factor(self, dtype: str = "float32") -> int:
        """
        Get optimal vectorization factor for data type.
        
        Args:
            dtype: Data type (float32, float16, int8)
            
        Returns:
            Number of elements per vector instruction
        """
        vector_width = self.layout_config["preferred_vector_width"]
        
        # Adjust for data type size
        dtype_bytes = {"float32": 4, "float16": 2, "int8": 1}.get(dtype, 4)
        
        # Calculate elements per vector (assuming 128-bit or 512-bit registers)
        if self.target == "x86_avx512":
            register_bits = 512
        else:
            register_bits = 128
        
        elements_per_vector = register_bits // (dtype_bytes * 8)
        
        return min(vector_width, elements_per_vector)


def analyze_layout_efficiency(
    mod: ir.IRModule, 
    target: str
) -> Dict[str, float]:
    """
    Analyze memory access efficiency of current layouts.
    
    Args:
        mod: Relay module
        target: Target hardware string
        
    Returns:
        Dictionary of efficiency metrics
    """
    metrics = {
        "num_conv2d_ops": 0,
        "num_layout_transforms": 0,
        "estimated_memory_overhead": 0.0,
    }
    
    class LayoutAnalyzer(relay.expr.ExprVisitor):
        def __init__(self):
            super().__init__()
            self.conv_count = 0
            self.transform_count = 0
        
        def visit_call(self, call):
            if isinstance(call.op, relay.Op):
                if "conv2d" in call.op.name:
                    self.conv_count += 1
                elif "layout_transform" in call.op.name:
                    self.transform_count += 1
            super().visit_call(call)
    
    analyzer = LayoutAnalyzer()
    for func in mod.functions.values():
        if isinstance(func, relay.Function):
            analyzer.visit(func.body)
    
    metrics["num_conv2d_ops"] = analyzer.conv_count
    metrics["num_layout_transforms"] = analyzer.transform_count
    
    # Estimate overhead (simplified)
    if analyzer.transform_count > 0:
        metrics["estimated_memory_overhead"] = (
            analyzer.transform_count / max(analyzer.conv_count, 1) * 100
        )
    
    return metrics


if __name__ == "__main__":
    print("Layout Transform Module")
    print("=" * 40)
    
    # Test different targets
    targets = [
        "llvm -mcpu=core-avx2",
        "llvm -mcpu=skylake-avx512",
        "llvm -device=arm_cpu -mattr=+neon",
        "cuda",
    ]
    
    for target in targets:
        optimizer = LayoutTransformOptimizer(target)
        layout = optimizer.get_optimal_layout("conv2d")
        vector = optimizer.get_vectorization_factor("float32")
        print(f"{target:40s} -> {layout[0]}/{layout[1]}, vector={vector}")
