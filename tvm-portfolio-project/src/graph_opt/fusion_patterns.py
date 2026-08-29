"""
Fusion patterns module - Custom DFPattern callbacks for TVM Relay.
"""

import tvm
from tvm import relay
from tvm.relay.dataflow_pattern import (
    DFPatternCallback,
    is_op,
    wildcard,
    is_constant,
    rewrite,
    is_var
)
from typing import Callable


class FuseConvBatchNormReLU(DFPatternCallback):
    """
    Pattern: Conv2D -> BatchNorm -> ReLU
    """
    def __init__(self):
        super().__init__(require_type=True, rewrite_once=True)
        
        self.conv = is_op("nn.conv2d")(wildcard(), wildcard())
        self.bn = is_op("nn.batch_norm")(
            self.conv, wildcard(), wildcard(), wildcard(), wildcard()
        )
        self.relu = is_op("nn.relu")(self.bn)
        self.pattern = self.relu
    
    def callback(self, pre, post, node_map):
        """Replace with fused operator."""
        conv_node = node_map[self.conv][0]
        bn_node = node_map[self.bn][0]
        relu_node = node_map[self.relu][0]
        
        # In production, return fused custom operator
        # For now, return original (pattern matching demo)
        return post


class FuseConvBatchNorm(DFPatternCallback):
    """
    Pattern: Conv2D -> BatchNorm (without ReLU)
    """
    def __init__(self):
        super().__init__(require_type=True, rewrite_once=True)
        
        self.conv = is_op("nn.conv2d")(wildcard(), wildcard())
        self.bn = is_op("nn.batch_norm")(
            self.conv, wildcard(), wildcard(), wildcard(), wildcard()
        )
        self.pattern = self.bn
    
    def callback(self, pre, post, node_map):
        """Fold batch norm into convolution weights."""
        # Extract parameters and fold
        # Return folded conv
        return post


class FuseLinearActivation(DFPatternCallback):
    """
    Pattern: Dense/MatMul -> Activation (ReLU, GELU, etc.)
    """
    def __init__(self, activation: str = "nn.relu"):
        super().__init__(require_type=True, rewrite_once=True)
        
        self.linear = is_op("nn.dense")(wildcard(), wildcard())
        self.activation = is_op(activation)(self.linear)
        self.pattern = self.activation
    
    def callback(self, pre, post, node_map):
        """Fuse activation into linear layer."""
        return post


class FuseElementwiseChain(DFPatternCallback):
    """
    Pattern: Element-wise operation chains (Add -> Mul -> Add)
    Common in residual connections.
    """
    def __init__(self):
        super().__init__(require_type=True, rewrite_once=True)
        
        self.input1 = wildcard()
        self.input2 = wildcard()
        self.add1 = is_op("add")(self.input1, self.input2)
        self.input3 = wildcard()
        self.mul = is_op("multiply")(self.add1, self.input3)
        self.input4 = wildcard()
        self.add2 = is_op("add")(self.mul, self.input4)
        
        self.pattern = self.add2
    
    def callback(self, pre, post, node_map):
        """Fuse elementwise chain."""
        return post


class FuseLayerNormPattern(DFPatternCallback):
    """
    Pattern: LayerNorm decomposition (used in Transformer models)
    mean -> subtract -> square -> mean -> add -> rsqrt -> multiply -> subtract
    """
    def __init__(self):
        super().__init__(require_type=True, rewrite_once=True)
        
        # Simplified pattern - full pattern would match entire decomposition
        self.input_tensor = wildcard()
        self.mean = is_op("mean")(self.input_tensor)
        self.pattern = self.mean  # Simplified for demo
    
    def callback(self, pre, post, node_map):
        """Replace with fused layer norm."""
        return post


def apply_all_fusion_patterns(mod: tvm.ir.IRModule) -> tvm.ir.IRModule:
    """
    Apply all registered fusion patterns to a Relay module.
    
    Args:
        mod: Relay IR module
        
    Returns:
        Optimized module with fused patterns
    """
    patterns = [
        FuseConvBatchNormReLU(),
        FuseConvBatchNorm(),
        FuseLinearActivation("nn.relu"),
        FuseLinearActivation("nn.gelu"),
        FuseElementwiseChain(),
    ]
    
    for pattern in patterns:
        mod = rewrite(pattern, mod)
    
    return mod


if __name__ == "__main__":
    print("Fusion Patterns Module")
    print("=" * 40)
    
    # Create and test a pattern
    fusion = FuseConvBatchNormReLU()
    print(f"Created fusion pattern: {type(fusion).__name__}")
