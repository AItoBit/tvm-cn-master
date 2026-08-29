"""
Apache TVM Portfolio Project - BYOC Custom Backend
Implements Bring Your Own Codegen integration for custom hardware targets.
"""

import tvm
from tvm import relay, ir, runtime
from tvm.relay import transform
from tvm.contrib import utils, graph_executor
import json
import os
from typing import Dict, List, Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CustomBackendConfig:
    """Configuration for custom backend code generation."""
    
    def __init__(
        self,
        backend_name: str,
        supported_ops: List[str],
        code_template: str,
        json_schema: Dict,
        memory_alignment: int = 64
    ):
        self.backend_name = backend_name
        self.supported_ops = supported_ops
        self.code_template = code_template
        self.json_schema = json_schema
        self.memory_alignment = memory_alignment


class JSONOperatorDesc:
    """
    JSON-based operator description for custom hardware.
    Enables portable representation of operators across different backends.
    """
    
    SCHEMA_VERSION = "1.0"
    
    def __init__(self, op_type: str, inputs: List[Dict], outputs: List[Dict], attrs: Dict):
        self.op_type = op_type
        self.inputs = inputs
        self.outputs = outputs
        self.attrs = attrs
    
    def to_json(self) -> Dict:
        """Convert to JSON representation."""
        return {
            "schema_version": self.SCHEMA_VERSION,
            "op_type": self.op_type,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "attributes": self.attrs
        }
    
    @classmethod
    def from_json(cls, json_data: Dict) -> "JSONOperatorDesc":
        """Create from JSON representation."""
        return cls(
            op_type=json_data["op_type"],
            inputs=json_data["inputs"],
            outputs=json_data["outputs"],
            attrs=json_data["attributes"]
        )


class CustomCodeGenerator:
    """
    Code generator bridge from TVM IR to custom hardware ISA.
    """
    
    def __init__(self, config: CustomBackendConfig):
        self.config = config
        self.operator_registry = {}
        self._register_default_ops()
    
    def _register_default_ops(self):
        """Register default operator implementations."""
        self.operator_registry = {
            "nn.conv2d": self._generate_conv2d,
            "nn.dense": self._generate_dense,
            "nn.relu": self._generate_relu,
            "nn.batch_norm": self._generate_batch_norm,
            "add": self._generate_elementwise,
            "multiply": self._generate_elementwise,
        }
    
    def generate(self, operator_desc: JSONOperatorDesc) -> str:
        """
        Generate custom hardware code from operator description.
        
        Args:
            operator_desc: JSON operator description
            
        Returns:
            Generated code string
        """
        op_type = operator_desc.op_type
        
        if op_type not in self.operator_registry:
            raise ValueError(f"Unsupported operator: {op_type}")
        
        generator = self.operator_registry[op_type]
        return generator(operator_desc)
    
    def _generate_conv2d(self, desc: JSONOperatorDesc) -> str:
        """Generate Conv2D code for custom hardware."""
        attrs = desc.attrs
        
        code = f"""
// Conv2D - {self.config.backend_name} Backend
// Input: {desc.inputs[0]['shape']} -> Output: {desc.outputs[0]['shape']}

void custom_conv2d_{attrs.get('kernel_size', '3x3')}(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch, int in_h, int in_w, int in_c,
    int out_c, int k_h, int k_w,
    int stride_h, int stride_w,
    int pad_h, int pad_w
) {{
    // Custom hardware dispatch
    #ifdef CUSTOM_HW_ACCEL
    hw_conv2d_dispatch(
        input, weight, bias, output,
        batch, in_h, in_w, in_c, out_c,
        k_h, k_w, stride_h, stride_w, pad_h, pad_w
    );
    #else
    // Fallback implementation
    for (int n = 0; n < batch; n++) {{
        for (int oc = 0; oc < out_c; oc++) {{
            for (int oh = 0; oh < {desc.outputs[0]['shape'][2]}; oh++) {{
                for (int ow = 0; ow < {desc.outputs[0]['shape'][3]}; ow++) {{
                    float sum = bias ? bias[oc] : 0.0f;
                    for (int ic = 0; ic < in_c; ic++) {{
                        for (int kh = 0; kh < k_h; kh++) {{
                            for (int kw = 0; kw < k_w; kw++) {{
                                int ih = oh * stride_h + kh - pad_h;
                                int iw = ow * stride_w + kw - pad_w;
                                if (ih >= 0 && ih < in_h && iw >= 0 && iw < in_w) {{
                                    int in_idx = ((n * in_c + ic) * in_h + ih) * in_w + iw;
                                    int w_idx = ((oc * in_c + ic) * k_h + kh) * k_w + kw;
                                    sum += input[in_idx] * weight[w_idx];
                                }}
                            }}
                        }}
                    }}
                    int out_idx = ((n * out_c + oc) * {desc.outputs[0]['shape'][2]} + oh) * {desc.outputs[0]['shape'][3]} + ow;
                    output[out_idx] = sum;
                }}
            }}
        }}
    }}
    #endif
}}
"""
        return code
    
    def _generate_dense(self, desc: JSONOperatorDesc) -> str:
        """Generate dense/matrix multiplication code."""
        code = f"""
// Dense/MatMul - {self.config.backend_name} Backend
void custom_dense(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch, int in_features, int out_features
) {{
    #ifdef CUSTOM_HW_ACCEL
    hw_matmul_dispatch(input, weight, bias, output, batch, in_features, out_features);
    #else
    for (int b = 0; b < batch; b++) {{
        for (int o = 0; o < out_features; o++) {{
            float sum = bias ? bias[o] : 0.0f;
            for (int i = 0; i < in_features; i++) {{
                sum += input[b * in_features + i] * weight[o * in_features + i];
            }}
            output[b * out_features + o] = sum;
        }}
    }}
    #endif
}}
"""
        return code
    
    def _generate_relu(self, desc: JSONOperatorDesc) -> str:
        """Generate ReLU activation code."""
        total_elements = 1
        for dim in desc.inputs[0]['shape']:
            total_elements *= dim
            
        code = f"""
// ReLU - {self.config.backend_name} Backend
void custom_relu(float* data, int num_elements) {{
    #ifdef CUSTOM_HW_ACCEL
    hw_relu_dispatch(data, num_elements);
    #else
    for (int i = 0; i < num_elements; i++) {{
        data[i] = data[i] > 0.0f ? data[i] : 0.0f;
    }}
    #endif
}}
"""
        return code
    
    def _generate_batch_norm(self, desc: JSONOperatorDesc) -> str:
        """Generate batch normalization code."""
        code = f"""
// BatchNorm - {self.config.backend_name} Backend
void custom_batch_norm(
    float* data,
    const float* gamma,
    const float* beta,
    const float* mean,
    const float* var,
    int batch, int channels, int height, int width,
    float epsilon
) {{
    #ifdef CUSTOM_HW_ACCEL
    hw_batch_norm_dispatch(data, gamma, beta, mean, var, batch, channels, height, width, epsilon);
    #else
    for (int n = 0; n < batch; n++) {{
        for (int c = 0; c < channels; c++) {{
            float scale = gamma[c] / sqrtf(var[c] + epsilon);
            float shift = beta[c] - mean[c] * scale;
            for (int h = 0; h < height; h++) {{
                for (int w = 0; w < width; w++) {{
                    int idx = ((n * channels + c) * height + h) * width + w;
                    data[idx] = data[idx] * scale + shift;
                }}
            }}
        }}
    }}
    #endif
}}
"""
        return code
    
    def _generate_elementwise(self, desc: JSONOperatorDesc) -> str:
        """Generate element-wise operation code."""
        op = "add" if desc.op_type == "add" else "multiply"
        op_symbol = "+" if op == "add" else "*"
        
        code = f"""
// Element-wise {op.upper()} - {self.config.backend_name} Backend
void custom_{op}(
    const float* a,
    const float* b,
    float* out,
    int num_elements
) {{
    #ifdef CUSTOM_HW_ACCEL
    hw_{op}_dispatch(a, b, out, num_elements);
    #else
    for (int i = 0; i < num_elements; i++) {{
        out[i] = a[i] {op_symbol} b[i];
    }}
    #endif
}}
"""
        return code


class BYOCBridge:
    """
    Main BYOC (Bring Your Own Codegen) bridge implementation.
    Integrates custom hardware code generation with TVM's compilation pipeline.
    """
    
    def __init__(self, config: CustomBackendConfig):
        self.config = config
        self.codegen = CustomCodeGenerator(config)
        self.compiled_modules = {}
    
    def partition_for_custom_backend(
        self, 
        mod: ir.IRModule
    ) -> ir.IRModule:
        """
        Partition Relay graph for custom backend.
        Extracts supported operators and creates call nodes to external functions.
        
        Args:
            mod: Relay IR module
            
        Returns:
            Partitioned module with custom backend annotations
        """
        logger.info(f"Partitioning for {self.config.backend_name}")
        
        # Use TVM's BYOC partition pass
        # This annotates supported ops with compiler attribute
        merge_compiler_regions = transform.MergeCompilerRegions()
        partition_graph = transform.PartitionGraph(bind_constants=True)
        
        # Apply partitioning
        mod = merge_compiler_regions(mod)
        mod = partition_graph(mod)
        
        return mod
    
    def extract_operator_graph(self, mod: ir.IRModule) -> List[JSONOperatorDesc]:
        """
        Extract operator descriptions from partitioned graph.
        
        Args:
            mod: Partitioned Relay module
            
        Returns:
            List of JSON operator descriptions
        """
        operators = []
        
        def visit_function(func):
            """Recursively visit function body."""
            if isinstance(func.body, relay.Call):
                op_desc = self._extract_call_info(func.body)
                if op_desc:
                    operators.append(op_desc)
        
        for func in mod.functions.values():
            if isinstance(func, relay.Function):
                visit_function(func)
        
        return operators
    
    def _extract_call_info(self, call: relay.Call) -> Optional[JSONOperatorDesc]:
        """Extract operator info from Relay call node."""
        if not hasattr(call.op, 'name'):
            return None
        
        op_name = call.op.name
        
        # Check if supported
        if op_name not in self.config.supported_ops:
            return None
        
        # Extract input shapes
        inputs = []
        for arg in call.args:
            if isinstance(arg, relay.Var):
                shape = [int(s) for s in arg.type_annotation.shape]
                inputs.append({"name": arg.name_hint, "shape": shape})
        
        # Extract output shape
        output_shape = [int(s) for s in call.checked_type.shape] if hasattr(call, 'checked_type') else []
        outputs = [{"shape": output_shape}]
        
        # Extract attributes
        attrs = dict(call.attrs) if hasattr(call, 'attrs') and call.attrs else {}
        
        return JSONOperatorDesc(op_name, inputs, outputs, attrs)
    
    def generate_backend_code(
        self, 
        operators: List[JSONOperatorDesc]
    ) -> str:
        """
        Generate complete backend code from operator descriptions.
        
        Args:
            operators: List of operator descriptions
            
        Returns:
            Complete C/C++ code string
        """
        generated_ops = []
        
        for op_desc in operators:
            try:
                code = self.codegen.generate(op_desc)
                generated_ops.append(code)
            except Exception as e:
                logger.error(f"Failed to generate code for {op_desc.op_type}: {e}")
        
        # Combine into complete file
        header = f"""/*
 * Auto-generated code for {self.config.backend_name}
 * Generated by TVM BYOC Bridge
 */

#include <math.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {{
#endif

// Hardware dispatch functions (to be implemented by hardware driver)
#ifdef CUSTOM_HW_ACCEL
void hw_conv2d_dispatch(...);
void hw_matmul_dispatch(...);
void hw_relu_dispatch(...);
void hw_batch_norm_dispatch(...);
void hw_add_dispatch(...);
void hw_multiply_dispatch(...);
#endif

"""
        
        footer = """
#ifdef __cplusplus
}
#endif
"""
        
        return header + "\n".join(generated_ops) + footer
    
    def compile_module(
        self,
        mod: ir.IRModule,
        params: Dict[str, tvm.nd.NDArray],
        output_dir: str
    ) -> str:
        """
        Complete compilation pipeline for custom backend.
        
        Args:
            mod: Relay module
            params: Model parameters
            output_dir: Output directory for generated files
            
        Returns:
            Path to generated code file
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. Partition graph
        partitioned_mod = self.partition_for_custom_backend(mod)
        
        # 2. Extract operators
        operators = self.extract_operator_graph(partitioned_mod)
        logger.info(f"Extracted {len(operators)} operators for custom backend")
        
        # 3. Generate code
        code = self.generate_backend_code(operators)
        
        # 4. Write output
        output_file = os.path.join(output_dir, f"{self.config.backend_name}_generated.c")
        with open(output_file, 'w') as f:
            f.write(code)
        
        # 5. Save operator metadata
        metadata_file = os.path.join(output_dir, f"{self.config.backend_name}_ops.json")
        with open(metadata_file, 'w') as f:
            json.dump([op.to_json() for op in operators], f, indent=2)
        
        logger.info(f"Generated code written to {output_file}")
        
        return output_file


def create_educational_fpga_backend() -> CustomBackendConfig:
    """
    Create configuration for educational FPGA backend.
    Demonstrates BYOC integration without requiring actual hardware.
    """
    json_schema = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "title": "FPGA Operator Description",
        "type": "object",
        "properties": {
            "op_type": {"type": "string"},
            "inputs": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "shape": {"type": "array", "items": {"type": "integer"}},
                        "dtype": {"type": "string"}
                    }
                }
            },
            "attributes": {"type": "object"}
        }
    }
    
    code_template = """
    // FPGA Accelerator Template
    // Operator: {{op_type}}
    // Input shapes: {{input_shapes}}
    // Output shape: {{output_shape}}
    
    void {{op_type}}_accel(...) {
        // Hardware-specific implementation
    }
    """
    
    return CustomBackendConfig(
        backend_name="educational_fpga",
        supported_ops=[
            "nn.conv2d",
            "nn.dense", 
            "nn.relu",
            "nn.batch_norm",
            "add",
            "multiply"
        ],
        code_template=code_template,
        json_schema=json_schema,
        memory_alignment=64
    )


if __name__ == "__main__":
    print("Apache TVM BYOC Bridge - Portfolio Project")
    print("=" * 50)
    
    # Create educational FPGA backend
    config = create_educational_fpga_backend()
    bridge = BYOCBridge(config)
    
    # Example: Create a simple Relay module
    x = relay.var("x", shape=(1, 3, 224, 224))
    w = relay.var("w", shape=(64, 3, 7, 7))
    conv = relay.nn.conv2d(x, w, strides=(2, 2), padding=(3, 3), channels=64, kernel_size=(7, 7))
    relu = relay.nn.relu(conv)
    
    func = relay.Function([x, w], relu)
    mod = ir.IRModule.from_expr(func)
    
    # Compile
    output_dir = "generated_code"
    code_file = bridge.compile_module(mod, {}, output_dir)
    
    print(f"\nGenerated code: {code_file}")
    with open(code_file, 'r') as f:
        print("\nPreview (first 50 lines):")
        lines = f.readlines()[:50]
        for line in lines:
            print(line.rstrip())
