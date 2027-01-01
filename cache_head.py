"""Precompute the constant FP32 output projection in the pinned SmolLM2 graph."""


def fold_output_weights(graph):
    """Replace just the Transpose -> DequantizeLinear feeding the LM head."""
    import numpy as np
    from onnx import numpy_helper

    producers = {name: node for node in graph.node for name in node.output}
    tensors = {t.name: t for t in graph.initializer}
    head = producers["logits"]
    output = head.input[1]
    dequant = producers[output]
    transposed, scale_name, zero_name = dequant.input
    transpose = producers[transposed]
    if (head.op_type != "MatMul" or dequant.op_type != "DequantizeLinear"
            or transpose.op_type != "Transpose" or transpose.attribute
            or transpose.input[0] != "model.embed_tokens.weight_quantized"
            or sum(transposed in n.input for n in graph.node) != 1):
        raise ValueError("Expected the pinned SmolLM2 output projection.")

    quantized = numpy_helper.to_array(tensors[transpose.input[0]])
    scale = numpy_helper.to_array(tensors[scale_name])
    zero = numpy_helper.to_array(tensors[zero_name])
    if (quantized.ndim != 2 or quantized.dtype != np.uint8 or scale.shape != ()
            or zero.shape != () or scale.dtype != np.float32 or zero.dtype != np.uint8):
        raise ValueError("Expected a UINT8 matrix with scalar quantization parameters.")

    # Cast before subtracting so values below the zero point stay negative.
    matrix = quantized.T.astype(np.float32, order="C")
    matrix -= zero
    matrix *= scale
    graph.node.remove(dequant)
    graph.node.remove(transpose)
    # Keep the quantized input table: Gather still needs it.
    graph.initializer.append(numpy_helper.from_array(matrix, name=output))
    return matrix.nbytes


def build():
    import first_trace as cpu
    import onnx

    source = cpu.FOLDER / cpu.WEIGHTS
    target = cpu.FOLDER / cpu.CACHED_WEIGHTS
    model = onnx.load(source)
    size = fold_output_weights(model.graph)
    # This export uses ORT's SimplifiedLayerNormalization at opset 14.
    # Validate with the target runtime before publishing the local copy.
    temporary = target.with_suffix(".onnx.tmp")
    onnx.save_model(model, temporary, format="protobuf")
    del model
    cpu.load_backend(weights=temporary.name)
    temporary.replace(target)
    print(f"Precomputed {size / 2**20:.1f} MiB of FP32 weights in {target.name}")


if __name__ == "__main__":
    build()
