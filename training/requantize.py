"""Make an int8 model give the same answers on every CPU.

    python -m training.requantize model.int8.onnx out.onnx

Processors without VNNI multiply 8-bit numbers in pairs into a 16-bit result, which overflows when
weights use all 8 bits (255 x 127 x 2 > 32,767). The model then runs, but its answers are quietly
wrong. Weights within +/-64 can never overflow, so halve them and double their scale. This is what
`reduce_range=True` does at export; this script repairs a file exported without it.
"""

from __future__ import annotations

import sys

import numpy as np
import onnx
from onnx import numpy_helper


def requantize(model: onnx.ModelProto) -> int:
    init = {t.name: t for t in model.graph.initializer}
    changed = 0
    for name in [n for n in init if n.endswith("_quantized")]:
        w = numpy_helper.to_array(init[name])
        base = name[: -len("_quantized")]
        scale, zero = init[f"{base}_scale"], init[f"{base}_zero_point"]
        used_by_matmul = any(
            n.op_type == "MatMulInteger" and name in n.input for n in model.graph.node
        )
        if w.dtype != np.int8 or not used_by_matmul or np.abs(w.astype(int)).max() <= 64:
            continue
        assert not numpy_helper.to_array(zero).any(), f"{name} is not symmetric"
        half = np.clip(np.rint(w.astype(np.float32) / 2), -64, 64).astype(np.int8)
        doubled = numpy_helper.to_array(scale) * 2
        init[name].CopyFrom(numpy_helper.from_array(half, name))
        scale.CopyFrom(numpy_helper.from_array(doubled.astype(np.float32), scale.name))
        changed += 1
    return changed


if __name__ == "__main__":
    m = onnx.load(sys.argv[1])
    print("matrices changed:", requantize(m))
    onnx.checker.check_model(m)
    onnx.save(m, sys.argv[2])
