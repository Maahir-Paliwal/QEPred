"""Write the tiny token-dependent ONNX fixtures used by the batched-encoding tests.

    uv run --locked --with onnx python tests/fixtures/make_onnx.py

`hidden.onnx` maps each token id to a fixed 3-vector and ignores the mask, so padded rows
carry nonzero values that a correct masked mean must exclude. `logits.onnx` sums those
vectors over the attention mask into 3 logits, as a sentiment head would.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

TABLE = np.arange(1, 25, dtype=np.float32).reshape(8, 3) / 10  # 8 token ids, 3 dimensions


def write(file: str, name: str, nodes: list, inputs: list[str], output: list) -> None:
    graph = helper.make_graph(
        nodes,
        name,
        [helper.make_tensor_value_info(i, TensorProto.INT64, ["batch", "tokens"]) for i in inputs],
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, output)],
        [
            numpy_helper.from_array(TABLE, "table"),
            numpy_helper.from_array(np.array([1]), "one"),
            numpy_helper.from_array(np.array([2]), "two"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, Path(__file__).parent / file)


write(
    "hidden.onnx",
    "last_hidden_state",
    [helper.make_node("Gather", ["table", "input_ids"], ["last_hidden_state"])],
    ["input_ids", "attention_mask"],
    ["batch", "tokens", 3],
)
write(
    "logits.onnx",
    "logits",
    [
        helper.make_node("Gather", ["table", "input_ids"], ["hidden"]),
        helper.make_node("Cast", ["attention_mask"], ["mask"], to=TensorProto.FLOAT),
        helper.make_node("Unsqueeze", ["mask", "two"], ["mask3"]),
        helper.make_node("Mul", ["hidden", "mask3"], ["masked"]),
        helper.make_node("ReduceSum", ["masked", "one"], ["logits"], keepdims=0),
    ],
    ["input_ids", "attention_mask", "token_type_ids"],
    ["batch", 3],
)
