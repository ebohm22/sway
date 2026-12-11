"""Generate the ONNX fixtures Sway's local judge backend is tested against.

Run with onnx, onnxruntime and numpy installed (tested with onnx 1.19.1, onnxruntime
1.19.2, numpy 2.0.2):

    python3 scripts/onnx_fixtures.py

Writes, deterministically (fixed seeds):
- tests/fixtures/onnx/ops.onnx and ops.json: one graph using every operator the runtime
  supports, with every intermediate value also a graph output, and onnxruntime's values
  for three inputs;
- tests/fixtures/onnx/legacy.onnx and legacy.json: opset 9 semantics (Softmax flattens at
  its axis, Clip and Unsqueeze take attributes);
- examples/grasping/models/{graspable,category}.onnx: small classifiers trained here with
  numpy on synthetic object measurements, and examples/grasping/models/README.md;
- examples/grasping/labelled.jsonl: held-out labelled examples for `sway calibrate`.
"""
import json
import pathlib

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures" / "onnx"
MODELS = ROOT / "examples" / "grasping" / "models"


def const(name, array):
    return numpy_helper.from_array(np.asarray(array, dtype=np.float32), name)


def ints(name, values):
    return numpy_helper.from_array(np.asarray(values, dtype=np.int64), name)


def expose(model, names):
    """Make intermediate values graph outputs too, typed by ONNX shape inference."""
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    known = {o.name for o in model.graph.output}
    by_name = {v.name: v for v in inferred.graph.value_info}
    for name in names:
        if name not in known:
            model.graph.output.append(by_name[name])
    return model


def save(model, path):
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))


def reference(path, feeds):
    """Every graph output, per input, as computed by onnxruntime."""
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    names = [o.name for o in session.get_outputs()]
    cases = []
    for feed in feeds:
        values = session.run(names, {session.get_inputs()[0].name: feed})
        cases.append({
            "input": feed.flatten().tolist(),
            "input_shape": list(feed.shape),
            "outputs": {n: {"shape": list(v.shape), "data": np.asarray(v, dtype=np.float64).flatten().tolist()}
                        for n, v in zip(names, values)},
        })
    return cases


def operators():
    rng = np.random.default_rng(7)
    init = [
        const("W1", rng.normal(size=(4, 6))), const("B1", rng.normal(size=(6,))),
        const("W2", rng.normal(size=(6, 5))), const("B2", rng.normal(size=(5,))),
        const("W3", rng.normal(size=(3, 10))), const("B3", rng.normal(size=(3,))),
        const("half", 2.0), const("low", -0.5), const("high", 0.9), const("two", 2.0),
        const("scale", rng.uniform(0.5, 1.5, size=(10,))), const("bias", rng.normal(size=(10,))),
        const("mean", rng.normal(size=(10,))), const("var", rng.uniform(0.5, 2.0, size=(10,))),
        ints("axis1", [1]), ints("flat", [1, -1]), ints("keep", [0, -1]),
    ]
    n = helper.make_node
    nodes = [
        n("Identity", ["x"], ["x_id"]),
        n("Gemm", ["x_id", "W1", "B1"], ["gemm1"]),
        n("Relu", ["gemm1"], ["relu"]),
        n("Dropout", ["relu"], ["dropout"]),
        n("MatMul", ["dropout", "W2"], ["matmul"]),
        n("Add", ["matmul", "B2"], ["add"]),
        n("LeakyRelu", ["add"], ["leaky"], alpha=0.1),
        n("Tanh", ["leaky"], ["tanh"]),
        n("Sigmoid", ["leaky"], ["sigmoid"]),
        n("Mul", ["tanh", "sigmoid"], ["mul"]),
        n("Constant", [], ["offset"], value=helper.make_tensor("v", TensorProto.FLOAT, [1, 5], [0.1, -0.2, 0.3, -0.4, 0.5])),
        n("Sub", ["mul", "offset"], ["sub"]),
        n("Div", ["sub", "half"], ["div"]),
        n("Erf", ["div"], ["erf"]),
        n("Abs", ["erf"], ["abs"]),
        n("Sqrt", ["abs"], ["sqrt"]),
        n("Exp", ["sqrt"], ["exp"]),
        n("Log", ["exp"], ["log"]),
        n("Softplus", ["log"], ["softplus"]),
        n("Pow", ["softplus", "two"], ["pow"]),
        n("Neg", ["pow"], ["neg"]),
        n("Reciprocal", ["softplus"], ["reciprocal"]),
        n("Floor", ["pow"], ["floor"]),
        n("Ceil", ["pow"], ["ceil"]),
        n("Clip", ["neg", "low", "high"], ["clip"]),
        n("Cast", ["clip"], ["cast"], to=TensorProto.FLOAT),
        n("Unsqueeze", ["cast", "axis1"], ["unsqueeze"]),
        n("Transpose", ["unsqueeze"], ["transpose"], perm=[0, 2, 1]),
        n("Reshape", ["transpose", "flat"], ["reshape"]),
        n("Squeeze", ["unsqueeze", "axis1"], ["squeeze"]),
        n("Reshape", ["squeeze", "keep"], ["kept"]),
        n("Concat", ["reshape", "kept"], ["concat"], axis=1),
        n("BatchNormalization", ["concat", "scale", "bias", "mean", "var"], ["norm"], epsilon=1e-3),
        n("Flatten", ["norm"], ["flatten"], axis=1),
        n("Gemm", ["flatten", "W3", "B3"], ["logits"], transB=1, alpha=0.5, beta=2.0),
        n("Softmax", ["logits"], ["probabilities"], axis=-1),
        n("LogSoftmax", ["logits"], ["log_probabilities"], axis=-1),
    ]
    produced = [o for node in nodes for o in node.output]
    graph = helper.make_graph(
        nodes, "operators",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [1, 3])],
        init,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], producer_name="sway-fixtures")
    model.ir_version = 8
    model = expose(model, produced)
    path = FIXTURES / "ops.onnx"
    save(model, path)
    feeds = [rng.normal(size=(1, 4)).astype(np.float32) * s for s in (0.5, 1.0, 3.0)]
    (FIXTURES / "ops.json").write_text(json.dumps(reference(path, feeds), indent=1) + "\n")


def legacy():
    n = helper.make_node
    nodes = [
        n("Clip", ["x"], ["clip"], min=-1.0, max=1.5),
        n("Unsqueeze", ["clip"], ["lifted"], axes=[0]),
        n("Softmax", ["lifted"], ["probabilities"], axis=1),
    ]
    graph = helper.make_graph(
        nodes, "legacy",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
        [helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [1, 2, 3])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 9)], producer_name="sway-fixtures")
    model.ir_version = 4
    model = expose(model, ["clip", "lifted"])
    path = FIXTURES / "legacy.onnx"
    save(model, path)
    feeds = [np.array([[0.2, -3.0, 1.0], [2.0, 0.5, -0.25]], dtype=np.float32)]
    (FIXTURES / "legacy.json").write_text(json.dumps(reference(path, feeds), indent=1) + "\n")


# --- Grasping example: synthetic measurements, two small classifiers -------------------------
CATEGORIES = ["cup", "box", "bottle", "toy"]
FEATURES = ["width_mm", "height_mm", "depth_mm", "mass_g", "hollow"]


def objects(rng, count):
    """Measurements per category; graspable when the narrow side fits an 80 mm opening
    and the object is light enough, with a margin of label noise near the boundary."""
    rows, kinds = [], []
    for _ in range(count):
        kind = int(rng.integers(4))
        if kind == 0:
            w, h, d, m, hollow = rng.uniform(65, 95), rng.uniform(80, 115), rng.uniform(65, 95), rng.uniform(150, 380), 1.0
        elif kind == 1:
            w, h, d, m, hollow = rng.uniform(50, 160), rng.uniform(30, 120), rng.uniform(50, 160), rng.uniform(80, 900), 0.0
        elif kind == 2:
            w, h, d, m, hollow = rng.uniform(55, 85), rng.uniform(170, 270), rng.uniform(55, 85), rng.uniform(250, 950), 1.0
        else:
            w, h, d, m, hollow = rng.uniform(30, 130), rng.uniform(30, 130), rng.uniform(30, 130), rng.uniform(20, 250), 0.0
        rows.append([w, h, d, m, hollow])
        kinds.append(kind)
    x = np.array(rows, dtype=np.float64)
    margin = np.minimum(x[:, 0], x[:, 2]) - 78.0 + (x[:, 3] - 750.0) / 10.0
    graspable = (margin + rng.normal(scale=4.0, size=count) < 0).astype(int)
    return x, np.array(kinds), graspable


def train(x, y, classes, rng, hidden=16, steps=4000, rate=0.05):
    """A one-hidden-layer network with softmax output, trained by gradient descent."""
    mean, std = x.mean(axis=0), x.std(axis=0) + 1e-6
    z = (x - mean) / std
    w1 = rng.normal(scale=0.5, size=(z.shape[1], hidden))
    b1 = np.zeros(hidden)
    w2 = rng.normal(scale=0.5, size=(hidden, classes))
    b2 = np.zeros(classes)
    target = np.eye(classes)[y]
    for _ in range(steps):
        a = np.maximum(z @ w1 + b1, 0.0)
        logits = a @ w2 + b2
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        g = (p - target) / len(z)
        gw2, gb2 = a.T @ g, g.sum(axis=0)
        ga = g @ w2.T * (a > 0)
        gw1, gb1 = z.T @ ga, ga.sum(axis=0)
        w1, b1, w2, b2 = w1 - rate * 10 * gw1, b1 - rate * 10 * gb1, w2 - rate * 10 * gw2, b2 - rate * 10 * gb2
    return mean, std, w1, b1, w2, b2


def export(params, labels, name):
    mean, std, w1, b1, w2, b2 = params
    n = helper.make_node
    graph = helper.make_graph(
        [
            n("Sub", ["features", "mean"], ["centred"]),
            n("Div", ["centred", "std"], ["scaled"]),
            n("Gemm", ["scaled", "W1", "B1"], ["hidden"]),
            n("Relu", ["hidden"], ["active"]),
            n("Gemm", ["active", "W2", "B2"], ["logits"]),
            n("Softmax", ["logits"], ["probabilities"], axis=-1),
        ],
        name,
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, len(FEATURES)])],
        [helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [1, len(labels)]),
         helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, len(labels)])],
        [const("mean", mean), const("std", std), const("W1", w1), const("B1", b1), const("W2", w2), const("B2", b2)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], producer_name="sway-fixtures")
    model.ir_version = 8
    save(model, MODELS / f"{name}.onnx")


def accuracy(params, x, y):
    mean, std, w1, b1, w2, b2 = params
    a = np.maximum(((x - mean) / std) @ w1 + b1, 0.0)
    return float(((a @ w2 + b2).argmax(axis=1) == y).mean())


def grasping():
    rng = np.random.default_rng(11)
    x, kinds, graspable = objects(rng, 3000)
    tx, tkinds, tgraspable = objects(rng, 1000)
    # Output order follows the judges' answers: graspable -> (yes | no), category -> enum order.
    grasp = train(x, 1 - graspable, 2, rng)
    kind = train(x, kinds, 4, rng)
    export(grasp, ["yes", "no"], "graspable")
    export(kind, CATEGORIES, "category")
    # Labelled examples for `sway calibrate`, from the held-out draw.
    with open(MODELS.parent / "labelled.jsonl", "w") as out:
        for i in range(60):
            w, h, d, m, hollow = (float(round(v)) for v in tx[i])
            obj = {"name": f"object {i}", "width": w, "height": h, "depth": d, "mass": m, "hollow": bool(hollow)}
            out.write(json.dumps({"question": "graspable", "arguments": {"obj": obj},
                                  "answer": "yes" if tgraspable[i] else "no"}) + "\n")
            out.write(json.dumps({"question": "category", "arguments": {"obj": obj},
                                  "answer": CATEGORIES[tkinds[i]]}) + "\n")
    (MODELS / "README.md").write_text(
        "# Grasping models\n\n"
        "Generated by `scripts/onnx_fixtures.py` from synthetic measurements "
        f"({', '.join(FEATURES)}); not trained on real objects.\n\n"
        f"- `graspable.onnx`: outputs P(yes), P(no); held-out accuracy {accuracy(grasp, tx, 1 - tgraspable):.3f}.\n"
        f"- `category.onnx`: outputs P(cup), P(box), P(bottle), P(toy); held-out accuracy {accuracy(kind, tx, tkinds):.3f}.\n"
    )


if __name__ == "__main__":
    # numpy 2.0's matmul through macOS Accelerate raises spurious floating-point warnings
    # (divide by zero, overflow) even on small finite inputs; the results are finite.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        operators()
        legacy()
        grasping()
    print("wrote", FIXTURES, "and", MODELS)
