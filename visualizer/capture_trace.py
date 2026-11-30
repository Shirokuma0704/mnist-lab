# -*- coding: utf-8 -*-
"""
시각화용 실측값 수집 스크립트.

src/의 실제 코드를 수정하지 않고 그대로 import 해서, training.train()이 첫 epoch에
실행하는 것과 같은 순서로 한 미니배치를 처리하며 중간값을 기록합니다.

    batch = iterate_minibatches(..., rng=np.random.default_rng(seed))   # train()과 같은 rng
    logits = model.forward(x_batch, train=True)                          # training.py TODO 1
    loss = criterion.forward(logits, y_batch)                            # TODO 2
    model.backward(criterion.backward())                                 # TODO 3
    optimizer.update(model.params, model.grads)                          # TODO 4

레이어 인스턴스의 forward/backward를 관찰용 wrapper로 감싸 입력·출력만 복사해 둡니다.
계산 자체는 원래 메서드가 수행합니다.

실행 (프로젝트 루트에서):
    python visualizer/capture_trace.py
결과: visualizer/trace.json
"""

import hashlib
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True  # src/에 __pycache__를 만들지 않습니다.

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from data import load_mnist  # noqa: E402
from losses import SoftmaxWithLoss  # noqa: E402
from network import TwoLayerNet  # noqa: E402
from optimizers import SGD  # noqa: E402
from training import iterate_minibatches  # noqa: E402

# notebook의 MNIST baseline 셀과 train()의 기본값을 그대로 사용합니다.
CONFIG = {"hidden_size": 128, "seed": 0, "lr": 0.1, "batch_size": 128}
SRC_FILES = ["network.py", "training.py", "layers.py", "activations.py", "losses.py", "optimizers.py"]
SAMPLE = 0  # 화면에 보여 줄 배치 안의 샘플 번호


def r(value, digits=4):
    """JSON에 넣을 수 있도록 numpy 값을 반올림한 파이썬 값으로 바꿉니다."""
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        return round(float(arr), digits)
    return [round(float(v), digits) for v in arr.ravel()]


def stats(arr):
    arr = np.asarray(arr, dtype=np.float64)
    return {"shape": list(arr.shape), "min": r(arr.min()), "max": r(arr.max()),
            "mean": r(arr.mean()), "norm": r(np.linalg.norm(arr))}


class Recorder:
    """레이어 forward/backward 호출을 순서대로 기록합니다."""

    def __init__(self):
        self.enabled = True
        self.calls = []

    def wrap(self, layer, name):
        original_forward = layer.forward
        original_backward = layer.backward

        def forward(x, *args, **kwargs):
            out = original_forward(x, *args, **kwargs)
            if self.enabled:
                self.calls.append({"layer": name, "method": "forward",
                                   "x": np.array(x, copy=True), "out": np.array(out, copy=True)})
            return out

        def backward(dout):
            dx = original_backward(dout)
            if self.enabled:
                rec = {"layer": name, "method": "backward",
                       "dout": np.array(dout, copy=True), "dx": np.array(dx, copy=True)}
                if hasattr(layer, "dW"):
                    rec["dW"] = np.array(layer.dW, copy=True)
                    rec["db"] = np.array(layer.db, copy=True)
                self.calls.append(rec)
            return dx

        # 인스턴스 속성으로 덮어쓰므로 클래스와 src 파일은 바뀌지 않습니다.
        layer.forward = forward
        layer.backward = backward


# ----------------------------------------------------------------------------------------
# 설명용 예시 (toy). 손으로 고른 작은 숫자를 src 코드에 그대로 넣어 계산합니다.
# 화면의 "예시" 숫자는 모두 여기서 src 코드가 계산한 값입니다(실제 MNIST 값 아님).
# ----------------------------------------------------------------------------------------

# 1단계용 7x5 픽셀 손그림 숫자 6장 (실제 MNIST 이미지가 아님)
TOY_GLYPHS = {
    7: ["#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."],
    2: [".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"],
    1: ["..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."],
    0: [".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
    4: ["...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."],
    9: [".###.", "#...#", "#...#", ".####", "....#", "...#.", ".##.."],
}
TOY_LABELS = [7, 2, 1, 0, 4, 9]          # 샘플 번호 0~5의 정답
TOY_PERM = [3, 0, 5, 1, 4, 2]            # 화면에서 쓰는 '섞인 번호'
TOY_BATCH = 4

# 2단계 이후용 미니 신경망: 입력 3칸 -> 은닉 3칸 -> 클래스 3개, 샘플 2개
TOY_NET = {
    "x": [[1.0, 0.0, 0.5], [0.0, 1.0, 1.0]],
    "y": [2, 0],
    "W1": [[0.5, -1.0, 0.3], [0.2, 0.4, -0.6], [-0.9, 0.6, 0.1]],
    "b1": [0.1, 0.2, -0.2],
    "W2": [[1.0, -0.5, -0.2], [0.3, 0.8, -0.4], [-0.6, 0.5, 0.9]],
    "b2": [0.0, 0.1, -0.1],
    "lr": 0.1,
}


class FixedOrderRng:
    """iterate_minibatches가 부르는 rng.permutation만 정해진 순서로 돌려주는 대역."""

    def __init__(self, order):
        self.order = np.array(order)

    def permutation(self, n):
        assert n == len(self.order)
        return self.order.copy()


def m(arr, digits=4):
    """2차원 이하 배열을 반올림한 중첩 리스트로."""
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim <= 1:
        return r(arr, digits) if arr.ndim == 1 else r(arr, digits)
    return [r(row, digits) for row in arr]


def toy_example():
    # ---- 1단계: 6장, batch_size=4, 실제 iterate_minibatches로 자르기 ----
    pixels = np.array([[1.0 if ch == "#" else 0.0 for row in TOY_GLYPHS[lab] for ch in row]
                       for lab in TOY_LABELS])                       # (6, 35)
    labels = np.array(TOY_LABELS)
    batches = []
    for xb, yb in iterate_minibatches(pixels, labels, TOY_BATCH, rng=FixedOrderRng(TOY_PERM)):
        idx = [int(np.flatnonzero((pixels == row).all(axis=1))[0]) for row in xb]
        batches.append({"idx": idx, "y": [int(v) for v in yb], "x_shape": list(xb.shape), "y_shape": list(yb.shape)})

    # ---- 2단계 이후: TwoLayerNet(3, 3, 3)에 손으로 고른 가중치를 제자리 복사 ----
    T = TOY_NET
    model = TwoLayerNet(input_size=3, hidden_size=3, output_size=3, seed=0)
    for k in ("W1", "b1", "W2", "b2"):
        model.params[k][...] = np.array(T[k])                        # 배열 공유 유지
    criterion = SoftmaxWithLoss()
    optimizer = SGD(lr=T["lr"])
    rec = Recorder()
    names = {id(model.affine1): "Affine1", id(model.affine2): "Affine2"}
    for layer in model.layers:
        rec.wrap(layer, names.get(id(layer), type(layer).__name__))

    x = np.array(T["x"])
    y = np.array(T["y"])
    before = {k: v.copy() for k, v in model.params.items()}

    # train()의 네 줄 그대로
    logits = model.forward(x, train=True)
    loss = criterion.forward(logits, y)
    model.backward(criterion.backward())
    grads = {k: np.array(v, copy=True) for k, v in model.grads.items()}
    optimizer.update(model.params, model.grads)

    rec.enabled = False
    fwd = {c["layer"]: c for c in rec.calls if c["method"] == "forward"}
    bwd = {c["layer"]: c for c in rec.calls if c["method"] == "backward"}
    # 화면용 중간값: losses.py 안의 지역 변수(shifted, exp)는 같은 식으로 다시 계산하고 y_prob와 대조
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    assert np.allclose(exp / exp.sum(axis=1, keepdims=True), criterion.y_prob)
    dlogits = bwd["Affine2"]["dout"]
    loss_after = SoftmaxWithLoss().forward(model.forward(x, train=True), y)   # 관찰용 추가 forward

    return {
        "note": "손으로 고른 작은 숫자를 src 코드(TwoLayerNet, SoftmaxWithLoss, SGD, iterate_minibatches)에 넣어 계산한 값. 실제 MNIST 값 아님.",
        "dataset": {"glyph_shape": [7, 5], "pixels": [[int(v) for v in row] for row in pixels],
                    "labels": TOY_LABELS, "perm": TOY_PERM, "batch_size": TOY_BATCH, "batches": batches},
        "net": {
            "x": m(x), "y": T["y"], "W1": m(before["W1"]), "b1": m(before["b1"]),
            "W2": m(before["W2"]), "b2": m(before["b2"]), "lr": T["lr"],
            "call_order": [f'{c["layer"]}.{c["method"]}' for c in rec.calls],
            "a1_out": m(fwd["Affine1"]["out"]), "mask": (fwd["ReLU"]["x"] <= 0).tolist(),
            "h": m(fwd["ReLU"]["out"]), "logits": m(logits),
            "shifted": m(shifted), "exp": m(exp), "y_prob": m(criterion.y_prob),
            "correct": r(criterion.y_prob[np.arange(len(y)), y]), "loss": r(loss),
            "dlogits": m(dlogits),
            "dW2": m(grads["W2"]), "db2": m(grads["b2"]), "dh": m(bwd["Affine2"]["dx"]),
            "dh_relu": m(bwd["ReLU"]["dx"]),
            "dW1": m(grads["W1"]), "db1": m(grads["b1"]), "dx": m(bwd["Affine1"]["dx"]),
            "W1_new": m(model.params["W1"]), "b1_new": m(model.params["b1"]),
            "W2_new": m(model.params["W2"]), "b2_new": m(model.params["b2"]),
            "loss_after": r(loss_after),
            "params_shared_after_update": bool(model.params["W2"] is model.affine2.W),
        },
    }


def main():
    t0 = time.time()
    (x_train, y_train), (x_test, y_test) = load_mnist(str(ROOT / "data"))

    model = TwoLayerNet(hidden_size=CONFIG["hidden_size"], seed=CONFIG["seed"])
    criterion = SoftmaxWithLoss()
    optimizer = SGD(lr=CONFIG["lr"])

    layer_names = []
    recorder = Recorder()
    for i, layer in enumerate(model.layers):
        name = {id(model.affine1): "Affine1", id(model.affine2): "Affine2"}.get(id(layer), type(layer).__name__)
        layer_names.append(name)
        recorder.wrap(layer, name)

    # train()과 같은 방식: rng = np.random.default_rng(seed) 후 iterate_minibatches(..., rng=rng)
    rng = np.random.default_rng(CONFIG["seed"])
    batches = iterate_minibatches(x_train, y_train, CONFIG["batch_size"], rng=rng)

    # ---------------- 첫 미니배치: 네 단계를 train()과 같은 순서로 실행 ----------------
    x_batch, y_batch = next(batches)
    params_before = {k: v.copy() for k, v in model.params.items()}
    param_ids_before = {k: id(v) for k, v in model.params.items()}

    logits = model.forward(x_batch, train=True)
    loss = criterion.forward(logits, y_batch)
    dlogits = criterion.backward()
    model.backward(dlogits)
    grads = {k: np.array(v, copy=True) for k, v in model.grads.items()}
    grads_are_layer_arrays = {
        "W1": model.grads["W1"] is model.affine1.dW, "b1": model.grads["b1"] is model.affine1.db,
        "W2": model.grads["W2"] is model.affine2.dW, "b2": model.grads["b2"] is model.affine2.db,
    }
    optimizer.update(model.params, model.grads)

    recorder.enabled = False
    calls = recorder.calls
    call_order = [f'{c["layer"]}.{c["method"]}' for c in calls]
    fwd = {c["layer"]: c for c in calls if c["method"] == "forward"}
    bwd = {c["layer"]: c for c in calls if c["method"] == "backward"}

    # 업데이트 후 같은 배치 손실 (학습 루프에는 없는 관찰용 추가 forward)
    loss_after_same_batch = SoftmaxWithLoss().forward(model.forward(x_batch, train=True), y_batch)

    sgd = {}
    for k in model.params:
        delta = model.params[k] - params_before[k]
        sgd[k] = {
            "shape": list(model.params[k].shape),
            "same_object": id(model.params[k]) == param_ids_before[k],
            "shared_with_layer": (model.params[k] is (model.affine1.W if k == "W1" else model.affine1.b if k == "b1"
                                                       else model.affine2.W if k == "W2" else model.affine2.b)),
            "delta_equals_minus_lr_grad": bool(np.allclose(delta, -CONFIG["lr"] * grads[k])),
            "max_abs_delta": float(f"{np.abs(delta).max():.3e}"),
            "norm_before": r(np.linalg.norm(params_before[k])),
            "norm_after": r(np.linalg.norm(model.params[k])),
            "grad_norm": r(np.linalg.norm(grads[k])),
        }

    a1, re, a2 = fwd["Affine1"], fwd["ReLU"], fwd["Affine2"]
    b_a2, b_re, b_a1 = bwd["Affine2"], bwd["ReLU"], bwd["Affine1"]
    probs = criterion.y_prob
    s = SAMPLE
    relu_mask = re["x"] <= 0

    trace = {
        "meta": {
            "captured_at": datetime.now().isoformat(timespec="seconds"),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "config": CONFIG,
            "model": {"input": 784, "hidden": model.params["W1"].shape[1], "output": model.params["W2"].shape[1],
                      "use_batchnorm": model.use_batchnorm, "use_dropout": model.use_dropout,
                      "layers": layer_names},
            "src_sha1": {f: hashlib.sha1((ROOT / "src" / f).read_bytes()).hexdigest() for f in SRC_FILES},
            "call_order": call_order,
            "sample_index_in_batch": s,
        },
        "batch": {
            "x_shape": list(x_batch.shape), "y_shape": list(y_batch.shape), "x_dtype": str(x_batch.dtype),
            "x_min": r(x_batch.min()), "x_max": r(x_batch.max()),
            "labels_first16": [int(v) for v in y_batch[:16]],
            "sample_label": int(y_batch[s]),
            "sample_pixels": [int(round(v * 255)) for v in x_batch[s]],
            "num_batches_per_epoch": int(np.ceil(len(x_train) / CONFIG["batch_size"])),
            "last_batch_size": int(len(x_train) - (int(np.ceil(len(x_train) / CONFIG["batch_size"])) - 1) * CONFIG["batch_size"]),
            "train_size": int(len(x_train)),
        },
        "affine1": {"x_shape": list(a1["x"].shape), "W_shape": list(model.params["W1"].shape),
                    "b_shape": list(model.params["b1"].shape), "out": stats(a1["out"]),
                    "sample_out_first8": r(a1["out"][s, :8])},
        "relu": {"in_shape": list(re["x"].shape), "out_shape": list(re["out"].shape),
                 "zero_fraction": r(relu_mask.mean()),
                 "sample_in_first8": r(re["x"][s, :8]), "sample_out_first8": r(re["out"][s, :8]),
                 "input_unchanged": bool(np.array_equal(re["x"], a1["out"]))},
        "affine2": {"x_shape": list(a2["x"].shape), "W_shape": list(model.params["W2"].shape),
                    "b_shape": list(model.params["b2"].shape), "logits": stats(a2["out"]),
                    "sample_logits": r(a2["out"][s]), "sample_logits_sum": r(a2["out"][s].sum())},
        "softmax_forward": {"probs_shape": list(probs.shape), "sample_probs": r(probs[s]),
                            "sample_probs_sum": r(probs[s].sum(), 6), "loss": r(loss, 6),
                            "ln10": r(np.log(10), 6), "sample_pred": int(np.argmax(probs[s])),
                            "sample_label": int(y_batch[s]), "sample_p_correct": r(probs[s, y_batch[s]]),
                            "batch_accuracy": r(np.mean(np.argmax(logits, axis=1) == y_batch) * 100, 2),
                            "loss_type": type(loss).__name__},
        "softmax_backward": {"shape": list(dlogits.shape), "sample_row": r(dlogits[s], 5),
                             "sample_row_sum": float(f"{dlogits[s].sum():.2e}"),
                             "total_sum": float(f"{dlogits.sum():.2e}"),
                             "batch_size_divisor": int(dlogits.shape[0])},
        "affine2_backward": {"dout_shape": list(b_a2["dout"].shape), "dW": stats(b_a2["dW"]),
                             "db": stats(b_a2["db"]), "dx": stats(b_a2["dx"]),
                             "db_equals_dout_sum": bool(np.allclose(b_a2["db"], b_a2["dout"].sum(axis=0)))},
        "relu_backward": {"dout_shape": list(b_re["dout"].shape), "dx": stats(b_re["dx"]),
                          "blocked_fraction": r(relu_mask.mean()),
                          "masked_positions_all_zero": bool(np.all(b_re["dx"][relu_mask] == 0))},
        "affine1_backward": {"dout_shape": list(b_a1["dout"].shape), "dW": stats(b_a1["dW"]),
                             "db": stats(b_a1["db"]), "dx": stats(b_a1["dx"])},
        "grads": {"keys": list(grads.keys()), "shapes": {k: list(v.shape) for k, v in grads.items()},
                  "is_layer_array": grads_are_layer_arrays},
        "sgd": {"lr": CONFIG["lr"], "params": sgd, "loss_before": r(loss, 6),
                "loss_after_same_batch": r(loss_after_same_batch, 6)},
    }

    # ---------------- 나머지 첫 epoch: 학습 루프와 같은 네 단계를 계속 ----------------
    batch_losses = [float(loss)]
    for xb, yb in batches:
        lg = model.forward(xb, train=True)
        ls = criterion.forward(lg, yb)
        model.backward(criterion.backward())
        optimizer.update(model.params, model.grads)
        batch_losses.append(float(ls))

    test_logits = model.predict(x_test)
    trace["epoch1"] = {
        "batch_losses": [round(v, 4) for v in batch_losses],
        "second_batch_loss": round(batch_losses[1], 6),
        "epoch_mean_loss": round(float(np.mean(batch_losses)), 4),
        "test_accuracy_after_epoch1": round(float(np.mean(np.argmax(test_logits, axis=1) == y_test) * 100), 2),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    trace["toy"] = toy_example()

    out_path = Path(__file__).resolve().parent / "trace.json"
    out_path.write_text(json.dumps(trace, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved {out_path}")
    print("call order:", " -> ".join(call_order))
    print(f"loss {loss:.4f} -> same batch after SGD {loss_after_same_batch:.4f}, "
          f"epoch1 mean {trace['epoch1']['epoch_mean_loss']}, test acc {trace['epoch1']['test_accuracy_after_epoch1']}%")


if __name__ == "__main__":
    main()
