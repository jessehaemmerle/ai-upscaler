#!/usr/bin/env python3
"""Prüft die von Rust erzeugten ONNX-Modelle gegen die PyTorch-Referenz (spandrel).

Nur für Entwickler: braucht torch, spandrel, onnx, onnxruntime.
Vorher: cargo test -p upscaler-core --test models   (schreibt target/onnx-ref/*.onnx)
"""
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from spandrel import ModelLoader

root = Path(__file__).resolve().parent.parent
ref = root / "target" / "onnx-ref"
models = root / "test-models"

CASES = [
    # (onnx, pth, toleranz, downscale)
    ("compact.onnx", "realesr-general-x4v3.pth", 1e-3, False),
    ("compact_fp16.onnx", "realesr-general-x4v3.pth", 2e-2, False),
    ("compact_down.onnx", "realesr-general-x4v3.pth", 1e-3, True),
    ("rrdb4.onnx", "RealESRGAN_x4plus.pth", 1e-3, False),
    ("rrdb2.onnx", "RealESRGAN_x2plus.pth", 1e-3, False),
]


def lanczos_down2_reference(y: np.ndarray) -> np.ndarray:
    """Unabhängige Referenz: separable Lanczos-3-Verkleinerung, Randpixel wiederholt."""
    def kernel(x):
        x = np.asarray(x, dtype=np.float64)
        out = np.sinc(x) * np.sinc(x / 3)
        out[np.abs(x) >= 3] = 0
        return out

    def down_axis(a, axis):
        n = a.shape[axis]
        out_n = n // 2
        res = []
        for i in range(out_n):
            center = 2 * i + 0.5
            js = np.arange(int(np.floor(center - 6)), int(np.ceil(center + 6)) + 1)
            w = kernel((js - center) / 2)
            w = w / w.sum()
            idx = np.clip(js, 0, n - 1)
            res.append(np.tensordot(np.take(a, idx, axis=axis), w, axes=([axis], [0])))
        return np.stack(res, axis=axis)

    return down_axis(down_axis(y.astype(np.float64), 2), 3).astype(np.float32)


def main() -> int:
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    # strukturiertes Testbild (Kanten + Rauschen), ungerade Größe für Compact
    failed = False
    for onnx_name, pth_name, tol, down in CASES:
        path = ref / onnx_name
        onnx.checker.check_model(str(path))
        h, w = (48, 40) if "rrdb2" in onnx_name else (37, 29) if "compact" in onnx_name else (32, 24)
        x = rng.random((1, 3, h, w), dtype=np.float32)
        x[:, :, h // 3 : h // 2, :] = 0.9  # harte Kante
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        got = sess.run(["output"], {"input": x})[0]
        net = ModelLoader().load_from_file(str(models / pth_name)).model.eval()
        with torch.no_grad():
            want = net(torch.from_numpy(x)).numpy()
        if down:
            want = lanczos_down2_reference(want)
        meta = {p.key: p.value for p in onnx.load(str(path)).metadata_props}
        err = float(np.abs(got - want).max()) if got.shape == want.shape else float("inf")
        ok = err < tol
        failed |= not ok
        print(f"{'OK ' if ok else 'FAIL'} {onnx_name:20s} shape={got.shape} ref={want.shape} max|Δ|={err:.2e} (tol {tol}) meta={meta}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
