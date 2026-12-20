"""Compare the exported tile graph with the same computation in torch on one tile.

    python vosr2_onnx/verify.py <graph.onnx> --models <vsvosr2 model folder> --image <png> [--tile 512] [--precision fp16|bf16|fp32] [--provider cpu|cuda]

The image is cropped (top left) to the tile size of the graph; the PSNR of ONNX Runtime against torch is printed.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export import TileNet, load_vsvosr2  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx")
    ap.add_argument("--models", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--tile", type=int, default=512, help="tile size the graph was exported for")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="fp16")
    ap.add_argument("--provider", choices=("cpu", "cuda"), default="cpu")
    a = ap.parse_args()
    import cv2
    import onnxruntime as ort

    sess = ort.InferenceSession(a.onnx, providers=["CUDAExecutionProvider" if a.provider == "cuda" else "CPUExecutionProvider"])
    t = a.tile
    img = cv2.imread(a.image, cv2.IMREAD_COLOR)[:t, :t, ::-1].astype(np.float32) / 255.0
    if img.shape[:2] != (t, t):
        raise SystemExit(f"image must be at least {t}x{t}")
    x = np.ascontiguousarray(img.transpose(2, 0, 1)[None])
    got = sess.run(None, {"input": x})[0]
    net = TileNet(load_vsvosr2(), a.models, t, a.seed)
    net.dit.forward = net.dit.forward_flexible
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.float16 if a.precision == "fp16" else torch.bfloat16, enabled=a.precision != "fp32"):
        ref = net(torch.from_numpy(x)).float().numpy()
    mse = float(((got - ref) ** 2).mean())
    print(f"PSNR onnxruntime vs torch: {10 * np.log10(1 / max(mse, 1e-20)):.2f} dB, max diff {np.abs(got - ref).max():.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
