"""Export VOSR 2.0 as one ONNX graph per tile: RGB 0..1 in, restored RGB 0..1 out, both [1, 3, T, T].

The graph holds the whole one-step restoration of one tile: VAE encoding, DINOv2 features of the tile, the DiT with
a fixed noise tensor (seeded), and VAE decoding. With --precision fp16 (default) or bf16 the forward pass is traced under
autocast: the graph holds the casts (TensorRT 10+ builds strongly typed networks, so these types decide the precision of
every layer). bf16 is for TensorRT; ONNX Runtime refuses bfloat16 Einsum, fp16 and fp32 graphs run there too.
The input must already be at the output size (bicubic upscaled for 2x/3x/4x).

    python vosr2_onnx/export.py --models <vsvosr2 model folder> --out vosr2_512.onnx [--tile 512] [--seed 42] [--precision bf16|fp16|fp32]
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch
from torch import nn


def load_vsvosr2():
    try:
        import vsvosr2  # noqa: F401
    except ImportError:
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sys.path.insert(0, os.path.join(os.path.dirname(here), "vsVOSR2"))
    from vsvosr2 import engine

    return engine


class TileNet(nn.Module):
    def __init__(self, engine, model_dir: str, tile: int, seed: int):
        super().__init__()
        LightningDiT, Vae, _ = engine._import_upstream()
        engine._use_compiled(False)  # plain functions: torch.compile would need Triton or a C++ compiler
        from safetensors.torch import load_file

        cpu = torch.device("cpu")
        self.vae = Vae.from_pretrained(os.path.join(model_dir, "qwen_vae")).eval().requires_grad_(False)
        self.venc = engine._load_dinov2(os.path.join(model_dir, "dinov2_vitl14_pretrain.pth"), cpu)
        dit = LightningDiT(**engine.DIT_CONFIG)
        dit.load_state_dict(load_file(os.path.join(model_dir, "vosr2/ema_model.safetensors")), strict=True)
        self.dit = dit.eval().requires_grad_(False)
        cfg = self.vae.config
        self.register_buffer("lat_mean", torch.tensor(cfg.latents_mean).view(1, -1, 1, 1))
        self.register_buffer("lat_inv_std", 1.0 / torch.tensor(cfg.latents_std).view(1, -1, 1, 1))
        self.register_buffer("img_mean", torch.tensor(engine.IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor(engine.IMAGENET_STD).view(1, 3, 1, 1))
        lt = tile // engine.AE_FACTOR
        gen = torch.Generator(device="cuda").manual_seed(seed)  # same generator as vsvosr2 (first tile)
        self.register_buffer("noise", torch.randn((1, 16, lt, lt), generator=gen, device="cuda").cpu())
        self.dinov2_size = engine.DINOV2_SIZE

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        x = rgb.clamp(0.0, 1.0) * 2 - 1
        lat = (self.vae.encode(x).latent_dist.mode() - self.lat_mean) * self.lat_inv_std
        d = nn.functional.interpolate(rgb.clamp(0.0, 1.0), self.dinov2_size, mode="bicubic").clamp(0.0, 1.0)
        d = (d - self.img_mean) / self.img_std
        tokens = self.venc.prepare_tokens_with_masks(d, None)
        for block in self.venc.blocks:
            tokens = block(tokens)
        fea = [tokens[:, 1:]]
        z = self.noise
        t1 = torch.ones(1, device=rgb.device)
        t0 = torch.zeros(1, device=rgb.device)
        u = self.dit(torch.cat([lat, z], 1), t1, t0, fea).float()
        out = self.vae.decode((z - u) / self.lat_inv_std + self.lat_mean, return_dict=False)[0]
        return out.float().clamp(-1.0, 1.0) * 0.5 + 0.5


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="vsvosr2 model folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="fp16")
    ap.add_argument("--opset", type=int, default=22)
    a = ap.parse_args()
    if a.tile % 16:
        raise SystemExit("--tile must be a multiple of 16")
    engine = load_vsvosr2()
    t0 = time.time()
    net = TileNet(engine, a.models, a.tile, a.seed)
    net.dit.forward = net.dit.forward_flexible
    print(f"loaded in {time.time() - t0:.0f}s", file=sys.stderr)
    dummy = torch.rand(1, 3, a.tile, a.tile)
    t0 = time.time()
    low = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(a.precision)
    with torch.no_grad(), torch.autocast("cpu", dtype=low or torch.bfloat16, enabled=low is not None):
        prog = torch.onnx.export(net, (dummy,), input_names=["input"], output_names=["output"], opset_version=a.opset,
                                 dynamo=True, external_data=True, optimize=True)
    print(f"exported in {time.time() - t0:.0f}s", file=sys.stderr)
    out = os.path.abspath(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    prog.save(out, external_data=True)
    fix_graph(out)
    if low is not None:
        print(f"{a.precision} weights: {store_low(out, low) / 2**30:.2f} GiB saved", file=sys.stderr)
    print(out)
    return 0


def fix_graph(path: str) -> None:
    """Graph fixes after the export; the external data file stays as it is.

    - DirectML rejects Reshape with allowzero=1; no target shape here contains 0.
    - Height and width of input and output become symbols: vs-mlrt passes explicit shapes to TensorRT, which
      refuses them for a graph with fixed input dimensions. The graph itself still only works at the tile size.
    """
    import onnx

    model = onnx.load(path, load_external_data=False)
    for node in model.graph.node:
        if node.op_type == "Reshape":
            for attr in node.attribute:
                if attr.name == "allowzero" and attr.i == 1:
                    attr.i = 0
    for value in list(model.graph.input) + list(model.graph.output):
        dims = value.type.tensor_type.shape.dim
        dims[2].dim_param, dims[3].dim_param = "height", "width"
    onnx.save(model, path)


def store_low(path: str, dtype: torch.dtype) -> int:
    """Store weights as bfloat16 or float16 when every use of them is a Cast to that type, and drop those casts.

    Autocast leaves the weights in float32 and casts them in the graph; the cast rounds to nearest even like torch, so
    storing the rounded values gives the runtime the same weights and halves the external data. Returns the bytes saved.
    """
    import onnx
    from onnx import numpy_helper

    model = onnx.load(path)
    graph = model.graph
    consumers = {}
    for node in graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    outputs = {o.name for o in graph.output}
    target = {torch.bfloat16: onnx.TensorProto.BFLOAT16, torch.float16: onnx.TensorProto.FLOAT16}[dtype]
    rename, drop, saved = {}, set(), 0
    for init in graph.initializer:
        if init.data_type != onnx.TensorProto.FLOAT or init.name in outputs:
            continue
        users = consumers.get(init.name, [])
        if not users or not all(n.op_type == "Cast" and onnx.helper.get_attribute_value(n.attribute[0]) == target
                                for n in users):
            continue
        values = torch.from_numpy(numpy_helper.to_array(init).copy()).to(dtype)
        saved += values.numel() * 2
        init.CopyFrom(numpy_helper.from_array(values.view(torch.int16).numpy(), init.name))
        init.data_type = target
        for n in users:
            rename[n.output[0]] = init.name
            drop.add(id(n))
    kept = [n for n in graph.node if id(n) not in drop]
    for node in kept:
        for i, name in enumerate(node.input):
            if name in rename:
                node.input[i] = rename[name]
    del graph.node[:]
    graph.node.extend(kept)
    data = os.path.basename(path) + ".data"
    os.remove(os.path.join(os.path.dirname(path), data))
    onnx.save(model, path, save_as_external_data=True, all_tensors_to_one_file=True, location=data, size_threshold=1024)
    return saved


if __name__ == "__main__":
    raise SystemExit(main())
