# VOSR 2.0 ONNX export for vs-mlrt

Exports [VOSR 2.0](https://github.com/cswry/VOSR) (one-step diffusion super-resolution) as one ONNX graph per
tile, so it runs through [vs-mlrt](https://github.com/AmusementClub/vs-mlrt) with TensorRT in VapourSynth.

The model code comes from the [vsvosr2](https://github.com/Selur/vsVOSR2) package (VOSR and DINOv2 code, both
Apache-2.0); this project only builds and checks the graph.

## Exported graph

- Input `input` and output `output`: `[1, 3, T, T]` RGB 0..1, `T` = `--tile` (default 512, the training size).
  The input must already be at the output size: resize with bicubic (b=0, c=0.5) first for 2x/3x/4x.
- Inside: VAE encoding of the tile, DINOv2-L features of the tile (resized to 448x448, tokens after block 17), the
  DiT with a fixed noise tensor (`--seed`, default 42), VAE decoding.
- `--precision bf16` (default) traces the forward pass under autocast: the graph holds the casts to bfloat16, which
  TensorRT 10+ (strongly typed) follows. `--precision fp32` keeps everything in float32.
- Opset 22 (the first with bfloat16 `Conv`), dynamo exporter; height and width of input and output are symbols,
  because vs-mlrt hands explicit shapes to TensorRT, which refuses them for fixed inputs. The graph still only works
  at the tile size.
- Weights are stored as external data next to the graph (`<name>.onnx.data`, about 6.7 GB).
- Unlike vsvosr2, the VAE sees one tile at a time and vs-mlrt cuts the overlap instead of blending it. The graph
  does no color matching; vsvosr2's `wavelet` (low frequencies of the bicubic input, Gaussian sigma 5) can follow in
  VapourSynth on the whole frame.

## Usage

```
python vosr2_onnx/export.py --models <vsvosr2 model folder> --out onnx/vosr2_512.onnx
python vosr2_onnx/export.py --models <vsvosr2 model folder> --out onnx_fp32/vosr2_512.onnx --precision fp32
python vosr2_onnx/verify.py onnx_fp32/vosr2_512.onnx --models <vsvosr2 model folder> --image tile.png --precision fp32 --provider cuda
```

```python
import vsmlrt

lq = clip.resize.Bicubic(clip.width * 2, clip.height * 2, format=vs.RGBS, filter_param_a=0, filter_param_b=0.5)
sr = vsmlrt.inference(lq, network_path="vosr2_512.onnx", tilesize=(512, 512), overlap=(64, 64),
                      backend=vsmlrt.Backend.TRT(fp16=False))
```

Leave `fp16`/`bf16` of the backend off: the precision is in the graph.

The bf16 graph is for TensorRT only: ONNX Runtime (and with it DirectML) rejects bfloat16 inputs of `Einsum` in every
opset (and of `Conv` before opset 22). `verify.py` therefore checks the export logic on a `--precision fp32` graph.

Requirements: torch, onnx, onnxscript, safetensors, diffusers, timm, einops and vsvosr2 with its model files;
onnxruntime for `verify.py`.

## Licence

Apache-2.0, see `LICENSE`.
