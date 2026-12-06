# Bayer demosaicing prototype

This fork experiment compares Kornia's `raw_to_rgb` with packed convolution and shifted Bayer phases. The precision-preserving packed stencil restores measured sensor samples after interpolation and computes the missing green samples at autocast precision.

## Reproduce

Run from the repository root with PyTorch, Kornia's dependencies, NumPy, SciPy, and RawPy. The fixture comes from Kornia's RAW tutorial.

```sh
curl -L https://raw.githubusercontent.com/kornia/data/main/raw.dng -o raw.dng
python benchmarks/color/bayer_prototype/probe.py . tutorial-bayer.npz --prepare raw.dng
python benchmarks/color/bayer_prototype/probe.py . tutorial-bayer.npz
python benchmarks/color/bayer_prototype/precise_stencil.py . tutorial-bayer.npz
python benchmarks/color/bayer_prototype/precise_stencil.py . tutorial-bayer.npz --device cuda
```

`probe.py` checks all four Bayer phases and five crop sizes against an independent SciPy reference. It also compares forward and backward timing and can measure compiled paths on CUDA with `--compile-paths`. `precise_stencil.py` checks output dtype, input gradients, and measured-sample round trips for the revised stencil. For its timing and peak arrays, the first entry is Kornia and the second is the prototype.

## Measured tradeoffs

The checks use Kornia main at `c34ec4437b5953abf33d448b80ac837c5bc2760d` and the 1908 × 4032 GRBG fixture with SHA-256 `81de17deda8371352bec4ed8a803b28c24dfc6c7b3dc776d958b7f370cbdc2f6`. In float32, the revised stencil reduced full-image CPU forward and backward time from 705 to 214 ms on the audit host. On an NVIDIA L4 it increased the same workload from 7.23 to 7.97 ms and raised peak additional tensor allocation from 223 to 384 MiB. CPU half-precision inference also slowed on a 256 × 256 crop. The results support further investigation of the CPU backward path. The prototype runs through the scripts in this directory.

[Kornia RAW tutorial](https://www.kornia.org/tutorials/nbs/color_raw_to_rgb.html)
