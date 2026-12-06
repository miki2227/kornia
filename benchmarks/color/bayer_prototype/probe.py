# LICENSE HEADER MANAGED BY add-license-header
#
# Copyright 2018 Kornia Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""Compare Bayer demosaicing operators on the tutorial RAW image."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

SHA = "c34ec4437b5953abf33d448b80ac837c5bc2760d"
PHASES = ((0, 0), (0, 1), (1, 0), (1, 1))
PATTERNS = ("RGGB", "GRBG", "BGGR", "GBRG")


def stencil(pattern, color, phase):
    if pattern[phase] == color:
        return ((0, 0),)
    if color == "G":
        return ((-1, 0), (1, 0), (0, -1), (0, 1))
    sy, sx = PHASES[pattern.index(color)]
    py, px = PHASES[phase]
    return tuple((dy, dx) for dy in ((0,) if sy == py else (-1, 1)) for dx in ((0,) if sx == px else (-1, 1)))


def packed_rules(pattern):
    return tuple(
        tuple(
            (((py + dy) % 2) * 2 + (px + dx) % 2, (py + dy) // 2, (px + dx) // 2)
            for dy, dx in stencil(pattern, color, phase)
        )
        for color in "RGB"
        for phase, (py, px) in enumerate(PHASES)
    )


def kernel_for(pattern):
    matrix = torch.zeros((12, 4, 3, 3), dtype=torch.float64)
    for out, samples in enumerate(packed_rules(pattern)):
        for plane, dy, dx in samples:
            matrix[out, plane, 1 + dy, 1 + dx] = 1 / len(samples)
    return matrix


def packed_conv(raw, weights):
    space = raw.shape[-2:]
    packed = F.pixel_unshuffle(raw.reshape(-1, 1, *space), 2)
    packed = F.pad(packed, [1, 1, 1, 1], mode="replicate")
    rgb = F.pixel_shuffle(F.conv2d(packed, weights), 2)
    return rgb.reshape(*raw.shape[:-3], 3, *space)


def packed_shift(raw, rules):
    h, w = raw.shape[-2:]
    rows, cols = h // 2, w // 2
    x = raw.reshape(-1, 1, h, w)
    planes = [F.pad(x[:, 0, py::2, px::2], [1, 1, 1, 1], mode="replicate") for py, px in PHASES]
    result = []
    for samples in rules:
        terms = [planes[plane][:, 1 + dy : 1 + dy + rows, 1 + dx : 1 + dx + cols] for plane, dy, dx in samples]
        weighted = terms[0]
        for term in terms[1:]:
            weighted = weighted + term
        result.append(weighted * (1 / len(samples)) if len(samples) > 1 else weighted)
    rgb = F.pixel_shuffle(torch.stack(result, dim=1), 2)
    return rgb.reshape(*raw.shape[:-3], 3, h, w)


def independent(raw, pattern):
    from scipy.ndimage import correlate

    inp = raw.detach().cpu().numpy().astype(np.float64)
    rgb = np.zeros((*inp.shape[:-3], 3, *inp.shape[-2:]), dtype=np.float64)
    masks = np.zeros_like(rgb, dtype=bool)
    for i, (y, x) in enumerate(PHASES):
        masks[..., "RGB".index(pattern[i]), y::2, x::2] = True
    # Each bilinear estimate is a convolution of CFA samples divided by the
    # same convolution of support. Reflecting the full Bayer mosaic uses each
    # nearest valid sample twice at its truncation boundary, as appropriate.
    for c in range(3):
        k = np.asarray(
            [[0, 1, 0], [1, 4, 1], [0, 1, 0]] if c == 1 else [[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float64
        )
        k = k.reshape((1,) * (inp.ndim - 3) + (3, 3))
        support = masks[..., c, :, :]
        measured = np.where(support, inp[..., 0, :, :], 0)
        known = correlate(support.astype(np.float64), k, mode="mirror")
        value = correlate(measured, k, mode="mirror") / known
        rgb[..., c, :, :] = np.where(support, measured, value)
    return torch.as_tensor(rgb, dtype=raw.dtype, device=raw.device)


def prepare(source, out):
    import rawpy

    with rawpy.imread(str(source)) as dng:
        colors = dng.raw_colors_visible
        names = str(dng.color_desc, "ascii")
        pattern = "".join(names[i] for i in colors[:2, :2].flatten())
        assert pattern in PATTERNS
        source_image = dng.raw_image_visible.copy()
        h, w = map(int, source_image.shape)
        hs, ws = h - h % 2, w - w % 2
        black = np.asarray(dng.black_level_per_channel, dtype=np.float32)[colors[:hs, :ws]]
        image = ((source_image[:hs, :ws].astype(np.float32) - black) / (dng.white_level - black)).clip(0, 1)
        print(
            json.dumps(
                {
                    "shape": source_image.shape,
                    "crop_shape": image.shape,
                    "cfa": pattern,
                    "white": dng.white_level,
                    "version": rawpy.__version__,
                    "black": dng.black_level_per_channel,
                    "sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest(),
                }
            ),
            flush=True,
        )
        np.savez(out, source=image, pattern=pattern)


def check_all_patterns(im, actual_pattern, cfas, device, rng):
    from kornia.color import raw_to_rgb, rgb_to_raw

    # Equivalent phases are obtained by sub-cropping the actual Bayer lattice.
    phase_shifts = {
        tuple(np.roll(np.array(list(actual_pattern)).reshape(2, 2), (-dy, -dx), axis=(0, 1)).flatten()): (dy, dx)
        for dy, dx in PHASES
    }
    for pattern, cfa in zip(PATTERNS, cfas):
        dy, dx = phase_shifts[tuple(pattern)]
        for h, w in [(2, 2), (2, 18), (12, 2), (40, 64), (128, 256)]:
            a = im[dy : dy + h, dx : dx + w][None, None].double().requires_grad_()
            theory = independent(a, pattern)
            weight = torch.rand(theory.shape, device=device, dtype=a.dtype, generator=rng)
            expected = raw_to_rgb(a, cfa)
            assert torch.allclose(expected, theory, atol=4e-15, rtol=0)
            gd = torch.autograd.grad(expected, a, weight)[0]
            for value in (packed_conv(a, kernel_for(pattern).to(a)), packed_shift(a, packed_rules(pattern))):
                grad = torch.autograd.grad(value, a, weight)[0]
                torch.testing.assert_close(value, theory, rtol=0, atol=4e-15)
                torch.testing.assert_close(grad, gd, rtol=0, atol=5e-14)
                assert torch.equal(rgb_to_raw(value, cfa), a)
    print(json.dumps({"case": "all_cfas", "cfas": 4, "sizes": 5, "candidates": 2, "ok": True}), flush=True)


def probe_dtypes(im, actual_pattern, cfa, rules, device):
    from kornia.color import raw_to_rgb, rgb_to_raw

    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        roi = im[:376, :624].to(dtype).reshape(1, 1, 376, 624)
        for amp in (None, dtype):
            if amp == torch.float32:
                continue
            for fn in (raw_to_rgb, packed_conv, packed_shift):
                name = fn.__name__
                try:
                    x = roi.detach().requires_grad_()
                    arg = (
                        cfa
                        if name == "raw_to_rgb"
                        else kernel_for(actual_pattern).to(dtype=x.dtype, device=x.device)
                        if name == "packed_conv"
                        else rules
                    )
                    with torch.autocast(device, dtype=amp, enabled=amp is not None):
                        result = fn(x, arg)
                    oracle = raw_to_rgb(x.double().detach(), cfa)
                    difference = float((result.detach() - oracle).abs().max())
                    (g,) = torch.autograd.grad(result.float().square().mean(), x)
                    print(
                        json.dumps(
                            {
                                "case": "dtype",
                                "method": name,
                                "dtype": str(dtype),
                                "amp": str(amp),
                                "result_dtype": str(result.dtype),
                                "max_oracle_abs": difference,
                                "measured_exact": bool(torch.equal(rgb_to_raw(result.detach(), cfa), x)),
                                "grad_finite": bool(g.isfinite().all()),
                            }
                        ),
                        flush=True,
                    )
                except RuntimeError as error:
                    print(
                        json.dumps(
                            {
                                "case": "dtype_error",
                                "method": name,
                                "dtype": str(dtype),
                                "amp": str(amp),
                                "error": str(error)[:320],
                            }
                        ),
                        flush=True,
                    )
    for dtype in (torch.bfloat16, torch.float16):
        for f in (raw_to_rgb, packed_conv, packed_shift):
            x = im[:376, :624][None, None]
            arg = cfa if f is raw_to_rgb else kernel_for(actual_pattern).to(x) if f is packed_conv else rules
            oracle = raw_to_rgb(x.double(), cfa)
            with torch.autocast(device, dtype=dtype):
                result = f(x, arg)
            print(
                json.dumps(
                    {
                        "case": "fp32_under_autocast",
                        "method": f.__name__,
                        "amp": str(dtype),
                        "result_dtype": str(result.dtype),
                        "max_oracle_abs": float((result - oracle).abs().max()),
                        "measured_exact": bool(torch.equal(rgb_to_raw(result, cfa), x)),
                    }
                ),
                flush=True,
            )


def benchmark(im, actual_pattern, cfa, rules, device, rng, compile_paths):
    from kornia.color import raw_to_rgb

    cuda = device == "cuda"
    sync = torch.cuda.synchronize if cuda else lambda: None
    for b, h, w in ((1, 256, 256), (4, 480, 640), (1, 1080, 1920), (1, *im.shape)):
        tile = im[:h, :w].expand(b, 1, -1, -1).contiguous()
        weights = kernel_for(actual_pattern).to(tile)

        def baseline(x):
            return raw_to_rgb(x, cfa)

        def conv(x, weights=weights):
            return packed_conv(x, weights)

        def shift(x):
            return packed_shift(x, rules)

        methods = {"eager": baseline, "conv": conv, "shift": shift}
        if compile_paths and h == 480:
            methods["eager_compiled"] = torch.compile(baseline, fullgraph=True)
            methods["shift_compiled"] = torch.compile(shift, fullgraph=True)

        for use_grad in (False, True) if h < 2000 else (False,):
            upstream = torch.rand((b, 3, *tile.shape[-2:]), device=device, generator=rng) if use_grad else None

            def step(fn, tile=tile, use_grad=use_grad, upstream=upstream):
                x = tile.detach().requires_grad_(use_grad)
                y = fn(x)
                g = torch.autograd.grad(y, x, upstream)[0] if use_grad else None
                return y.detach(), g

            base = step(baseline)
            sample = {}
            for name, fn in methods.items():
                try:
                    a, g = step(fn)
                    err = [float((a - base[0]).abs().max()), float((g - base[1]).abs().max()) if use_grad else None]
                    sample[name] = (fn, err, [], [])
                    del a, g
                except (RuntimeError, NotImplementedError) as error:
                    print(
                        json.dumps(
                            {
                                "case": "failure",
                                "method": name,
                                "shape": tile.shape,
                                "backward": use_grad,
                                "error": str(error)[:400],
                            }
                        ),
                        flush=True,
                    )
            keys = list(sample)
            for rep in range(7):
                for i in range(len(keys)):
                    fn, _, times, peaks = sample[keys[(rep + i) % len(keys)]]
                    sync()
                    if cuda:
                        initial_mem = torch.cuda.memory_allocated()
                        torch.cuda.reset_peak_memory_stats()
                    start = perf_counter()
                    both = step(fn)
                    sync()
                    times.append(1e3 * (perf_counter() - start))
                    if cuda:
                        peaks.append((torch.cuda.max_memory_allocated() - initial_mem) / 1048576)
                    del both
            for name, (_, error, times, peaks) in sample.items():
                print(
                    json.dumps(
                        {
                            "case": "timing",
                            "method": name,
                            "shape": tile.shape,
                            "backward": use_grad,
                            "error": error,
                            "median_ms": median(times),
                            "raw_ms": times,
                            "peak_mib": max(peaks) if peaks else None,
                        }
                    ),
                    flush=True,
                )


def run(kornia_dir, fixture, device, compile_paths):
    sys.path.insert(0, str(Path(kornia_dir).resolve()))
    import kornia
    from kornia.color import CFA

    assert Path(kornia.__file__).resolve().parent == Path(kornia_dir).resolve() / "kornia"
    torch.set_num_threads(4)
    cuda = device == "cuda"
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    print(
        json.dumps(
            {
                "kornia": kornia.__file__,
                "torch": torch.__version__,
                "executable": sys.executable,
                "pin": SHA,
                "device": torch.cuda.get_device_name() if cuda else "cpu",
            }
        ),
        flush=True,
    )
    data = np.load(fixture)
    im = torch.from_numpy(data["source"]).to(device)
    actual_pattern = str(data["pattern"])
    initial = PATTERNS.index(actual_pattern)
    cfas = (CFA.BG, CFA.GB, CFA.RG, CFA.GR)
    rng = torch.Generator(device=device).manual_seed(7883)
    if not cuda:
        check_all_patterns(im, actual_pattern, cfas, device, rng)
    cfa = cfas[initial]
    rules = packed_rules(actual_pattern)
    probe_dtypes(im, actual_pattern, cfa, rules, device)
    benchmark(im, actual_pattern, cfa, rules, device, rng, compile_paths)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kornia_dir")
    p.add_argument("fixture")
    p.add_argument("--device", default="cpu")
    p.add_argument("--compile-paths", action="store_true")
    p.add_argument("--prepare")
    a = p.parse_args()
    if a.prepare:
        prepare(a.prepare, a.fixture)
    else:
        run(a.kornia_dir, a.fixture, a.device, a.compile_paths)
