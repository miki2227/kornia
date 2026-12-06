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

"""Test a general packed stencil while retaining precise measured Bayer samples."""

import argparse
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from probe import PATTERNS, kernel_for


def phase_channels(pattern, device):
    rgb = [i for i in range(12) if pattern[i % 4] == "RGB"[i // 4]]
    missing_green = [i for i in range(4, 8) if i not in rgb]
    return torch.tensor(rgb, device=device), torch.tensor(missing_green, device=device)


def prepared_stencil(image, weights, index, green):
    h, w = image.shape[-2:]
    x = image.reshape(-1, 1, h, w)
    packed = F.pixel_unshuffle(x, 2)
    # Pad before disabling autocast, just as the existing path does. The CPU
    # autocast policy can promote replication padding of a half input to float32.
    expanded = F.pad(packed, (1, 1, 1, 1), mode="replicate")
    with torch.autocast(x.device.type, enabled=False):
        interpolated = F.conv2d(expanded, weights.to(expanded))
    interpolated = interpolated.index_copy(1, index, packed.index_select(1, index.remainder(4)).to(interpolated))
    if torch.is_autocast_enabled(x.device.type) and x.dtype != torch.float64:
        amp = torch.get_autocast_dtype(x.device.type)
        src = expanded.to(amp)
        with torch.autocast(x.device.type, enabled=False):
            estimated_green = F.conv2d(src, weights.index_select(0, green).to(src))
        interpolated = interpolated.index_copy(1, green, estimated_green.to(interpolated))
    return F.pixel_shuffle(interpolated, 2).reshape(*image.shape[:-3], 3, h, w)


def run(project, fixture, device):
    sys.path.insert(0, str(Path(project).resolve()))
    import kornia
    from kornia.color import CFA, raw_to_rgb, rgb_to_raw

    assert Path(kornia.__file__).resolve().is_relative_to(Path(project).resolve())
    torch.set_num_threads(4)
    gpu = device == "cuda"
    if gpu:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    sync = torch.cuda.synchronize if gpu else lambda: None
    data = np.load(fixture)
    pattern = str(data["pattern"])
    im = torch.from_numpy(data["source"]).to(device)
    cfa = (CFA.BG, CFA.GB, CFA.RG, CFA.GR)[PATTERNS.index(pattern)]
    index, green = phase_channels(pattern, device)

    def run_layout(data, amp, grad):
        def reference(x):
            return raw_to_rgb(x, cfa)

        weights = kernel_for(pattern).to(data)

        def stage(x):
            return prepared_stencil(x, weights, index, green)

        upstream = torch.arange(3, dtype=data.dtype, device=device).view(1, 3, 1, 1) / 2

        def step(op):
            x = data.detach().requires_grad_(grad)
            with torch.autocast(device, enabled=amp is not None, dtype=amp):
                y = op(x)
            value = torch.autograd.grad(y, x, upstream.expand_as(y))[0] if grad else None
            return y.detach(), value

        baseline, control = step(reference)
        result, new_grad = step(stage)
        checks = {
            "shape": data.shape,
            "input_dtype": str(data.dtype),
            "amp": str(amp),
            "backward": grad,
            "reference_dtype": str(baseline.dtype),
            "candidate_dtype": str(result.dtype),
            "max_abs": float((result - baseline).abs().max()),
            "max_grad": float((control - new_grad).abs().max()) if grad else None,
            "roundtrip": bool(torch.equal(rgb_to_raw(result, cfa), data)),
        }
        assert result.dtype == baseline.dtype
        assert checks["roundtrip"], "Demosaicing changed measured sensor samples"
        torch.testing.assert_close(result, baseline)
        if grad:
            torch.testing.assert_close(new_grad, control)
        del baseline, result, new_grad, control
        times = [[], []]
        peaks = [[], []]
        ops = [reference, stage]
        for rep in range(8):
            for phase in range(2):
                method = (rep + phase) % 2
                sync()
                if gpu:
                    mem0 = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                result = step(ops[method])
                sync()
                if rep > 0:
                    times[method].append((perf_counter() - start) * 1000)
                    if gpu:
                        peaks[method].append((torch.cuda.max_memory_allocated() - mem0) / 1048576)
                del result
        checks.update(ms=[median(group) for group in times], peaks=[max(group) for group in peaks] if gpu else None)
        print(json.dumps(checks), flush=True)

    for dtype, amp in (
        (torch.float32, None),
        (torch.float64, None),
        (torch.float32, torch.bfloat16),
        (torch.float32, torch.float16),
        (torch.bfloat16, None),
        (torch.float16, None),
    ):
        for grad in (False, True):
            run_layout(im[:256, :256].to(dtype)[None, None].contiguous(), amp, grad)
    for batch, h, w in ((4, 480, 640), (1, *im.shape)):
        for grad in (False, True):
            run_layout(im[:h, :w].expand(batch, 1, -1, -1).contiguous(), None, grad)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("fixture")
    ap.add_argument("--device", default="cpu")
    run(**vars(ap.parse_args()))
