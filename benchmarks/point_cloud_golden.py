"""Write ``tests/evidence/point_cloud/golden.json``: OpenRadar's outputs on two small simulated scenes.

The scenes are stored as whole-number samples (like a real converter's), so every platform starts from
exactly the same input. ``tests/test_point_cloud_chain.py`` runs RadarBench on them and compares, without
OpenRadar. The scenes are chosen so that no decision (threshold, neighbour, biggest angle bin) is a near tie:
:func:`margins` measures the closest one and the script refuses to write a scene with a margin under 1e-4.

Needs a clone of github.com/PreSenseRadar/OpenRadar at commit 65bcd62 named by RADARBENCH_OPENRADAR_DIR.
Usage: ``python benchmarks/point_cloud_golden.py``
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

from radarbench import RadarPipeline, Target, simulate_frame, ti_style
from radarbench.validation import point_cloud_chain as pc

OUT = Path(__file__).resolve().parents[1] / "tests" / "evidence/point_cloud/golden.json"


def scene(name):
    wf = pc.golden_waveform(name)
    rng = np.random.default_rng({"2tx_odd": 11, "3tx": 12}[name])
    r_max, v_max = wf.range_axis(None)[-1], wf.max_velocity
    targets = [Target(float(f * r_max), float(v * v_max), float(az), snr_db=float(s), elevation_deg=float(el))
               for f, v, az, el, s in ((0.18, 0.42, -31.0, 9.0, 4.0), (0.37, -0.63, 12.0, -14.0, 1.0),
                                       (0.58, 0.77, 41.0, 5.0, 3.0), (0.80, -0.27, -8.0, 17.0, 2.0))]
    if wf.n_tx == 2:
        targets = [Target(t.range, t.velocity, t.angle_deg, snr_db=t.snr_db) for t in targets]
    raw = simulate_frame(wf, targets, rng=rng) * 200.0
    return wf, np.stack([np.round(raw.real), np.round(raw.imag)], axis=-1).astype("<i2")


def margins(raw, wf) -> float:
    """How far the closest decision is from flipping (log2 units for the detector, relative for the angle)."""
    s = ti_style.TIStyleSettings()
    res = ti_style.ti_style_points(raw, wf, s)
    m, n = res.log_map, res.rd_cube.shape[0]
    out = []
    masks = []
    for cfg, axis in ((s.doppler_cfar, 0), (s.range_cfar, 1)):
        mask, noise = ti_style.log_cfar_1d(m, cfg, n, axis)
        out.append(np.min(np.abs(m - noise - cfg.threshold_db / ti_style.DB_PER_LOG2 * n)))
        masks.append(mask)
    for d, r in np.argwhere(masks[0] & masks[1]):
        rows = [(d - 1) % m.shape[0], d, (d + 1) % m.shape[0]]
        block = m[rows][:, max(r - 1, 0):r + 2]
        out.append(np.min(np.abs(np.delete(block.ravel(), np.argmin(np.abs(block.ravel() - m[d, r]))) - m[d, r])))
    n_az = 8
    for x in res.rd_cube[:n_az, res.cells[:, 0], res.cells[:, 1]].T:
        f = np.sort(np.abs(np.fft.fft(x, 64)))[::-1]
        out.append((f[0] - f[1]) / f[0])
    return float(min(out))


def main() -> None:
    op = pc.load_openradar()
    out = {"what": "Outputs of OpenRadar (github.com/PreSenseRadar/OpenRadar, Apache-2.0, commit "
                   f"{pc.OPENRADAR_COMMIT}, with the changes listed in radarbench.validation.point_cloud_chain.PATCHES) "
                   "on two simulated scenes. samples: base64 of little-endian int16, shape + (real, imaginary).",
           "scenes": []}
    for name in ("2tx_odd", "3tx"):
        wf, samples = scene(name)
        raw = pc.golden_raw(samples)
        m = margins(raw, wf)
        if m < 1e-4:
            raise SystemExit(f"{name}: a decision is within {m:.1e} of flipping; choose another scene")
        ref = pc.reference_stages(raw, wf, op)
        out["scenes"].append({
            "name": name, "margin": m, "shape": list(samples.shape),
            "samples": base64.b64encode(samples.tobytes()).decode(),
            "cells_range_doppler": ref["cells"].tolist(),
            "antennas": [[[float(z.real), float(z.imag)] for z in row] for row in ref["antennas"]],
            "compensated": [[[float(z.real), float(z.imag)] for z in row] for row in ref["compensated"]],
            "log_map_at_cells": ref["log_map"].tolist(),
            "points": pc.reference_points(raw, wf, op).tolist(),
            "default_chain": pc.rows_from_detections(RadarPipeline(wf).process(raw).detections).tolist()})
        print(name, "margin", m, "points", len(out["scenes"][-1]["points"]), "default chain",
              len(out["scenes"][-1]["default_chain"]))
    OUT.write_text(json.dumps(out) + "\n")
    print(OUT, OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
