"""From scored points to numbers with 95 % intervals. Blocks of 0.3 s are the independent samples, never points or frames."""

from __future__ import annotations

import numpy as np

from .recordings import LEVEL_DEG
from .scoring import _I, SWEEP_FROM_DB, V_OK

N_BOOT = 1000


class Table:
    """The scored points of one chain over some recordings, grouped by block for the bootstrap."""

    def __init__(self, collected: list, chain: str, min_quality: float | None = None):
        p = np.concatenate([c["points"][chain] for c in collected])
        self.p = p if min_quality is None else p[p[:, _I["q"]] >= min_quality]
        self.blocks = [(c["rec"], b) for c in collected for b in sorted({b for b, _ in c["frames"]})]
        self.frames_per_block = np.array(
            [sum(bb == b for bb, _ in c["frames"]) for c in collected for b in sorted({b for b, _ in c["frames"]})]
        )
        index = {key: i for i, key in enumerate(self.blocks)}
        self.group = np.array([index[(int(a), int(b))] for a, b in self.p[:, :2]], int)
        self.rec = np.array([a for a, _ in self.blocks])

    def __getitem__(self, name):
        return self.p[:, _I[name]]

    def sums(self, values, mask=None):
        """Per block: sum of ``values`` over the points in ``mask``."""
        v = np.asarray(values, float)
        v = np.broadcast_to(v, len(self.p)) if v.ndim == 0 else v
        if mask is not None:
            v = np.where(mask, v, 0.0)
        return np.bincount(self.group, weights=np.nan_to_num(v), minlength=len(self.blocks))

    def cells(self):
        """Per block: number of distinct (frame, range 0.25 m, azimuth, elevation) cells holding a supported point."""
        ok = (self["support"] > 0) & (self["in_fov"] > 0)
        key = np.unique(np.column_stack([self.group[ok], self["frame"][ok], self["cell"][ok]]), axis=0)
        return np.bincount(key[:, 0].astype(int), minlength=len(self.blocks)).astype(float)


def draws(table: Table, n_boot: int = N_BOOT, seed: int = 0) -> np.ndarray:
    """How often each block is drawn, (n_boot, blocks): blocks are resampled with replacement within each recording."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n_boot, len(table.blocks)))
    for r in np.unique(table.rec):
        ix = np.flatnonzero(table.rec == r)
        out[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), n_boot)
    return out


def ratio(num, den, w) -> dict:
    """Pooled ``sum(num) / sum(den)`` with the 95 % block-bootstrap interval; ``num`` may be a difference."""
    with np.errstate(all="ignore"):
        b = (w @ num) / (w @ den)
        v = float(np.sum(num) / np.sum(den)) if np.sum(den) else float("nan")
    b = b[np.isfinite(b)]
    ci = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))] if len(b) else [float("nan")] * 2
    return {"value": v, "ci": ci}


def median_abs(table: Table, values, mask, w) -> dict:
    """Median of |values| over the points in ``mask``, with the block-bootstrap interval (weighted medians)."""
    ok = mask & np.isfinite(values)
    v, g = np.abs(values[ok]), table.group[ok]
    if not len(v):
        return {"value": float("nan"), "ci": [float("nan")] * 2}
    o = np.argsort(v)
    v, g = v[o], g[o]
    b = []
    for row in w:
        c = np.cumsum(row[g])
        if c[-1] > 0:
            b.append(v[np.searchsorted(c, 0.5 * c[-1])])
    return {"value": float(np.median(v)), "ci": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}


BANDS_R = ((1.0, 4.0), (4.0, 8.0), (8.0, 12.0))
BANDS_EL = ((-90.0, -10.0), (-10.0, 10.0), (10.0, 90.0))  # degrees from level


def summary(t: Table, mask=None, n_boot: int = N_BOOT) -> dict:
    """Every score of one chain (bar items a, b and d) over the points in ``mask``: value, interval and chance."""
    w = draws(t, n_boot)
    m = np.ones(len(t.p), bool) if mask is None else mask
    fov = m & (t["in_fov"] > 0)
    n_fov, n_all = t.sums(1.0, fov), t.sums(1.0, m)
    frames = t.frames_per_block.astype(float)
    up, down = m & (t["claim_el"] > 0), m & (t["claim_el"] < 0)
    side = m & (t["claim_az"] > 0)
    los = fov & np.isfinite(t["los"])
    losc = fov & np.isfinite(t["los_chance"])
    near = los & (np.abs(t["los"]) < 0.4)
    vok, vch = np.abs(t["ev"]) < V_OK, np.abs(t["ev_chance"]) < V_OK

    def share(name, k):
        return ratio(t.sums(t[name], k), t.sums(1.0, k), w)

    def gain(a, b, k):
        return ratio(t.sums(t[a] - t[b], k), t.sums(1.0, k), w)

    out = {
        "frames": int(frames.sum()),
        "blocks": len(t.blocks),
        "points": int(n_all.sum()),
        "points_per_frame": ratio(n_all, frames, w),
        "in_lidar_view": ratio(n_fov, n_all, w),
        "support": {**share("support", fov), "chance": share("support_chance", fov)["value"]},
        "support_minus_chance": gain("support", "support_chance", fov),
        "unsupported_per_frame": ratio(n_fov - t.sums(t["support"], fov), frames, w),
        "supported_cells_per_frame": ratio(t.cells(), frames, w) if mask is None else None,
        "velocity_median_abs": {
            **median_abs(t, t["ev"], m, w),
            "chance": median_abs(t, t["ev_chance"], m, w[:2])["value"],
        },
        "velocity_signed_median": float(np.median(t["ev"][m])) if m.any() else float("nan"),
        "velocity_ok": {**ratio(t.sums(vok, m), n_all, w), "chance": ratio(t.sums(vch, m), n_all, w)["value"]},
        "velocity_ok_minus_chance": ratio(t.sums(vok.astype(float) - vch, m), n_all, w),
        "range_los": {
            "points": int(los.sum()),
            "within_0.2m": ratio(t.sums(np.abs(t["los"]) < 0.2, los), t.sums(1.0, los), w),
            "chance": float(np.mean(np.abs(t["los_chance"][losc]) < 0.2)) if losc.any() else float("nan"),
            "signed_median_m": float(np.median(t["los"][near])) if near.any() else float("nan"),
            "median_abs_m": median_abs(t, t["los"], near, w),
        },
    }
    for name, k in (("height_up", up), ("height_down", down)):
        out[name] = {
            "points": int(k.sum()),
            "measured": share("el_map", k),
            "mirrored": share("el_map_mirror", k)["value"],
            "level": share("el_map_level", k)["value"],
            "minus_mirrored": gain("el_map", "el_map_mirror", k),
            "minus_level": gain("el_map", "el_map_level", k),
            "speed_ok": share("el_v", k),
            "speed_ok_minus_mirrored": gain("el_v", "el_v_mirror", k),
        }
    out["side"] = {
        "points": int(side.sum()),
        "measured": share("az_scan", side),
        "mirrored": share("az_scan_mirror", side)["value"],
        "minus_mirrored": gain("az_scan", "az_scan_mirror", side),
        "speed_ok": share("az_v", side),
        "speed_ok_minus_mirrored": gain("az_v", "az_v_mirror", side),
    }
    return out


def bands(t: Table, n_boot: int = N_BOOT) -> dict:
    """Support and velocity per range band and per band of elevation from level."""
    out = {}
    lvl = t["el"] - LEVEL_DEG
    for name, v, bs in (("range", t["r"], BANDS_R), ("elevation", lvl, BANDS_EL)):
        for lo, hi in bs:
            s = summary(t, (v >= lo) & (v < hi), n_boot)
            out[f"{name} {lo:g}..{hi:g}"] = {
                k: s[k]
                for k in (
                    "points",
                    "support",
                    "support_minus_chance",
                    "velocity_median_abs",
                    "velocity_ok_minus_chance",
                )
            }
    return out


def versus(a: Table, b: Table, n_boot: int = N_BOOT) -> dict:
    """Chain ``a`` against chain ``b`` on the same blocks (paired): unsupported share, supported cells, velocity."""
    w = draws(a, n_boot)

    def miss(t):
        f = t["in_fov"] > 0
        n = t.sums(1.0, f)
        return n - t.sums(t["support"], f), n

    (ua, na), (ub, nb) = miss(a), miss(b)
    with np.errstate(all="ignore"):
        d = (w @ ua) / (w @ na) - (w @ ub) / (w @ nb)
        q = (w @ a.cells()) / (w @ b.cells())
    va, vb = median_abs(a, a["ev"], np.ones(len(a.p), bool), w), median_abs(b, b["ev"], np.ones(len(b.p), bool), w)
    med = []
    sa, sb = np.argsort(np.abs(a["ev"])), np.argsort(np.abs(b["ev"]))
    for row in w:
        m = []
        for t, o in ((a, sa), (b, sb)):
            c = np.cumsum(row[t.group[o]])
            m.append(np.abs(t["ev"][o[np.searchsorted(c, 0.5 * c[-1])]]))
        med.append(m[0] - m[1])

    def ci(v):
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    return {
        "unsupported_share_difference": {"value": float(ua.sum() / na.sum() - ub.sum() / nb.sum()), "ci": ci(d)},
        "supported_cells_ratio": {"value": float(a.cells().sum() / b.cells().sum()), "ci": ci(q)},
        "velocity_median_difference": {"value": va["value"] - vb["value"], "ci": ci(med)},
    }


def equal_false_points(collected: list, chain: str, against: str, n_boot: int = N_BOOT) -> dict:
    """Lower ``chain``'s quality limit until it has as many unsupported points as ``against``; compare the cells found."""
    ref = Table(collected, against)
    bad = float(np.sum((ref["in_fov"] > 0) & (ref["support"] == 0)))
    t = Table(collected, chain)
    wrong = np.sort(t["q"][(t["in_fov"] > 0) & (t["support"] == 0)])[::-1]
    limit = float(wrong[int(bad) - 1]) if len(wrong) >= bad else SWEEP_FROM_DB
    return {
        "quality_limit_db": limit,
        "reached": bool(len(wrong) >= bad),
        **versus(Table(collected, chain, limit), ref, n_boot),
    }


def agreement(collected: list, n_boot: int = N_BOOT) -> dict:
    """The board's own list beside the TI-style chain with its settings (bar item c1)."""
    a = np.concatenate([c["board"] for c in collected])
    blocks = [(c["rec"], b) for c in collected for b in sorted({b for b, _ in c["frames"]})]
    index = {k: i for i, k in enumerate(blocks)}
    g = np.array([index[(int(r), int(b))] for r, b in a[:, :2]])
    rng = np.random.default_rng(0)
    w = np.zeros((n_boot, len(blocks)))
    rec = np.array([r for r, _ in blocks])
    for r in np.unique(rec):
        ix = np.flatnonzero(rec == r)
        w[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), n_boot)

    def s(col, mask=None):
        return np.bincount(g, weights=a[:, col] * (1 if mask is None else mask), minlength=len(blocks))

    free = a[:, 9] == 0
    return {
        "frames": len(a),
        "capped_frames": int((~free).sum()),
        "board_points": int(a[:, 3].sum()),
        "board_cells_found": ratio(s(4), s(3), w),
        "board_points_found": ratio(s(5), s(3), w),
        "chance": ratio(s(6), s(3), w)["value"],
        "ours_found_on_uncapped_frames": ratio(s(8, free), s(7, free), w),
    }
