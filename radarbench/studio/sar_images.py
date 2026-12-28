"""SAR mode: forming an image per chain, and comparing the two images."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace

import numpy as np

from .scores import BIN_FRACTION, GateResult, num

SAR_ROWS = (
    "n_found",
    "range_error_m",
    "cross_range_error_m",
    "range_res_m",
    "cross_range_res_m",
    "pslr_db",
    "islr_db",
    "ms",
)
SAR_HIGHER_IS_BETTER = {
    "n_found": True,
    "range_error_m": False,
    "cross_range_error_m": False,
    "range_res_m": False,
    "cross_range_res_m": False,
    "pslr_db": False,
    "islr_db": False,
    "ms": False,
}
SAR_UNITS = {
    "n_found": "",
    "range_error_m": "m",
    "cross_range_error_m": "m",
    "range_res_m": "m",
    "cross_range_res_m": "m",
    "pslr_db": "dB",
    "islr_db": "dB",
    "ms": "ms",
}
SAR_TRUTH_ROWS = (
    "n_found",
    "range_error_m",
    "cross_range_error_m",
    "range_res_m",
    "cross_range_res_m",
    "pslr_db",
    "islr_db",
)
SAR_HELP = {
    "n_found": "Point targets whose image peak lies within about 2 resolution cells of the truth (higher is better).",
    "range_error_m": "RMS distance between each target's image peak and its true position, along range (lower is better).",
    "cross_range_error_m": "RMS peak-position error along the rail direction (cross-range).",
    "range_res_m": "Measured -3 dB width of a target's peak along range. Theory: about c / (2 x bandwidth), "
    "widened by the window. Smaller = two nearby objects can be told apart.",
    "cross_range_res_m": "Measured -3 dB width along cross-range. Theory: wavelength x range / (2 x rail length).",
    "pslr_db": "Peak sidelobe ratio: the strongest sidelobe relative to the peak. -13.3 dB for no window (sinc); "
    "a Hann window lowers it to about -31 dB but widens the peak. More negative = a strong target hides "
    "fewer weak neighbours. This row is the WORST of the range and cross-range cuts, so a range window "
    "alone does not lower it while the cross-range sidelobes (no taper along the rail) stay at -13 dB.",
    "islr_db": "Integrated sidelobe ratio: all sidelobe energy relative to the main lobe (more negative is better).",
    "ms": "Time to form the image, in milliseconds.",
}


@dataclass
class SARSpec:
    """How one chain forms its SAR image."""

    method: str = "backprojection"  # registry kind "sar_image" (or radarbench.sar.IMAGE_FORMERS)
    window: str = "hann"  # range window (taper before the range FFT)
    upsample: int = 8  # zero-padding factor of the range FFT (finer interpolation grid)
    autofocus: bool = False
    aperture_window: str = "rect"  # taper along the rail (cross-range); "rect" = none

    def label(self) -> str:
        return (
            f"sar_image={self.method}, window={self.window}, aperture_window={self.aperture_window}, "
            f"upsample={self.upsample}, autofocus={'on' if self.autofocus else 'off'}"
        )

    @property
    def aperture(self):
        """The value radarbench.sar expects: None for no taper."""
        return None if self.aperture_window in ("rect", "none", "", None) else self.aperture_window


def parse_sar_arg(text: str | None, base: SARSpec | None = None) -> SARSpec:
    """``"sar_image=omega_k,window=rect,upsample=4,autofocus=on"`` -> :class:`SARSpec`."""
    spec = replace(base) if base is not None else SARSpec()
    for part in filter(None, (q.strip() for q in (text or "").split(","))):
        if "=" not in part:
            raise ValueError(f"expected key=value, got {part!r}")
        k, v = (x.strip() for x in part.split("=", 1))
        if k in ("sar_image", "method", "sar"):
            spec.method = v
        elif k == "window":
            spec.window = v
        elif k in ("aperture_window", "aperture"):
            spec.aperture_window = v
        elif k == "upsample":
            spec.upsample = int(v)
        elif k == "autofocus":
            spec.autofocus = v.lower() in ("1", "on", "true", "yes")
        else:
            raise ValueError(
                f"unknown SAR key {k!r}; valid keys: sar_image, window, aperture_window, upsample, autofocus"
            )
    if spec.upsample < 1:
        raise ValueError("upsample must be >= 1")
    return spec


def sar_methods() -> list[tuple[str, str]]:
    """``[(name, description)]`` of the SAR image formers (registry kind ``sar_image``)."""
    try:
        from .. import registry

        got = list(registry.available("sar_image"))
        if got:
            return got
    except Exception:
        pass
    try:
        from .. import sar

        return [(n, (getattr(f, "__doc__", "") or "").strip().split("\n")[0]) for n, f in sar.IMAGE_FORMERS.items()]
    except Exception:
        return []


def sar_scene_names() -> list[tuple[str, str]]:
    from .. import sar

    out = []
    for name, make in sar.SAR_SCENES.items():
        doc = (getattr(make, "__doc__", "") or "").strip().split("\n")[0]
        out.append((name, doc))
    return out


def get_sar_scene(name: str):
    from .. import sar

    if name not in sar.SAR_SCENES:
        raise KeyError(f"unknown SAR scene {name!r}; choose from {sorted(sar.SAR_SCENES)}")
    return sar.SAR_SCENES[name]()


def _resolve_sar(method: str):
    from .. import sar

    try:
        from .. import registry

        return registry.get("sar_image", method)
    except Exception:
        if method in sar.IMAGE_FORMERS:
            return sar.IMAGE_FORMERS[method]
    names = [n for n, _ in sar_methods()]
    raise ValueError(
        f"no sar_image stage called {method!r}. Available: {', '.join(names)}. If it comes from a "
        "plugin, load the file (--plugin FILE) and check that it loaded."
    )


def form_sar_image(scene, spec: SARSpec):
    """``(complex image, milliseconds)`` for one chain. Plugins get the same ``(raw, ctx)`` call."""

    from .. import sar

    fn = _resolve_sar(spec.method)
    t0 = time.perf_counter()
    if spec.method in getattr(sar, "IMAGE_FORMERS", {}) and fn is sar.IMAGE_FORMERS.get(spec.method):
        img = sar.form_image(
            scene,
            method=spec.method,
            window=spec.window,
            upsample=spec.upsample,
            autofocus=spec.autofocus,
            aperture_window=spec.aperture,
        )
    else:
        img = fn(scene.raw, scene.context(spec.window, spec.upsample, spec.aperture))
        img = np.asarray(img)
        want = (len(scene.y_grid), len(scene.x_grid))
        if img.shape != want:
            raise ValueError(
                f"sar_image stage {spec.method!r} must return a complex image shaped "
                f"(len(y_grid), len(x_grid)) = {want}; got shape {img.shape}"
            )
    return img, 1e3 * (time.perf_counter() - t0)


def sar_metrics(scene, img, spec: SARSpec, ms: float) -> dict:
    """Point-target quality of one image (or only timing when the scene has no truth)."""
    from .. import sar

    out = {k: math.nan for k in SAR_ROWS}
    out.update(ms=float(ms), has_truth=bool(scene.truth))
    if scene.truth:
        win = None if spec.window == "rect" else spec.window
        try:
            m = sar.point_target_metrics(
                img,
                scene.x_grid,
                scene.y_grid,
                scene.truth,
                scene.wf,
                scene.aperture_m,
                window=win if win is not None else "rect",
                aperture_window=spec.aperture,
            )
        except TypeError:  # older signature without window=
            m = sar.point_target_metrics(img, scene.x_grid, scene.y_grid, scene.truth, scene.wf, scene.aperture_m)
        out.update({k: float(v) for k, v in m.items() if isinstance(v, (int, float, np.floating, np.integer))})
    return out


def run_sar_compare(scene, spec_a: SARSpec, spec_b: SARSpec, progress=None) -> dict:
    """Form the image of ``scene`` with chain A and chain B (same raw data) and score both.

    ``progress(chain, image, metrics)`` is called after each chain. Returns
    ``{"a": metrics, "b": metrics, "img_a": ..., "img_b": ...}``.
    """
    res = {}
    for key, spec in (("a", spec_a), ("b", spec_b)):
        img, ms = form_sar_image(scene, spec)
        m = sar_metrics(scene, img, spec, ms)
        res[key], res["img_" + key] = m, img
        if progress is not None:
            progress(key.upper(), img, m)
    return res


def sar_better(key: str, a, b, res_scale: float | None = None) -> str | None:
    """Winner of one SAR row; differences that are noise are ties.

    Errors and widths must differ by >5 % and by more than 1/20 of the theoretical
    resolution (a peak position or width cannot be read finer than that); sidelobe
    ratios by more than 1 dB; time by more than 20 %; n_found by any amount.
    """
    hib = SAR_HIGHER_IS_BETTER.get(key)
    a, b = num(a), num(b)
    if hib is None or math.isnan(a) or math.isnan(b):
        return None
    if key in ("pslr_db", "islr_db"):
        tol = 1.0
    elif key == "ms":
        tol = 0.20 * max(abs(a), abs(b))
    elif key == "n_found":
        tol = 0.5
    else:
        tol = 0.05 * max(abs(a), abs(b))
        if res_scale and math.isfinite(res_scale):
            tol = max(tol, BIN_FRACTION * res_scale)
    if abs(a - b) <= max(tol, 1e-12):
        return None
    return ("a" if a > b else "b") if hib else ("a" if a < b else "b")


def _sar_scale(key: str, sa: dict, sb: dict) -> float | None:
    k = "range_res_theory_m" if key.startswith("range") else "cross_range_res_theory_m"
    vals = [num(s.get(k)) for s in (sa, sb)]
    vals = [v for v in vals if math.isfinite(v)]
    return max(vals) if vals else None


def sar_rows(sa: dict, sb: dict) -> list[tuple[str, str, str, str]]:
    """``[(label, A text, B text, winner)]`` for the SAR metrics table (n/a without truth)."""
    out = []
    truth = (sa or {}).get("has_truth") or (sb or {}).get("has_truth")
    for k in SAR_ROWS:
        a, b = (sa or {}).get(k), (sb or {}).get(k)
        if not truth and k in SAR_TRUTH_ROWS:
            a = b = math.nan
        w = sar_better(k, a, b, _sar_scale(k, sa or {}, sb or {}))
        unit = f" [{SAR_UNITS[k]}]" if SAR_UNITS[k] else ""
        fa = "n/a" if not math.isfinite(num(a)) else (str(int(a)) if k == "n_found" else f"{num(a):.3g}")
        fb = "n/a" if not math.isfinite(num(b)) else (str(int(b)) if k == "n_found" else f"{num(b):.3g}")
        out.append((k + unit, fa, fb, (w or "").upper()))
    return out


def format_sar_table(sa: dict, sb: dict) -> str:
    rows = sar_rows(sa, sb)
    th = []
    for k, lab in (("range_res_theory_m", "range"), ("cross_range_res_theory_m", "cross-range")):
        va, vb = num((sa or {}).get(k)), num((sb or {}).get(k))
        if math.isfinite(va) or math.isfinite(vb):
            th.append(f"{lab} A {va:.3g} m / B {vb:.3g} m")
    w0 = max(len(r[0]) for r in rows)
    lines = [
        f"{'metric':<{w0}}  {'A (baseline)':>14}  {'B (candidate)':>14}  better",
        f"{'-' * w0}  {'-' * 14}  {'-' * 14}  ------",
    ]
    lines += [f"{n:<{w0}}  {a:>14}  {b:>14}  {w}" for n, a, b, w in rows]
    if th:
        lines.append(f"theoretical -3 dB resolution for each chain's window: {'; '.join(th)}")
    return "\n".join(lines)


def sar_verdict(sa: dict, sb: dict) -> str:
    wins = {"a": [], "b": []}
    truth = (sa or {}).get("has_truth") or (sb or {}).get("has_truth")
    for name, a, b, w in sar_rows(sa, sb):
        if w:
            wins[w.lower()].append(name.split(" [")[0])
    if not wins["a"] and not wins["b"]:
        text = "A and B formed equally good images on this data."
    else:
        text = (
            "; ".join(
                f"{nm} is better on {', '.join(wins[s])}"
                for s, nm in (("b", "B (candidate)"), ("a", "A (baseline)"))
                if wins[s]
            )
            + "."
        )
    if not truth:
        text += (
            " No truth available: this is a recording, so nobody knows where the real reflectors were; "
            "resolution, sidelobes and position errors cannot be measured, only time is compared. Judge "
            "the images by eye, or use a simulated SAR scene."
        )
    text += " (A SAR image is of a stationary scene: velocity is not measured.)"
    return text


def sar_regression_check(
    sa: dict, sb: dict, max_regression: float = 0.05, max_slowdown: float | None = None, db_margin: float = 1.0
) -> GateResult:
    """CI gate for SAR: B fails if it finds fewer targets, places them worse, blurs them more,
    or has sidelobes more than ``db_margin`` dB higher than A. Skipped without truth."""
    if not (sa.get("has_truth") and sb.get("has_truth")):
        return GateResult("skipped", ["quality gate skipped: no truth (a recording); only time can be compared"], [])
    lines, fails = [], []
    m = float(max_regression)
    for k in SAR_TRUTH_ROWS:
        a, b = num(sa.get(k)), num(sb.get(k))
        if not (math.isfinite(a) and math.isfinite(b)):
            continue
        if k == "n_found":
            bad, rule = b < a, f"B >= {int(a)}"
        elif k in ("pslr_db", "islr_db"):
            bad, rule = b > a + db_margin, f"B <= {a + db_margin:.3g} dB"
        else:
            sc = _sar_scale(k, sa, sb) or 0.0
            limit = max(a * (1 + m), a + BIN_FRACTION * sc)
            bad, rule = b > limit, f"B <= {limit:.3g} m"
        lines.append(f"{'FAIL' if bad else 'ok  '} {k}: A {a:.4g}, B {b:.4g} (allowed: {rule})")
        if bad:
            fails.append(k)
    if max_slowdown is not None:
        a, b = num(sa.get("ms")), num(sb.get("ms"))
        bad = b > a * (1 + max_slowdown)
        lines.append(f"{'FAIL' if bad else 'ok  '} ms: A {a:.3g}, B {b:.3g}")
        if bad:
            fails.append("ms")
    return GateResult("fail" if fails else "pass", lines, fails)


def sar_cut(img, x_grid, y_grid, x0: float, y0: float, dynamic_range_db: float = 50.0):
    """Cross-range and range cuts (dB re the image peak) through the pixel nearest (x0, y0).

    Returns ``(x, cross_cut_db, y, range_cut_db)``. Each image is referenced to its own
    peak, so two image formers with different amplitude scales compare fairly.
    """
    a = np.abs(np.asarray(img))
    peak = max(float(a.max()), 1e-30)
    db = 20 * np.log10(np.maximum(a / peak, 1e-30))
    db = np.maximum(db, -dynamic_range_db)
    ix = int(np.argmin(np.abs(np.asarray(x_grid) - x0)))
    iy = int(np.argmin(np.abs(np.asarray(y_grid) - y0)))
    # follow the local peak (the target may sit a pixel off its true position)
    y_lo, y_hi = max(iy - 2, 0), min(iy + 3, a.shape[0])
    x_lo, x_hi = max(ix - 2, 0), min(ix + 3, a.shape[1])
    sub = a[y_lo:y_hi, x_lo:x_hi]
    dy, dx = np.unravel_index(np.argmax(sub), sub.shape)
    iy, ix = y_lo + dy, x_lo + dx
    return np.asarray(x_grid), db[iy, :], np.asarray(y_grid), db[:, ix]
