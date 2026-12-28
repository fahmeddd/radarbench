"""What one chain (A or B) does: which method each stage uses, its settings, and how far each choice is proven."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace

import numpy as np

from ..pipeline import PipelineSettings
from .plugins import BUILTIN, STAGE_KINDS, builtin_names
from .sources import is_real

WINDOWS = (
    "default",
    "rect",
    "hann",
    "hamming",
    "blackman",
    "blackmanharris",
    "nuttall",
    "taylor",
    "chebyshev",
    "kaiser",
)


@dataclass
class ChainSpec:
    """What the A or B panel shows: one implementation per stage + key knobs."""

    clutter: str = "notch"
    cfar: str = "ca"
    angle: str = "bartlett"
    detections: str = "none"
    pfa: float = 1e-6
    guard: tuple[int, int] = (2, 2)  # (doppler, range) cells each side
    train: tuple[int, int] = (4, 8)
    os_k_frac: float = 0.75
    range_window: str = "default"
    doppler_window: str = "hann"
    association: str = "gnn"  # RadarBench tracker: how detections are assigned to tracks (gnn / jpda / nn)
    motion: str = "cv"  # RadarBench tracker: motion model (cv / ct / imm / adaptive)
    tracker: str = "gnn"  # "gnn" (Stone Soup GNN port, the default) or "radarbench" (beta, fewer false tracks)
    # ---- options added 16 Dec 2026 (each default reproduces the chain exactly as before) ----
    angle_method: str = "default"  # "default" = the angle stage above; else one of angle.PORTED_METHODS
    equalise: bool = False  # CFAR: flatten the noise floor across range first (PipelineSettings.cfar_equalise)
    looks: str = "channels"  # CFAR: "channels", "measured" or "balanced" (PipelineSettings.cfar_looks)
    neighbours: int = 0  # looks="balanced" only: also balance this many range columns each side
    signal_gate: float | None = None  # looks="measured"/"balanced": keep K where no channel dominates
    # ---- added 17 Dec 2026 ----
    uncertainty: str = "extended"  # detection error bars: "extended" (default) or "crb" (per-peak only, the old)
    # leave out what a real radar hears of itself (PipelineSettings.for_recordings); None = only for real recordings
    real_data: bool | None = None

    def to_settings(self, source=None) -> PipelineSettings:
        """Translate to :class:`PipelineSettings` (registry names are passed through) for running on ``source``."""
        kw = dict(
            range_window=self.range_window,
            doppler_window=self.doppler_window,
            cfar_method=self.cfar,
            cfar_guard=tuple(int(v) for v in self.guard),
            cfar_train=tuple(int(v) for v in self.train),
            pfa=float(self.pfa),
            os_k_frac=float(self.os_k_frac),
            angle_method=self.angle,
            cfar_looks=self.looks,
            cfar_balance_neighbours=int(self.neighbours),
            cfar_signal_gate=None if self.signal_gate is None else float(self.signal_gate),
            clutter=self.clutter,
            detection_filter=None if self.detections in ("none", "", None) else self.detections,
            uncertainty_model=self.uncertainty,
        )
        if self.angle_method not in ("default", "", None):
            kw["angle_method"] = ported_angle_stage(self.angle_method, self.angle)
        if self.equalise:  # off here must not undo what real_data turns on
            kw["cfar_equalise"] = True
        if self.range_window == "rect":
            kw["range_window"] = None
        if self.doppler_window == "rect":
            kw["doppler_window"] = None
        if is_real(source) if self.real_data is None else self.real_data and source is not None:
            return PipelineSettings.for_recordings(source.waveform, **kw)
        return PipelineSettings(**kw)

    def label(self) -> str:
        out = f"clutter={self.clutter}, cfar={self.cfar}, angle={self.angle}, detections={self.detections}"
        extra = [f"{k}={v}" for k, v in self.options_changed().items()]
        if extra:
            out += ", " + ", ".join(extra)
        if self.tracker != "gnn":
            out += f", tracker={self.tracker}, association={self.association}, motion={self.motion}"
        return out

    def options_changed(self) -> dict:
        """The options added on 16 Dec 2026 that differ from their defaults (for labels and logs)."""
        d = ChainSpec()
        out = {}
        for k in ("angle_method", "equalise", "looks", "neighbours", "signal_gate", "uncertainty", "real_data"):
            v = getattr(self, k)
            if v != getattr(d, k):
                out[k] = ("on" if v else "off") if isinstance(v, bool) else v
        return out


def custom_kinds(spec: ChainSpec) -> list[tuple[str, str]]:
    """``[(kind, name)]`` of the stages in ``spec`` that are not built-in (i.e. come from plugins)."""
    return [(k, getattr(spec, k)) for k in STAGE_KINDS if getattr(spec, k) not in BUILTIN.get(k, [])]


def ported_methods() -> tuple:
    """``angle.PORTED_METHODS`` (doatools, CLEAN-SC and SRP-PHAT ports), or () if unavailable."""
    try:
        from ..angle import PORTED_METHODS

        return tuple(PORTED_METHODS)
    except Exception:
        return ()


ANGLE_METHOD_HELP = {
    "default": "default: use the Angle estimator chosen above (nothing changes).",
    "doatools_bartlett": "doatools_bartlett: delay-and-sum beam scan, as doatools.py computes it.",
    "doatools_mvdr": "doatools_mvdr: Capon / MVDR beam scan, as doatools.py computes it.",
    "doatools_music": "doatools_music: MUSIC pseudo-spectrum scan, as doatools.py computes it.",
    "min_norm": "min_norm: Min-Norm subspace scan (doatools.py): like MUSIC with one weighted noise vector.",
    "doatools_root_music": "doatools_root_music: root-MUSIC as polynomial roots, no grid (doatools.py).",
    "doatools_esprit": "doatools_esprit: least-squares ESPRIT with row weights (doatools.py; its weighting bug fixed).",
    "esprit_tls": "esprit_tls: total-least-squares ESPRIT (doatools.py).",
    "cml": "cml: conditional maximum likelihood search started from root-MUSIC (doatools.py).",
    "aml": "aml: approximate maximum likelihood search started from root-MUSIC (doatools.py).",
    "wsf": "wsf: weighted subspace fitting search started from root-MUSIC (doatools.py).",
    "clean_sc": "clean_sc: CLEAN-SC deconvolution of the beam map (Acoular).",
    "srp_phat": "srp_phat: steered response power with phase transform (pyroomacoustics).",
}


def ported_angle_stage(method: str, fallback: str = "bartlett"):
    """An angle stage that calls ``angle.estimate_angles(snapshots, wf, 1, method=method)``.

    First principles: every ported method needs several *snapshots* (looks at the same echo) to
    build a covariance, and a uniform linear array. The snapshots are the detected cell and its 3x3
    range-Doppler neighbours (they hold the same object), as for the built-in covariance methods.
    A radar with a single antenna (or no horizontal spread) has no angle: the ``fallback`` stage
    answers (0 degrees). A 2-D or non-uniform array is an error, explained in plain words. If a
    method returns no angle for one detection (an optimiser that did not converge, as CML / AML /
    WSF sometimes do), that detection's angle comes from ``fallback``; ``stage.fallbacks`` counts them.
    """
    ported = ported_methods()
    if method not in ported:
        raise ValueError(f"angle_method must be 'default' or one of {ported}, not {method!r}")
    from .. import registry

    fb = registry.resolve("angle", fallback)

    def stage(x, ctx):
        from .. import angle as _angle

        wf = ctx.wf
        if wf.n_rx < 2 or np.ptp(wf.positions[:, 0]) == 0:
            return fb(x, ctx)
        if _angle._ula_order(wf.positions) is None:
            raise ValueError(
                f"angle method {method!r} (a ported method) needs a uniform linear array (antennas "
                "evenly spaced on one horizontal line); this radar's antennas are not. Set the angle "
                "method back to 'default'."
            )
        snaps = registry._snapshots(ctx)
        est = _angle.estimate_angles(np.asarray(x)[None, :] if snaps is None else snaps, wf, 1, method=method)
        if len(est):
            return float(est[0]), 0.0
        stage.fallbacks += 1
        return fb(x, ctx)

    stage.fallbacks = 0
    stage.method = method
    stage.__name__ = f"angle_{method}"
    stage.__doc__ = f"Ported angle method {method!r} via angle.estimate_angles (Studio)."
    return stage


_MATURITY_ENTRY = {  # option group -> start of the radarbench.maturity entry name
    "clutter": "Signal processing (windows",
    "window": "Signal processing (windows",
    "cfar": "CFAR detectors",
    "angle": "Angle finding",
    "angle_method": "Angle: verified ports",
    "detections": "Processing chain",
    "gnn": "GNN tracker",
    "radarbench": "Multi-target tracker",
}
# What CFAR's stable claim covers, in ONE place. The facts come from the "CFAR detectors" entry of
# radarbench.maturity (its ``scope``); tests/test_studio.py checks every phrase in ``phrases`` still
# appears there, and cfar_stable_scope() re-reads the Pfa range from that text, so the two cannot drift
# apart silently. A Studio chain is inside the claim only when EVERY item holds at once.
CFAR_STABLE_SCOPE = {
    "methods": ("ca", "os", "log"),  # scope: "for CA, OS and log-CFAR"
    "equalise": True,  # scope: "with equalise=True"
    "looks": "balanced",  # scope: "measured looks and balanced channels"
    "neighbours": 0,  # scope: "neighbours=0"
    "signal_gate": None,  # the scored configuration had no signal gate
    "pfa": (1e-5, 1e-3),  # scope: "False-alarm control at 1e-3 to 1e-5"
    "reported_pfa": (1e-6,),  # scope: "1e-6 reported, not validated"
    "radar": "the TI AWR1843",  # scope: "on the TI AWR1843"
    "phrases": (
        "1e-3 to 1e-5",
        "CA, OS and log-CFAR",
        "equalise=True",
        "balanced channels",
        "neighbours=0",
        "1e-6 reported, not validated",
        "TI AWR1843",
    ),
}
CFAR_OPTIONS = ("cfar", "pfa", "equalise", "looks", "neighbours", "signal_gate")


def _maturity_entry(prefix: str):
    try:
        from .. import maturity

        return next((e for e in maturity.all_entries() if e.name.startswith(prefix)), None)
    except Exception:
        return None


def _entry_level(prefix: str) -> str:
    """ "stable", "stable, re-audit pending", "beta" or "alpha" for the maturity entry named ``prefix...``."""
    e = _maturity_entry(prefix)
    if e is None:
        return "unrated"
    if e.status == "stable" and getattr(e, "pending_reaudit", False):
        return "stable, re-audit pending"
    return e.status


def cfar_stable_scope() -> dict:
    """:data:`CFAR_STABLE_SCOPE`, with the validated Pfa range re-read from the registry's CFAR scope text."""
    import re

    out = dict(CFAR_STABLE_SCOPE)
    e = _maturity_entry(_MATURITY_ENTRY["cfar"])
    m = re.search(r"at (\d(?:\.\d+)?e-\d+) to (\d(?:\.\d+)?e-\d+)", getattr(e, "scope", "") or "")
    if m:
        hi, lo = float(m.group(1)), float(m.group(2))
        out["pfa"] = (min(hi, lo), max(hi, lo))
    return out


def fmt_p(p: float) -> str:
    """1e-06 -> "1e-6", 0.001 -> "1e-3", 2.5e-05 -> "2.5e-5" (how Pfa is written in the docs)."""
    m, e = f"{float(p):.3e}".split("e")
    m = m.rstrip("0").rstrip(".")
    return f"{m}e{int(e)}"


def _close(a: float, b: float) -> bool:
    return abs(math.log10(a) - math.log10(b)) < 0.01


def cfar_claim(spec: "ChainSpec") -> tuple[bool, list[str]]:
    """Is this chain's CFAR inside CFAR's stable claim? ``(inside, reasons it is not)``.

    Inside means every fact of :func:`cfar_stable_scope` holds at once: a built-in CFAR, equalise on,
    looks balanced, neighbours 0, no signal gate and a Pfa inside the validated range.
    """
    sc = cfar_stable_scope()
    why = []
    if spec.cfar not in sc["methods"]:
        why.append(f"cfar={spec.cfar}: outside the stable claim")
    lo, hi = sc["pfa"]
    p = float(spec.pfa)
    if not (lo * (1 - 1e-9) <= p <= hi * (1 + 1e-9)):
        if any(_close(p, r) for r in sc["reported_pfa"]):
            why.append(f"Pfa {fmt_p(p)}: reported, not validated")
        else:
            why.append(f"Pfa {fmt_p(p)}: outside the validated {fmt_p(hi)} to {fmt_p(lo)}")
    if bool(spec.equalise) != sc["equalise"]:
        why.append("equalise off: outside the stable claim")
    if spec.looks != sc["looks"]:
        why.append(f"looks={spec.looks}: outside the stable claim")
    if int(spec.neighbours) != sc["neighbours"]:
        why.append(f"neighbours={spec.neighbours}: opt-in, outside the stable claim")
    if spec.signal_gate != sc["signal_gate"]:
        why.append(f"signal_gate={spec.signal_gate:g}: opt-in, outside the stable claim")
    return not why, why


def maturity_note(option: str, value=None, spec: "ChainSpec | None" = None) -> str:
    """One line saying how far an option's numbers can be trusted, from :mod:`radarbench.maturity`.

    ``option`` is a ChainSpec field (``"cfar"``, ``"pfa"``, ``"angle_method"``, ``"looks"`` ...), ``value``
    the choice, and ``spec`` the rest of the chain (default: the stock chain). Levels: stable (proven on
    real data within a stated scope), stable, re-audit pending (some evidence boxes still open), beta
    (matches theory), alpha (runs). The CFAR options are judged as a whole (:func:`cfar_claim`): a chain is
    "within" CFAR's stable claim only when the full combination, Pfa included, is the one that was proven.
    """
    builtin = lambda kind: value in {n for n, e in builtin_names(kind)}  # noqa: E731
    if option in ("clutter", "cfar", "angle", "detections") and not builtin(option):
        return "Maturity: your plugin - not rated (Studio cannot know how well it works)."
    if option in CFAR_OPTIONS:
        s = replace(spec if spec is not None else ChainSpec(), **{option: value})
        level = _entry_level(_MATURITY_ENTRY["cfar"])
        inside, why = cfar_claim(s)
        if inside:
            sc = cfar_stable_scope()
            return (
                f"Maturity: CFAR is {level}, and this combination is within its stable claim (Pfa "
                f"{fmt_p(sc['pfa'][1])} to {fmt_p(sc['pfa'][0])}, on {sc['radar']})."
            )
        return f"Maturity: CFAR is {level}, but not this combination: {'; '.join(why)}."
    if option == "angle_method" and value in ("default", None, ""):
        return "Maturity: as the Angle estimator above."
    if option == "angle_method":
        return (
            f"Maturity: {_entry_level(_MATURITY_ENTRY['angle_method'])} (verified port; real-data accuracy "
            "reported, not claimed)."
        )
    if option in ("range_window", "doppler_window"):
        return f"Maturity: {_entry_level(_MATURITY_ENTRY['window'])} (signal processing)."
    if option in ("clutter", "angle", "detections"):
        return f"Maturity: {_entry_level(_MATURITY_ENTRY[option])}."
    if option == "tracker":
        return f"Maturity: {_entry_level(_MATURITY_ENTRY.get(value, 'GNN tracker'))}."
    if option in ("association", "motion"):
        return f"Maturity: {_entry_level(_MATURITY_ENTRY['radarbench'])} (RadarBench's own tracker)."
    return ""


def parse_chain_arg(text: str | None, base: ChainSpec | None = None) -> ChainSpec:
    """Parse ``"cfar=trimmed_mean,angle=mvdr,pfa=1e-5,guard=2x2,train=4x8"`` into a ChainSpec.

    Unknown keys raise ``ValueError`` with the list of valid keys.
    """
    spec = replace(base) if base is not None else ChainSpec()
    if not text:
        return spec
    valid = {f.name for f in fields(ChainSpec)}
    keys = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"expected key=value, got {part!r}")
        key, val = (s.strip() for s in part.split("=", 1))
        if key in ("filter", "det"):
            key = "detections"
        if key not in valid:
            raise ValueError(f"unknown chain key {key!r}; valid keys: {sorted(valid)}")
        keys.add(key)
        if key == "tracker":
            val = {"classic": "radarbench"}.get(val, val)
            if val not in ("gnn", "radarbench"):
                raise ValueError("tracker must be gnn or radarbench")
        if key == "association" and val not in ("gnn", "jpda", "nn"):
            raise ValueError("association must be gnn, jpda or nn")
        if key == "motion" and val not in ("cv", "ct", "imm", "adaptive"):
            raise ValueError("motion must be cv, ct, imm or adaptive")
        if key == "angle_method" and val not in ("default",) + ported_methods():
            raise ValueError(f"angle_method must be default or one of: {', '.join(ported_methods())}")
        if key == "uncertainty" and val not in ("extended", "crb"):
            raise ValueError("uncertainty must be extended or crb")
        if key == "looks" and val not in ("channels", "measured", "balanced"):
            raise ValueError("looks must be channels, measured or balanced")
        if key in ("equalise", "real_data"):
            b = {
                "on": True,
                "true": True,
                "1": True,
                "yes": True,
                "off": False,
                "false": False,
                "0": False,
                "no": False,
            }.get(val.lower())
            if b is None:
                raise ValueError(f"{key} must be on or off")
            setattr(spec, key, b)
        elif key == "neighbours":
            if not val.isdigit():
                raise ValueError("neighbours must be a whole number, 0 or more (2 matches a Hann range window)")
            spec.neighbours = int(val)
        elif key == "signal_gate":
            if val.lower() in ("off", "none", ""):
                spec.signal_gate = None
            else:
                g = float(val)
                if not 0 < g <= 1:
                    raise ValueError("signal_gate must be off or a fraction in (0, 1], e.g. 0.5")
                spec.signal_gate = g
        elif key in ("pfa", "os_k_frac"):
            setattr(spec, key, float(val))
        elif key in ("guard", "train"):
            a, b = val.lower().replace(":", "x").split("x")
            setattr(spec, key, (int(a), int(b)))
        else:
            setattr(spec, key, val)
    if keys & {"association", "motion"} and "tracker" not in keys:
        spec.tracker = "radarbench"  # association and motion are RadarBench-tracker settings
    check_cfar_options(spec)
    return spec


def check_cfar_options(spec: ChainSpec) -> None:
    """Refuse CFAR options that would silently do nothing (they only act together with ``looks``)."""
    if spec.neighbours and spec.looks != "balanced":
        raise ValueError("neighbours only acts with looks=balanced (it widens the channel balancing)")
    if spec.signal_gate is not None and spec.looks == "channels":
        raise ValueError("signal_gate only acts with looks=measured or looks=balanced")
