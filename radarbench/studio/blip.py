"""Blip - RadarBench's pixel robot - as a friendly guide inside Studio.

Blip is a small, very earnest lab robot who loves echoes. It sits in a dock panel
and reacts to what you do: open Studio, pick a scenario or recording, change a
chain setting, run A vs B, load a plugin, switch to SAR, or hit an error. Each
reaction is a short, first-principles tip.

Two halves:

* **The tip table** (plain data + small pure functions, no Qt): :data:`TIPS`
  maps every event the app emits to its text, :func:`setting_tip` explains every
  chain-setting option (reusing the tooltip text in :mod:`.help`, :mod:`.core`
  and the stage registry), :func:`result_tip` reads the A/B scores. Edit the text
  here; ``tests/test_studio_blip.py`` checks it covers everything.
* **The panel** (:class:`BlipDock`, needs PySide6): sprite + speech bubble,
  "Next tip", a View-menu toggle remembered in QSettings, an optional non-modal
  welcome window with "Don't show again". It never blocks work and never uses the
  network. Batch / headless mode never imports this module.
"""

from __future__ import annotations

import html
import math
import re
from dataclasses import dataclass

from . import core
from .help import SAR_HELP_UI, STAGE_HELP, WINDOW_HELP

# --------------------------------------------------------------------------
# the tip table (edit freely: plain text, 1-3 short sentences each)
# --------------------------------------------------------------------------

#: event -> tip variants (Blip rotates through them). Events with a "{...}" field get it
#: filled from what happened (scenario name, file name, error text ...).
TIPS: dict[str, tuple[str, ...]] = {
    "welcome": (
        "Ping! I'm Blip, and this is Scope, my oscilloscope. Here we do A/B testing: the SAME radar data goes "
        "through two processing chains, so any difference in the results comes from the change you made - "
        "nothing else.",
    ),
    "scenario": (
        "Scenario '{name}': a simulated scene, so we know the truth - where every target really is and how fast "
        "it really moves. That lets us score each chain's range AND velocity against reality. {desc}",
    ),
    "recording": (
        "Recording '{name}' loaded: real echoes from a real radar! *happy beeping* There is no truth file, so I "
        "can count detections and time, but I can't say whose range or velocity is right. Even Scope isn't sure "
        "here.",
    ),
    "sar_mode": (
        "SAR mode! The radar slides along a rail and we add up the echoes from every position, as if one huge "
        "antenna were as long as the rail - that is what makes the image sharp across the rail. The scene stands "
        "still, so this mode judges image sharpness and position, not velocity.",
    ),
    "sar_recording": (
        "SAR recording '{name}' selected. Real rail data has no truth, so compare the two images by eye: sharp "
        "round spots and dark surroundings are good.",
    ),
    "setting": (  # fallback; setting_tip() builds the real text from the help tables
        "That setting changes how chain {chain} turns echoes into detections. Hover over it for the full story.",
    ),
    "plugin_loaded": (
        "Plugin loaded: {stages}. Ping! Pick it in chain B, leave chain A stock, and press Run A vs B - then we "
        "find out if it really beats the original on detections, false alarms, range AND velocity.",
    ),
    "plugin_error": (
        "Don't worry - one plugin file didn't load, and everything else still works. {error} The log at the "
        "bottom shows the file, the line and what that error usually means; fix it and save (auto-reload) or "
        "press Reload.",
    ),
    "run_started": (
        "*whirr* Running! Every frame is made once and handed to both chains, so A and B see exactly the same "
        "numbers, noise included. Scope is wiggling with excitement.",
    ),
    "run_done": (  # fallback; result_tip() builds the real text from the scores
        "Done! Read the Metrics table: detections, false alarms, range error and velocity error, A next to B.",
    ),
    "run_no_truth": (  # fallback; result_tip() handles recordings too
        "Done! A recording has no truth, so only detection counts and time can be compared - and more "
        "detections is not automatically better: some may be false alarms.",
    ),
    "chain_failed": (
        "Oh no - chain {chain} stopped with an error, but it's fixable and the other chain is fine. {error} The "
        "log names the file and line; fix it, save, and run again.",
    ),
    "sar_done": (  # fallback; sar_result_tip() builds the real text
        "Both images are ready. Compare them in 'Image quality A vs B': position error and sharpness. A still "
        "scene has no velocity to check, only range and cross-range.",
    ),
    "sar_failed": (
        "Don't worry - the SAR image couldn't be formed this time, and nothing else is affected. {error} The log "
        "has the details.",
    ),
    "error": ("That didn't work, and that's okay - nothing is broken. {error} {hint}",),
    "general": (),  # filled from GENERAL_TIPS below ("Next tip")
}

#: "Next tip" cycles through these.
GENERAL_TIPS: tuple[str, ...] = (
    "A radar measures distance from TIME: the echo travels out and back at the speed of light, so range = "
    "c x delay / 2.",
    "Velocity comes from PHASE: a target moving toward you shortens the path a little every chirp, so the echo's "
    "phase steps steadily from chirp to chirp. The Doppler FFT turns that step into speed. My favourite kind of "
    "mood shift.",
    "Range is half the story. What did the velocity say? I always check both errors before I call a winner.",
    "Clutter: my nemesis. Walls and parked cars send the same echo every chirp; clutter removal subtracts that "
    "steady part so the movers stand out.",
    "A false alarm! The horror. CFAR sets each threshold from the local noise, so the chance that pure noise "
    "crosses it stays fixed at Pfa. Lower Pfa = fewer false alarms but weak targets get missed.",
    "One frame can be luck. Noise is random, so run more frames (the Frames box) before trusting a difference.",
    "A bin is the smallest step an FFT can separate. Peak interpolation measures to about 1/20 of a bin, so "
    "two chains closer than that are equally good - practically a hug.",
    "The CFAR cut shows WHY: power along velocity at one range bin, with both chains' thresholds. Where the "
    "power pokes above a dashed line, that chain declares a detection.",
    "Change ONE thing in chain B at a time. Then any difference has exactly one cause. Scope agrees.",
    "Green in the Metrics table means 'better by more than noise'. No green on a row = a tie, even if the "
    "numbers differ a little.",
    "Hover over any control or view title: every one has a plain-language explanation.",
    "Write your own stage: a Python function with @register(kind, name). Save the file and Studio reloads it "
    "while you work.",
    "The Tracking tab links detections into objects over time. Compare its velocity error with the raw "
    "Doppler error in the Detections tab: a good tracker smooths noise without lagging behind real turns.",
)
TIPS["general"] = GENERAL_TIPS

#: The events the app emits (every one has an entry in TIPS).
EVENTS: tuple[str, ...] = tuple(TIPS)

#: How Blip looks while saying a tip: "happy" (default) or "oops" (errors).
MOOD = {"plugin_error": "oops", "chain_failed": "oops", "sar_failed": "oops", "error": "oops"}

#: Short title shown above each tip.
TITLES = {
    "welcome": "Hi! I'm Blip",
    "scenario": "Scenario loaded",
    "recording": "Recording loaded",
    "sar_mode": "SAR imaging",
    "sar_recording": "SAR recording",
    "setting": "Setting changed",
    "plugin_loaded": "Plugin loaded",
    "plugin_error": "Plugin problem",
    "run_started": "Running...",
    "run_done": "Results",
    "run_no_truth": "Results (no truth)",
    "chain_failed": "A chain failed",
    "sar_done": "SAR results",
    "sar_failed": "SAR problem",
    "error": "Something went wrong",
    "general": "Tip",
}

# Friendly "what to try" for common error messages (first match wins).
ERROR_HINTS: tuple[tuple[str, str], ...] = (
    (r"no recording opened", "Try: File > Open recording..., or pick 'Scenario' to use simulated data."),
    (
        r"no such file|not found|FileNotFound|No such file",
        "Try: check the path - the file may have moved or been renamed. 'Browse...' picks it for you.",
    ),
    (r"unknown scenario|no scenario", "Try: pick a scenario from the list (radarbench-studio --list shows them all)."),
    (r"SyntaxError", "Try: look at the line the log names - a missing ')' or ':' is the usual culprit."),
    (
        r"shape|size|reshape|cannot reshape",
        "Try: check the numbers in the Open recording dialog (samples per chirp, "
        "chirps, receivers): if they don't match the file, the data can't be cut into frames.",
    ),
    (r"permission", "Try: the file may be open in another program or in a protected folder."),
)
GENERIC_HINT = "Try: read the log at the bottom - it explains the error in plain words and names the file and line."

# One playful opener per setting (one idea each; the physics follows from the help text).
SETTING_FLAVOUR = {
    "clutter": "Clutter: my nemesis.",
    "cfar": "The CFAR detector is the judge: target or noise?",
    "angle": "Angle time: which way is the echo coming from?",
    "detections": "Last stop, tidy-up time.",
    "pfa": "Ah, the false-alarm dial.",
    "guard": "Guard cells keep a target's own glow out of the noise estimate.",
    "train": "Training cells are where CFAR listens to the noise.",
    "os_k": "OS rank: which of the sorted training cells counts as 'the noise'.",
    "range_window": "Range window: a taper on each chirp before the range FFT.",
    "doppler_window": "Doppler window: a taper across chirps before the velocity FFT.",
    "association": "Tracker association: which detection belongs to which track?",
    "motion": "Tracker motion model: how a track guesses where its object goes next.",
    "sar_method": "Image former: how all the rail positions become one picture.",
    "sar_window": "SAR range window: a taper along range only.",
    "sar_aperture": "Aperture window: a taper across the rail positions (cross-range).",
    "sar_upsample": "Upsample: a finer grid to read each echo between range bins.",
    "sar_autofocus": "Autofocus: fixing blur from rail positions that are slightly off.",
}

#: Human name for each setting key (titles).
SETTING_NAMES = {
    "clutter": "Clutter removal",
    "cfar": "CFAR detector",
    "angle": "Angle estimator",
    "detections": "Detection filter",
    "pfa": "Pfa",
    "guard": "Guard cells",
    "train": "Training cells",
    "os_k": "OS rank",
    "range_window": "Range window",
    "doppler_window": "Doppler window",
    "association": "Tracker association",
    "motion": "Tracker motion",
    "sar_method": "Image former",
    "sar_window": "Range window",
    "sar_aperture": "Aperture window",
    "sar_upsample": "Upsample",
    "sar_autofocus": "Autofocus",
}

#: Which help text explains each setting (reused, never duplicated).
_HELP_SOURCE = {
    **{
        k: STAGE_HELP[k]
        for k in (
            "clutter",
            "cfar",
            "angle",
            "detections",
            "pfa",
            "guard",
            "train",
            "os_k",
            "range_window",
            "doppler_window",
        )
    },
    "association": core.TRACKER_HELP["association"],
    "motion": core.TRACKER_HELP["motion"],
    "sar_method": SAR_HELP_UI["method"],
    "sar_window": SAR_HELP_UI["window"],
    "sar_aperture": SAR_HELP_UI["aperture"],
    "sar_upsample": SAR_HELP_UI["upsample"],
    "sar_autofocus": SAR_HELP_UI["autofocus"],
}
SETTING_KEYS: tuple[str, ...] = tuple(SETTING_NAMES)
_WINDOW_KEYS = ("range_window", "doppler_window", "sar_window", "sar_aperture")
_STAGE_KIND = {"clutter": "clutter", "cfar": "cfar", "angle": "angle", "detections": "detections"}


@dataclass
class Tip:
    title: str
    text: str
    mood: str = "happy"  # "happy" or "oops"


# --------------------------------------------------------------------------
# pure helpers (testable without Qt)
# --------------------------------------------------------------------------


def option_lines(help_text: str) -> dict[str, str]:
    """``{option: explanation}`` from the "- name: text" lines of a help text.

    Handles "- mti1 / mti2: ..." (both names) and "- gnn (global nearest neighbour): ...".
    """
    out = {}
    for line in help_text.splitlines():
        m = re.match(r"^-\s+([^:]+?):\s+(.*)$", line.strip())
        if not m:
            continue
        names, text = m.group(1), m.group(2).strip()
        expansion = ""
        pm = re.match(r"^(.*?)\s*\((.*)\)$", names)
        if pm:
            names, expansion = pm.group(1), pm.group(2)
        for n in re.split(r"\s*/\s*", names):
            n = n.strip()
            if n:
                out[n] = (f"{expansion} - " if expansion else "") + text
    return out


def principle(help_text: str) -> str:
    """The first-principles idea of a help text: the opening of the paragraph after its title line.

    Returns "" when the help text has no such paragraph (only a title and option lines).
    """
    paras = [p.strip() for p in help_text.split("\n\n") if p.strip()]
    if len(paras) < 2 or paras[1].startswith("- "):
        return ""
    body = paras[1].split("\n- ")[0].split("\n")[0]
    sentences = re.findall(r".+?[.!?](?=\s+[A-Z(]|$)", body) or [body]
    out = sentences[0].strip()
    if len(out) < 60 and len(sentences) > 1:  # e.g. "CFAR = Constant False Alarm Rate." needs its follow-up
        out += " " + sentences[1].strip()
    return out


def _sentence(text: str) -> str:
    text = text.strip()
    if text and text[-1] not in ".!?":
        text += "."
    return text[:1].upper() + text[1:]


def stage_options(kind: str) -> list[tuple[str, str]]:
    """Every option a chain-setting control can show, as ``[(name, registry description)]``."""
    if kind in _STAGE_KIND:
        return core.available(_STAGE_KIND[kind])
    if kind in ("range_window",):
        return [(w, "") for w in core.WINDOWS]
    if kind in ("doppler_window", "sar_window", "sar_aperture"):
        return [(w, "") for w in core.WINDOWS if w != "default"]
    if kind == "association":
        return [(n, "") for n in ("gnn", "jpda", "nn")]
    if kind == "motion":
        return [(n, "") for n in ("cv", "ct", "imm", "adaptive")]
    if kind == "sar_method":
        return core.sar_methods()
    return []


def option_text(key: str, value: str, description: str | None = None) -> tuple[str, bool]:
    """(explanation of one option, is_known). Help-file text first, then the registry description."""
    value = str(value)
    if key in _WINDOW_KEYS and value in WINDOW_HELP:
        return WINDOW_HELP[value].split(": ", 1)[1], True
    lines = option_lines(_HELP_SOURCE.get(key, ""))
    if value in lines:
        return lines[value], True
    if description:
        return description, True
    if key in _STAGE_KIND:
        for n, d in core.available(_STAGE_KIND[key]):
            if n == value and d:
                return d, True
    if key == "sar_method":
        for n, d in core.sar_methods():
            if n == value and d:
                return d, True
    return "", False


def setting_tip(key: str, value, chain: str = "B", description: str | None = None) -> Tip:
    """Explain one chain setting (and the option just picked) from first principles."""
    name = SETTING_NAMES.get(key, key)
    flavour = SETTING_FLAVOUR.get(key, "")
    why = principle(_HELP_SOURCE[key]) if key in _HELP_SOURCE else ""
    title = f"Chain {chain} - {name}: {value}"
    if key == "pfa":
        try:
            p = float(value)
            body = (
                f"Pfa = {p:g} means a cell holding only noise crosses the threshold with probability {p:g} - "
                f"about 1 cell in {1 / p:,.0f}. Raise it to catch weaker targets, lower it for fewer false "
                "alarms."
            )
        except (TypeError, ValueError, ZeroDivisionError):
            body = why
        return Tip(title, f"{flavour} {body}")
    if key in ("guard", "train"):
        try:
            v, r = value
            value_txt = f"{v} velocity x {r} range cells on each side"
        except (TypeError, ValueError):
            value_txt = str(value)
        title = f"Chain {chain} - {name}: {value_txt}"
        return Tip(title, f"{flavour} {why}")
    if key in ("os_k", "sar_upsample", "sar_autofocus"):
        return Tip(title, f"{flavour} {why}")
    text, known = option_text(key, value, description)
    from_help = str(value) in option_lines(_HELP_SOURCE.get(key, "")) or (
        key in _WINDOW_KEYS and str(value) in WINDOW_HELP
    )
    if not known:
        text = "a custom stage (its author gave no description)"
    body = f"{flavour} {value}: {_sentence(text)}"
    if key in _STAGE_KIND and not from_help:  # a newer built-in or your own plugin
        what = "angle error" if key == "angle" else "detections, false alarms, range AND velocity"
        body += f" Pick it in chain B and run A vs B to see if it beats the stock stage on {what}."
    elif why and key not in ("sar_window", "sar_aperture"):
        body += f" {why}"
    return Tip(title, body)


def _f(key: str, v) -> str:
    unit = core.UNITS.get(key, "")
    return core.fmt(key, v) + (f" {unit}" if unit else "")


def _verdict_word(win: str | None, a, b, key: str) -> str:
    """'B is better, beyond noise' / 'a tie' / 'within noise'."""
    a, b = core._num(a), core._num(b)
    if not (math.isfinite(a) and math.isfinite(b)):
        return "not measurable"
    if win:
        return f"{win.upper()} is better, and the gap is bigger than noise"
    if a == b:
        return "identical"
    return "a tie: the gap is within noise"


def result_tip(sa: dict, sb: dict, paired: dict | None = None, stopped: bool = False) -> Tip:
    """Point at the A/B result: detections, false alarms, range error AND velocity error, real or noise."""
    sa, sb = sa or {}, sb or {}
    n = int(core._num(sa.get("n_frames")) or 0) if math.isfinite(core._num(sa.get("n_frames"))) else 0
    if not (core.has_truth(sa) or core.has_truth(sb)):
        da, db = sa.get("detections_per_frame"), sb.get("detections_per_frame")
        text = (
            f"Detections per frame: A {core.fmt('detections_per_frame', da)} vs B "
            f"{core.fmt('detections_per_frame', db)}. This recording has no truth, so range and velocity "
            "errors can't be measured - range is half the story, and here we can't even read that half. "
            "More detections might just be false alarms; to score a chain, use a scenario or a recording "
            "saved with truth (.orad.npz)."
        )
        return Tip("Results (no truth)", text)
    sa_, sb_ = core._no_truth(sa), core._no_truth(sb)
    win = core._winners(sa_, sb_, paired)
    differ = bool(
        paired and paired.get("n_scored") and paired["hits"][0] != paired["hits"][1] and paired.get("n_pairs")
    )
    lines = []
    pd_note = ""
    if paired and paired.get("n_scored"):
        h, ns = paired["hits"], paired["n_scored"]
        pd_note = f" ({h[0]}/{ns} vs {h[1]}/{ns} target-frames)"
    lines.append(
        f"Detections (pd): A {_f('pd', sa.get('pd'))} vs B {_f('pd', sb.get('pd'))}{pd_note} - "
        f"{_verdict_word(win['pd'], sa.get('pd'), sb.get('pd'), 'pd')}."
    )
    fa, fb = sa.get("false_per_frame"), sb.get("false_per_frame")
    fa_word = _verdict_word(win["false_per_frame"], fa, fb, "false_per_frame")
    lines.append(f"False alarms per frame: A {_f('false_per_frame', fa)} vs B {_f('false_per_frame', fb)} - {fa_word}.")
    for key, bkey, label in (
        ("range_rmse", "range_bin", "Range error"),
        ("velocity_rmse", "velocity_bin", "Velocity error"),
        ("ground_velocity_rmse", "velocity_bin", "Velocity error over the ground"),
    )[: 3 if "ground_velocity_rmse" in win else 2]:
        a, b = sa.get(key), sb.get(key)
        if differ:
            a, b = paired.get(key, (math.nan, math.nan))
        word = _verdict_word(win[key], a, b, key)
        bin_ = core._num(sa.get(bkey))
        gap = abs(core._num(a) - core._num(b))
        extra = ""
        if math.isfinite(bin_) and bin_ > 0 and math.isfinite(gap):
            frac = gap / bin_
            extra = f" (a gap of {frac:.2g} of a {label.split()[0].lower()} bin"
            extra += ", practically a hug)" if frac < core.BIN_FRACTION else ")"
        lines.append(f"{label} (RMSE): A {_f(key, a)} vs B {_f(key, b)} - {word}{extra}.")
    if differ:
        lines.append(
            f"The chains found different targets, so I compared the errors on the {paired['n_pairs']} "
            "target-frames BOTH found - like for like."
        )
    wins_b = [k for k in ("pd", "false_per_frame", "range_rmse", "velocity_rmse") if win.get(k) == "b"]
    wins_a = [k for k in ("pd", "false_per_frame", "range_rmse", "velocity_rmse") if win.get(k) == "a"]
    if wins_b and not wins_a:
        head = "Ping! B wins where it matters, beyond noise. ...echo received."
    elif wins_a and not wins_b:
        head = "Ping! A (the baseline) is better here - the change didn't help this time."
    elif wins_a and wins_b:
        head = "Ping! A mixed result: each chain wins something. Decide which matters more for your job."
        pd_w, fa_w = win.get("pd"), win.get("false_per_frame")
        if pd_w and fa_w and pd_w != fa_w:
            head = (
                f"Ping! The classic trade-off: {pd_w.upper()} finds more targets, {fa_w.upper()} makes fewer false "
                "alarms. A lower threshold catches weak echoes AND more noise peaks."
            )
    else:
        head = "Ping! A tie on accuracy: no difference bigger than noise. Scope agrees."
        if n and n < 10:
            head += f" Only {n} frames, though - run more to be sure."
    if win.get("false_per_frame"):
        loser = "b" if win["false_per_frame"] == "a" else "a"
        if core._num((sb if loser == "b" else sa).get("false_per_frame")) > 0:
            head += f" A false alarm! The horror. Chain {loser.upper()} could raise its threshold a smidge (lower Pfa)."
    if stopped:
        head += " (Stopped early: these numbers cover only the frames processed.)"
    return Tip("Results: A vs B", head + "\n" + "\n".join("- " + s for s in lines))


def sar_result_tip(sa: dict, sb: dict) -> Tip:
    """SAR images: position error (range and cross-range) and sharpness. A still scene has no velocity."""
    sa, sb = sa or {}, sb or {}
    if not sa.get("has_truth", True):
        return Tip(
            "SAR results",
            "Both images are ready. A real recording has no truth, so compare them by "
            "eye: sharp, round spots on a dark background are good. A still scene has no velocity to "
            "check, only range and cross-range.",
        )
    rows = {r[0].split(" [")[0]: r for r in core.sar_rows(sa, sb)}
    lines = []
    for key, label in (
        ("range_error_m", "Range position error"),
        ("cross_range_error_m", "Cross-range error"),
        ("range_res_m", "Range resolution"),
        ("cross_range_res_m", "Cross-range resolution"),
    ):
        r = rows.get(key)
        if r:
            word = f"{r[3]} is better beyond noise" if r[3] else "a tie within noise"
            lines.append(f"{label}: A {r[1]} vs B {r[2]} m - {word}.")
    text = (
        "Ping! Images formed. The scene stands still, so there is no velocity to score here - only where "
        "each reflector landed (range and cross-range) and how sharp it is.\n" + "\n".join("- " + s for s in lines)
    )
    return Tip("SAR results", text)


def error_hint(message: str) -> str:
    for pat, hint in ERROR_HINTS:
        if re.search(pat, message or "", re.IGNORECASE):
            return hint
    return GENERIC_HINT


def event_tip(event: str, index: int = 0, **ctx) -> Tip:
    """The tip for a plain event from :data:`TIPS` (fields filled from ``ctx``)."""
    variants = TIPS.get(event) or TIPS["general"]
    text = variants[index % len(variants)]
    if event in ("error", "plugin_error", "chain_failed", "sar_failed"):
        err = str(ctx.get("error", "")).strip()
        first = err.split("\n")[0].strip() if err else ""
        ctx = {
            **ctx,
            "error": f"What happened: {first}" + ("" if first.endswith(".") else ".") if first else "",
            "hint": error_hint(err),
        }
    fields = dict.fromkeys(re.findall(r"{(\w+)}", text), "")
    fields.update({k: v for k, v in ctx.items() if v is not None})
    text = re.sub(r"\s+", " ", text.format(**fields)).strip()
    return Tip(TITLES.get(event, "Blip"), text, MOOD.get(event, "happy"))


# --------------------------------------------------------------------------
# the panel (Qt)
# --------------------------------------------------------------------------

NAVY, CYAN, ORANGE = "#070b14", "#3ee6ff", "#ff7a2a"
SETTINGS_ORG, SETTINGS_APP = "RadarBench", "Studio"
KEY_VISIBLE, KEY_SKIP_WELCOME, KEY_REDUCE_MOTION = "blip/visible", "blip/skip_welcome", "blip/reduce_motion"
ASSETS = (
    "blip.png",
    "blip_oops.png",
    "blip_blink.png",
    "blip_scope.png",
    "blip_ping.png",
    "blip_hop.png",
    "blip_head.png",
)

# Idle animation, one entry per timer tick (TICK_MS each): mostly still, a blink, Scope's trace wiggling.
TICK_MS = 250
IDLE_CYCLE = (
    ("blip.png",) * 14
    + ("blip_blink.png",)
    + ("blip.png",) * 9
    + ("blip_scope.png", "blip.png") * 3
    + ("blip.png",) * 6
)  # 36 ticks = 9 s
# A tip just appeared: hop and ping the antenna, then settle. A finished run gets a double hop.
CHEER = ("blip_hop.png", "blip_ping.png", "blip_hop.png", "blip_ping.png", "blip.png")
CHEER_BIG = ("blip_hop.png", "blip.png", "blip_hop.png", "blip_ping.png", "blip_ping.png", "blip.png")


def asset_bytes(name: str) -> bytes:
    """Raw PNG bytes of one sprite, read from the installed package (importlib.resources)."""
    from importlib.resources import files

    return (files("radarbench.studio") / "assets" / name).read_bytes()


try:  # the GUI half; the tip table above works without Qt
    from PySide6 import QtCore, QtGui, QtWidgets
except ImportError:  # pragma: no cover - Studio GUI not installed
    QtCore = QtGui = QtWidgets = None


def settings():
    """Studio's QSettings (an .ini file in the user's config folder)."""
    return QtCore.QSettings(QtCore.QSettings.IniFormat, QtCore.QSettings.UserScope, SETTINGS_ORG, SETTINGS_APP)


def _truthy(v, default=True) -> bool:
    if v is None:
        return default
    if isinstance(v, str):
        return v.lower() in ("1", "true", "yes")
    return bool(v)


def _theme():
    from . import theme  # local: blip's text helpers work without Qt

    return theme


def phosphor(pm):
    """The sprite as a green monochrome monitor would show it: brightness kept, colour replaced by
    P1 phosphor green (used in the Apple II look). Transparent pixels stay transparent."""
    img = pm.toImage().convertToFormat(QtGui.QImage.Format_ARGB32)
    for y in range(img.height()):
        for x in range(img.width()):
            c = img.pixelColor(x, y)
            if c.alpha() == 0:
                continue
            lum = 0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()
            g = int(40 + 215 * (lum / 255.0))
            img.setPixelColor(x, y, QtGui.QColor(int(g * 0.2), g, int(g * 0.2), c.alpha()))
    return QtGui.QPixmap.fromImage(img)


def sprite(name: str, compact: bool = True):
    """A Blip frame for the side panel: half size (each art pixel 2x2 screen pixels, still crisp)
    when compact, and in phosphor green when the current look is the Apple II terminal."""
    pm = pixmap(name)
    if pm.isNull():
        return pm
    if compact:
        pm = pm.scaled(pm.width() // 2, pm.height() // 2, QtCore.Qt.KeepAspectRatio, QtCore.Qt.FastTransformation)
    if _theme().CURRENT == "apple2":
        pm = phosphor(pm)
    return pm


def pixmap(name: str, scale: int = 1):
    """A sprite as a QPixmap, enlarged by a whole factor with nearest-neighbour (crisp pixels)."""
    pm = QtGui.QPixmap()
    try:
        pm.loadFromData(asset_bytes(name), "PNG")
    except (OSError, FileNotFoundError):  # Blip is optional: a missing sprite must never break Studio
        return pm
    if scale != 1 and not pm.isNull():
        pm = pm.scaled(pm.width() * scale, pm.height() * scale, QtCore.Qt.KeepAspectRatio, QtCore.Qt.FastTransformation)
    return pm


if QtWidgets is not None:

    class _Pointer(QtWidgets.QWidget):
        """The little pixel triangle joining Blip to its speech bubble."""

        def __init__(self, parent=None):
            super().__init__(parent)
            self.setFixedHeight(8)
            self.x0 = 30  # under Blip's face (half-size sprite)

        def paintEvent(self, ev):
            p = QtGui.QPainter(self)
            col = QtGui.QColor(_theme().ACCENT)
            for i in range(4):  # stepped (pixel-art) triangle pointing up at Blip
                p.fillRect(self.x0 - i * 2, i * 2, 4 + i * 4, 2, col)
            p.end()

    class BlipDock(QtWidgets.QDockWidget):
        """Dockable Blip panel: sprite, speech bubble, "Next tip". Never modal, never blocks."""

        tip_shown = QtCore.Signal(str, str)  # event, text (tests and curious plugins can listen)

        def __init__(self, parent=None, qsettings=None):
            super().__init__("Blip - your guide", parent)
            self.setObjectName("blip_dock")
            self.settings = qsettings if qsettings is not None else settings()
            self.armed = False
            self.history: list[tuple[str, Tip]] = []
            self._general_i = 0
            self._counts: dict[str, int] = {}
            self._mood = "happy"
            self._frames = {n: sprite(n) for n in ASSETS}

            body = QtWidgets.QWidget()
            body.setObjectName("blip_body")
            self.body = body
            v = QtWidgets.QVBoxLayout(body)
            v.setContentsMargins(8, 4, 8, 8)
            v.setSpacing(0)
            self.sprite = QtWidgets.QLabel()
            self.sprite.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignBottom)
            self.sprite.setToolTip(
                "Blip, RadarBench's lab robot, and Scope, its oscilloscope. Hide Blip any time with View > Blip."
            )
            self._set_frame("blip.png")
            v.addWidget(self.sprite)
            self.pointer = _Pointer()
            v.addWidget(self.pointer)
            self.bubble = QtWidgets.QLabel()
            self.bubble.setWordWrap(True)
            self.bubble.setTextFormat(QtCore.Qt.RichText)
            self.bubble.setAlignment(QtCore.Qt.AlignTop | QtCore.Qt.AlignLeft)
            self.bubble.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)

            scroll = QtWidgets.QScrollArea()
            holder = QtWidgets.QWidget()  # the bubble hugs its text; the space below stays empty
            holder.setObjectName("blip_holder")
            hv = QtWidgets.QVBoxLayout(holder)
            hv.setContentsMargins(0, 0, 0, 0)
            hv.addWidget(self.bubble)
            hv.addStretch(1)
            self.holder = holder
            scroll.setWidget(holder)
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
            self.scroll = scroll
            v.addWidget(scroll, 1)
            row = QtWidgets.QHBoxLayout()
            row.setContentsMargins(0, 6, 0, 0)
            self.b_next = QtWidgets.QPushButton("Next tip")
            self.b_next.setToolTip("Another general tip about radar or Studio.")
            self.b_next.clicked.connect(self.next_tip)
            self.b_hide = QtWidgets.QPushButton("Hide")
            self.b_hide.setToolTip("Hide this panel. Bring Blip back with View > Blip.")
            self.b_hide.clicked.connect(lambda: self.set_shown(False))
            for b in (self.b_next, self.b_hide):
                row.addWidget(b)
            row.addStretch(1)
            v.addLayout(row)
            self.setWidget(body)
            self.setMinimumWidth(190)
            self.apply_theme()
            self.setAllowedAreas(
                QtCore.Qt.LeftDockWidgetArea | QtCore.Qt.RightDockWidgetArea | QtCore.Qt.BottomDockWidgetArea
            )

            act = self.toggleViewAction()
            act.setText("Blip (tutorial guide)")
            act.setIcon(QtGui.QIcon(pixmap("blip_head.png")))
            act.triggered.connect(self._remember)  # only user actions are remembered

            # idle animation: pre-rendered pixel frames driven by one QTimer. It runs only while the panel
            # is visible and the window is not minimised, never with "Reduce motion", and is off in
            # offscreen mode (tests, CI, screenshots) unless set_animation_enabled(True) forces it on.
            self._tick = 0
            self._queue: list[str] = []
            self.anim = QtCore.QTimer(self)
            self.anim.setInterval(TICK_MS)
            self.anim.timeout.connect(self._animate)
            self._anim_enabled = QtGui.QGuiApplication.platformName() != "offscreen"
            self.reduce_motion_action = QtGui.QAction("Reduce motion (Blip stays still)", self)
            self.reduce_motion_action.setCheckable(True)
            self.reduce_motion_action.setChecked(self.reduce_motion())
            self.reduce_motion_action.toggled.connect(self.set_reduce_motion)
            if parent is not None:
                parent.installEventFilter(self)  # minimise / restore of the main window
            self.show_tip("welcome", event_tip("welcome"), record=False)

        # ---------- state ----------
        def remembered_visible(self) -> bool:
            return _truthy(self.settings.value(KEY_VISIBLE), True)

        def _remember(self, on: bool):
            self.settings.setValue(KEY_VISIBLE, bool(on))
            self.settings.sync()

        def set_shown(self, on: bool):
            """Show or hide Blip and remember the choice for next time."""
            self.setVisible(bool(on))
            self._remember(bool(on))

        def closeEvent(self, ev):  # the dock's own [x] button
            self._remember(False)
            super().closeEvent(ev)

        def arm(self):
            """Start reacting to events (called once the window is fully built)."""
            self.armed = True
            self.on_event("welcome")

        # ---------- tips ----------
        def on_event(self, event: str, **ctx):
            """React to something the user did. Never raises: a guide must not break the app."""
            if not self.armed:
                return
            try:
                if event == "setting":
                    tip = setting_tip(
                        ctx.get("key", ""), ctx.get("value", ""), ctx.get("chain", "B"), ctx.get("description")
                    )
                elif event in ("run_done", "run_no_truth"):
                    tip = result_tip(ctx.get("sa"), ctx.get("sb"), ctx.get("paired"), ctx.get("stopped", False))
                elif event == "sar_done":
                    tip = sar_result_tip(ctx.get("sa"), ctx.get("sb"))
                else:
                    i = self._counts.get(event, 0)
                    self._counts[event] = i + 1
                    tip = event_tip(event, i, **ctx)
            except Exception as exc:  # pragma: no cover - defensive
                tip = Tip("Blip", f"Hmm, even Scope isn't sure what just happened ({type(exc).__name__}).")
            self.show_tip(event, tip)

        def next_tip(self):
            tip = event_tip("general", self._general_i)
            self._general_i += 1
            self.show_tip("general", tip)

        def show_tip(self, event: str, tip: Tip, record: bool = True):
            self._mood = tip.mood
            self._set_frame("blip_oops.png" if tip.mood == "oops" else "blip.png")
            parts = [html.escape(x) for x in tip.text.split("\n")]
            body = parts[0] + "".join(
                ("<br>&nbsp;&bull;&nbsp;" + p[2:]) if p.startswith("- ") else "<br>" + p for p in parts[1:]
            )
            self._last_tip = tip
            self.bubble.setText(
                f"<div style='color:{_theme().BLIP_HEADING}; font-weight:bold; margin-bottom:4px'>"
                f"{html.escape(tip.title)}</div><div>{body}</div>"
            )
            if record:
                self.history.append((event, tip))
                del self.history[:-50]
                if hasattr(self, "anim"):
                    self.cheer(big=event in ("run_done", "run_no_truth", "sar_done"))
            self.tip_shown.emit(event, tip.text)

        # ---------- look ----------
        def apply_theme(self):
            """Restyle the panel for the current look (called again whenever Studio's theme changes)."""
            css = _theme().blip_css()
            self.body.setStyleSheet(css["body"])
            self.bubble.setStyleSheet(css["bubble"])
            self.scroll.setStyleSheet(css["scroll"])
            self.holder.setStyleSheet("QWidget#blip_holder { background: transparent; }")
            for b in (self.b_next, self.b_hide):
                b.setStyleSheet(css["button"])
            current = getattr(self, "frame_name", "blip.png")
            self._frames = {n: sprite(n) for n in ASSETS}
            self.frame_name = None
            self._set_frame(current)
            self.pointer.update()
            last = getattr(self, "_last_tip", None)
            if last is not None:  # re-draw the current tip so its heading takes the new colour
                was = self.blockSignals(True)  # a restyle is not a new tip: don't announce it
                try:
                    self.show_tip("restyle", last, record=False)
                finally:
                    self.blockSignals(was)

        # ---------- animation ----------
        def reduce_motion(self) -> bool:
            return _truthy(self.settings.value(KEY_REDUCE_MOTION), False)

        def set_reduce_motion(self, on: bool):
            """Remembered: with reduce motion on, Blip never moves (tips still change the face)."""
            self.settings.setValue(KEY_REDUCE_MOTION, bool(on))
            self.settings.sync()
            if self.reduce_motion_action.isChecked() != bool(on):
                self.reduce_motion_action.setChecked(bool(on))
            self._update_timer()

        def set_animation_enabled(self, on: bool):
            """Master switch (off by default offscreen; tests turn it on)."""
            self._anim_enabled = bool(on)
            self._update_timer()

        def animating(self) -> bool:
            return self.anim.isActive()

        def _should_animate(self) -> bool:
            win = self.window()
            minimised = bool(win is not None and win.windowState() & QtCore.Qt.WindowMinimized)
            return self._anim_enabled and not self.reduce_motion() and self.isVisible() and not minimised

        def _update_timer(self):
            if self._should_animate():
                if not self.anim.isActive():
                    self.anim.start()
            else:
                self.anim.stop()
                self._queue.clear()
                self._set_frame("blip_oops.png" if self._mood == "oops" else "blip.png")

        def showEvent(self, ev):
            super().showEvent(ev)
            self._update_timer()

        def hideEvent(self, ev):
            super().hideEvent(ev)
            self._update_timer()

        def eventFilter(self, obj, ev):
            if ev.type() == QtCore.QEvent.WindowStateChange:
                QtCore.QTimer.singleShot(0, self._update_timer)
            return False

        def cheer(self, big: bool = False):
            """Quick hop + antenna ping (only while animating, and never when Blip is worried)."""
            if self.anim.isActive() and self._mood != "oops":
                self._queue = list(CHEER_BIG if big else CHEER)

        def _animate(self):
            if not self._should_animate():  # belt and braces: no work while hidden or minimised
                self._update_timer()
                return
            if self._queue:
                frame = self._queue.pop(0)
            elif self._mood == "oops":
                frame = "blip_oops.png"
            else:
                frame = IDLE_CYCLE[self._tick % len(IDLE_CYCLE)]
                self._tick += 1
            self._set_frame(frame)

        def text(self) -> str:
            return self.bubble.text()

        # ---------- looks ----------
        def _set_frame(self, name: str):
            pm = self._frames.get(name)
            if pm is None or name == getattr(self, "frame_name", None):
                return  # unchanged: no repaint
            self.sprite.setPixmap(pm)
            self.frame_name = name

        # ---------- first-run welcome ----------
        def maybe_welcome(self, parent=None):
            """Non-modal welcome window, unless the user ticked "Don't show again" or hid Blip."""
            if _truthy(self.settings.value(KEY_SKIP_WELCOME), False) or not self.remembered_visible():
                return None
            if QtGui.QGuiApplication.platformName() == "offscreen":
                return None
            dlg = WelcomeDialog(self.settings, parent or self.parentWidget())
            dlg.show()  # non-modal: Studio stays usable behind it
            self._welcome = dlg
            return dlg

    class WelcomeDialog(QtWidgets.QDialog):
        """First-run hello from Blip. Non-modal; "Don't show again" is remembered."""

        def __init__(self, qsettings, parent=None):
            super().__init__(parent)
            self.setWindowTitle("Meet Blip")
            self.setModal(False)
            self.settings = qsettings
            self.setStyleSheet(_theme().blip_css()["dialog"])
            h = QtWidgets.QHBoxLayout(self)
            pic = QtWidgets.QLabel()
            pic.setPixmap(sprite("blip.png", compact=False))
            h.addWidget(pic, 0, QtCore.Qt.AlignTop)
            v = QtWidgets.QVBoxLayout()
            txt = QtWidgets.QLabel(
                f"<h3 style='color:{_theme().BLIP_HEADING}'>Ping! I'm Blip.</h3>"
                "<p>I live at the bench with Scope, my oscilloscope. I love echoes: every one is a tiny postcard "
                "from the world.</p>"
                "<p>RadarBench Studio does <b>A/B testing</b>: the same radar data goes through two processing "
                "chains, A (the stock one) and B (your change). Because the input is identical, any difference "
                "in the results comes from your change alone.</p>"
                "<p>Try it: press <b>Run A vs B</b>. I'll pop up in the side panel and explain what you see - "
                "detections, false alarms, and the range <i>and</i> velocity errors. Hide me any time with "
                "<b>View &gt; Blip</b>.</p>"
            )
            txt.setWordWrap(True)
            txt.setMinimumWidth(380)
            v.addWidget(txt)
            self.dont = QtWidgets.QCheckBox("Don't show again")
            v.addWidget(self.dont)
            bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok)
            bb.accepted.connect(self.accept)
            v.addWidget(bb)
            h.addLayout(v, 1)

        def done(self, r):
            if self.dont.isChecked():
                self.settings.setValue(KEY_SKIP_WELCOME, True)
                self.settings.sync()
            super().done(r)


def connect_chain_panel(panel, chain: str, emit) -> None:
    """Call ``emit("setting", chain=..., key=..., value=..., description=...)`` when a control changes.

    Only user-visible value changes are reported; ``refresh_stages`` blocks signals while it refills.
    """

    def combo(key, cb):
        def f(*_):
            desc = cb.itemData(cb.currentIndex(), QtCore.Qt.ToolTipRole) if cb.currentIndex() >= 0 else None
            value = cb.currentData() or cb.currentText()
            if value:
                emit("setting", chain=chain, key=key, value=value, description=desc)

        cb.currentIndexChanged.connect(f)

    for kind, cb in panel.combos.items():
        combo(kind, cb)
    for key, cb in (
        ("range_window", panel.rwin),
        ("doppler_window", panel.dwin),
        ("association", panel.assoc),
        ("motion", panel.motion),
        ("sar_method", panel.sar_method),
        ("sar_window", panel.sar_window),
        ("sar_aperture", panel.sar_aperture),
    ):
        combo(key, cb)
    panel.pfa.editingFinished.connect(lambda: emit("setting", chain=chain, key="pfa", value=panel.pfa.text()))
    for key, a, b in (("guard", panel.guard_d, panel.guard_r), ("train", panel.train_d, panel.train_r)):
        for s in (a, b):
            s.valueChanged.connect(
                lambda *_, k=key, a=a, b=b: emit("setting", chain=chain, key=k, value=(a.value(), b.value()))
            )
    panel.os_k.valueChanged.connect(lambda v: emit("setting", chain=chain, key="os_k", value=v))
    panel.sar_upsample.valueChanged.connect(lambda v: emit("setting", chain=chain, key="sar_upsample", value=v))
    panel.sar_autofocus.toggled.connect(
        lambda on: emit("setting", chain=chain, key="sar_autofocus", value="on" if on else "off")
    )
