"""Adapters for formats radarbench already reads: AERIS-10, MIT coffee-can radar, generic raw binary.

(Owned by main. Other device families live in their own modules.)
"""

from __future__ import annotations

from . import Adapter, Frame, register_device


@register_device
class Aeris10Capture(Adapter):
    """AERIS-10 (PLFM_RADAR) USB byte capture: processed 64 x 32 range-Doppler frames + CFAR flags.

    Each frame gives the long-PRI sub-frame as ``rd`` (power, doppler x range,
    ascending velocity) and the FPGA-flagged detections with staggered-PRF
    unwrapped velocity. Params: ``doppler_sign`` (+1, confirm on hardware), ``start_bin``.
    """

    name = "aeris10"
    description = "AERIS-10 / PLFM_RADAR USB capture (.bin) or GUI recording (.h5)"
    kind = "rd"
    file_patterns = ("*.bin", "*.h5")
    vendor_docs = ("https://github.com/NawfalMotii79/PLFM_RADAR",)

    def matches(self, path) -> bool:
        """Claim a .bin/.h5 only if its *content* is AERIS-10 (X-3).

        The extensions are shared with TI ``adc_data.bin``, View-of-Delft ``.bin``
        point clouds and RadarScenes ``radar_data.h5``, so we sniff: 0xAA...0x55
        11-byte packet framing for ``.bin``, the GUI's dataset names for ``.h5``.
        """
        if not super().matches(path):
            return False
        from .. import aeris10 as ae

        if str(path).lower().endswith(".h5"):
            return ae.looks_like_hdf5(path)
        return ae.looks_like_capture(path)

    def open(self, path, doppler_sign: int = 1, start_bin: int = 0, **_):
        from .. import aeris10 as ae

        frames = ae.read_hdf5(path) if str(path).lower().endswith(".h5") else ae.read_capture(path)
        for f in frames:
            power, rax, vax = f.to_radarbench_power(0, doppler_sign)
            yield Frame(
                t=f.frame_number * 32 * ae.PRI_LONG,
                rd=power,
                rd_axes={"dims": ("doppler", "range"), "range": ae.range_axis(start_bin), "velocity": vax},
                detections=ae.detections(f, start_bin=start_bin, doppler_sign=doppler_sign),
                meta={"frame_number": f.frame_number, "complete": f.complete},
            )


def _coffeecan_sniff(path):
    """Mode of a coffee-can WAV from its first 10 s ('doppler', 'ranging', 'sar'), or None if unreadable."""
    from .. import coffeecan as cc

    try:
        fs, data = cc.read_wav(path, max_seconds=10.0)
        return cc.identify_channels(data, fs).mode
    except (ValueError, OSError):
        return None


@register_device
class CoffeeCanRanging(Adapter):
    """MIT coffee-can radar, ranging/SAR mode WAV: ``ramps_per_frame`` up-ramps per frame (default 16).

    Why 16: the processing pipeline forms a range-Doppler map across the ramps of
    a frame, and that needs more than one ramp (16 ramps = 0.64 s, as Studio's
    own coffee-can reader uses).

    The file is opened with :func:`radarbench.coffeecan.open_wav`, which finds the
    sync channel automatically (left in the course wiring, right if swapped),
    reads any sample rate and 8/16/24/32-bit PCM or float WAV, measures the
    sync polarity from a moving target, aligns every ramp to its sync edge to
    a fraction of a sample, and drops partial ramps at either end.

    Params: ``f_start``, ``f_stop`` (your unit's measured sweep, Hz),
    ``ramps_per_frame``, ``preset`` ("ism" or "mit_example"), ``polarity``
    ("auto", "normal", "inverted"), ``ramp`` ("up" or "down"), ``ramp_s``,
    ``sync_channel``. Frame ``meta`` carries the channel/polarity notes.
    Hardware-verified (``hardware_verified = True``): on MIT's own example recording
    (``running_outside_20ms.wav``) it yields exactly the ramps of
    :func:`radarbench.coffeecan.open_wav`, whose results match MIT's published
    figures (docs/coffeecan.md), and it finds the inverted sync MIT's notes describe.
    """

    name = "coffeecan-ranging"
    description = "MIT coffee-can radar, ranging/SAR mode stereo WAV"
    hardware_verified = True
    kind = "raw"
    file_patterns = ("*.wav",)
    vendor_docs = (
        "https://ocw.mit.edu/courses/res-ll-003-build-a-small-radar-system-capable-of-sensing-range-doppler-and-synthetic-aperture-radar-imaging-january-iap-2011/pages/projects",
    )

    def matches(self, path) -> bool:
        return super().matches(path) and _coffeecan_sniff(path) in ("ranging", "sar")

    def open(
        self,
        path,
        f_start: float | None = None,
        f_stop: float | None = None,
        ramps_per_frame: int = 16,
        preset: str = "ism",
        polarity: str | None = None,
        ramp: str = "up",
        ramp_s: float | None = None,
        sync_channel: int | None = None,
        **_,
    ):
        from .. import coffeecan as cc

        rec = cc.open_wav(
            path,
            preset=preset,
            f_start=f_start,
            f_stop=f_stop,
            polarity=polarity,
            ramp_s=ramp_s,
            sync_channel=sync_channel,
            warn=False,
        )
        if rec.mode == "doppler":
            raise ValueError(
                f"{path}: no sync square wave found, so this is a Doppler-mode (or mono) recording. "
                "Open it with device 'coffeecan-doppler'."
            )
        times, prof, info = rec.ranging(ramp, return_info=True)
        wf = rec.fmcw(ramps_per_frame)
        meta = {
            "device_convention": "real audio video channel; sync marks the up-ramp; speed sign from ramp",
            "notes": rec.notes + info["notes"],
            "polarity": info["polarity"],
        }
        for k, i in enumerate(range(0, len(prof) - ramps_per_frame + 1, ramps_per_frame)):
            yield Frame(
                t=float(times[i]), raw=prof[i : i + ramps_per_frame][None], waveform=wf, meta=dict(meta, frame_number=k)
            )


@register_device
class CoffeeCanDoppler(Adapter):
    """MIT coffee-can radar, Doppler (CW) mode WAV: one block (default 0.1 s) per frame.

    The video channel is found automatically (the louder channel when the sync
    is switched off; the only channel of a mono file). Params: ``fc`` (your
    unit's Doppler-mode carrier, Hz; it sets the speed scale), ``block``
    (samples) or ``block_s`` (seconds), ``preset``. One real channel measures
    speed, not direction. Hardware-verified (``hardware_verified = True``): on MIT's
    own Doppler recording it yields exactly the decoder's video samples (each block's
    mean removed), and the standard pipeline's median traffic speed (9.25 m/s) agrees
    with the coffee-can speed tracker's (9.08 m/s).
    """

    name = "coffeecan-doppler"
    description = "MIT coffee-can radar, Doppler mode WAV"
    hardware_verified = True
    kind = "raw"
    file_patterns = ("*.wav",)
    vendor_docs = CoffeeCanRanging.vendor_docs

    def matches(self, path) -> bool:
        return super().matches(path) and _coffeecan_sniff(path) == "doppler"

    def open(
        self,
        path,
        fc: float | None = None,
        block: int | None = None,
        block_s: float | None = None,
        preset: str = "ism",
        sync_channel: int | None = None,
        video_channel: int | None = None,
        **_,
    ):
        from .. import coffeecan as cc

        rec = cc.open_wav(
            path, preset=preset, doppler_fc=fc, sync_channel=sync_channel, video_channel=video_channel, warn=False
        )
        if rec.mode != "doppler":
            raise ValueError(
                f"{path}: the sync square wave is running, so this is a {rec.mode}-mode recording: "
                "its video holds FMCW beat tones (ranges), which a Doppler analysis would show as "
                "fake speeds. Open it with device 'coffeecan-ranging'."
            )
        if block is None:
            block = int(round((rec.settings["doppler_block_s"] if block_s is None else block_s) * rec.fs))
        wf = cc.coffee_can_doppler(rec.settings["doppler_fc"], rec.fs, block)
        video = rec.video
        for k, i in enumerate(range(0, len(video) - block + 1, block)):
            blk = video[i : i + block] - video[i : i + block].mean()
            yield Frame(
                t=i / rec.fs,
                raw=blk.reshape(1, block, 1),
                waveform=wf,
                meta={
                    "frame_number": k,
                    "notes": rec.notes,
                    "device_convention": "one real channel: speed only (velocity >= 0)",
                },
            )


@register_device
class RawBinary(Adapter):
    """Any flat binary of ADC samples: describe the layout and give a waveform.

    Params: ``waveform`` (required), ``sample_format`` and ``order`` as in
    :func:`radarbench.datasets.read_raw_cube`.
    """

    name = "raw-binary"
    description = "Generic flat binary ADC file (you describe the layout)"
    kind = "raw"
    file_patterns = ("*.raw", "*.dat")

    def open(self, path, waveform=None, sample_format: str = "complex64", order: str = "pulse,rx,fast", **_):
        from ..datasets import read_raw_cube

        if waveform is None:
            raise ValueError("raw-binary needs waveform=... describing the radar")
        n_rx, n_p, n_f = waveform.raw_shape
        for k, cube in enumerate(read_raw_cube(path, n_rx, n_p, n_f, sample_format, order)):
            yield Frame(t=k * waveform.dwell_time, raw=cube, waveform=waveform)
