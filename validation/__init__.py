"""Validation of RadarBench on real, published radar recordings.

First principles
----------------
A simulator can only check that the code does what *we* think radar physics
does. Real recordings check it against what the world actually does: real
noise, real clutter, real people, birds and vehicles. This package reads two
public datasets and scores RadarBench's algorithms on them:

* :mod:`validation.radarscenes`: RadarScenes (Schumann et al. 2021),
  77 GHz automotive radar point clouds with per-point labels and the vehicle's
  odometry. Used for ego-velocity estimation (the radar measuring its own
  motion), the stationary/moving test, and point-cloud object classification.
* :mod:`validation.kth_saab`: the KTH/SAAB 77 GHz FMCW recordings
  (Karlsson et al. 2022) of people, birds, small multirotor aircraft and a
  corner reflector. Used for micro-Doppler spectrograms, body-velocity
  measurement and classification.
* :mod:`validation.raw_adc_awr1843`: raw ADC from a TI AWR1843 car
  radar (Gao et al.) with camera-derived object positions: the full standard
  chain (FFTs, CFAR, angle, tracker) on real raw data, nine angle methods,
  channel calibration and one track per object.
* :mod:`validation.carrada`: CARRADA 77 GHz range-Doppler maps
  (Ouaknine et al.) with every mover labelled: CFAR false-alarm rates and
  tracker false tracks.

This folder is part of the repository, not of the installed package: run it from the root of a clone.

No data ship with RadarBench. Download the datasets yourself (see
``docs/validation.md``), then point ``RADARBENCH_DATA_DIR`` at the folder that
holds them; :func:`data_paths` finds the files.
"""

from __future__ import annotations

import os
from pathlib import Path

from ._metrics import binary_scores, confusion_matrix, error_stats, format_confusion, per_class_scores

__all__ = ["data_paths", "binary_scores", "confusion_matrix", "error_stats", "per_class_scores", "format_confusion"]


def data_paths(root: str | os.PathLike | None = None) -> dict:
    """Locate the datasets under ``root`` (default: ``$RADARBENCH_DATA_DIR``).

    Expected layout (the layout the official downloads unpack to)::

        <root>/radarscenes/RadarScenes/data/sensors.json
        <root>/radarscenes/RadarScenes/data/sequence_<n>/radar_data.h5, scenes.json
        <root>/kth_saab/data_SAAB_SIRS_77GHz_FMCW.mat

    Returns ``{"radarscenes": Path | None, "radarscenes_sequences": [Path, ...],
    "kth_saab": Path | None}``; an entry is None (or empty) when not found.
    """
    root = root if root is not None else os.environ.get("RADARBENCH_DATA_DIR")
    out = {"radarscenes": None, "radarscenes_sequences": [], "kth_saab": None}
    if not root:
        return out
    root = Path(root)
    rs = root / "radarscenes" / "RadarScenes" / "data"
    if (rs / "sensors.json").is_file():
        out["radarscenes"] = rs
        seqs = [p for p in rs.glob("sequence_*") if (p / "radar_data.h5").is_file() and (p / "scenes.json").is_file()]
        out["radarscenes_sequences"] = sorted(seqs, key=lambda p: int(p.name.split("_")[1]))
    kth = root / "kth_saab" / "data_SAAB_SIRS_77GHz_FMCW.mat"
    if kth.is_file():
        out["kth_saab"] = kth
    return out
