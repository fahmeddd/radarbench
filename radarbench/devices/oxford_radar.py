"""Oxford Radar RobotCar polar scans: Navtech CTS350-X power returns in a PNG.

Format overview
---------------
The Oxford Radar RobotCar dataset stores each 360-degree sweep of its
scanning FMCW radar as one lossless, 8-bit greyscale PNG. A scanning radar
points its beam in one direction at a time and measures echo power versus
distance (a *range profile*) for that direction; stacking the profiles gives
a range-azimuth image, which is exactly what the PNG holds:

* one **row per azimuth** (400 rows in the published configuration),
* the first **11 columns of each row are metadata**, not power: an int64
  UNIX timestamp in microseconds (columns 1-8), a uint16 sweep counter
  (columns 9-10) and a uint8 valid flag (column 11),
* the remaining columns are 8-bit power returns, one per range bin
  (3768 bins in the published configuration, so the image is 3779 columns
  wide). Bin ``i`` covers ``[i, i+1)`` bin widths, so its centre is
  ``(i + 0.5) * resolution``: the dataset SDK's own polar-to-Cartesian code
  subtracts that half bin (``sample_u = (r - res/2) / res``). The bin width
  itself is 4.38 cm in the dataset paper but hard-coded as 4.32 cm in the
  SDK's ``load_radar``; pass ``range_resolution_m`` to choose (default 4.38 cm).

The sweep counter is the antenna encoder reading. The dataset documentation
converts it with ``azimuth (radians) = sweep_counter / encoder_size * 2*pi``
where ``encoder_size`` is 5600 in the published configuration (so one
encoder step is 360/5600 = 0.064 degrees, and consecutive rows step by
5600/400 = 14 counts = 0.9 degrees).

Conventions
-----------
RadarBench azimuth is 0 along boresight (+y, straight ahead) and positive
toward +x (right), i.e. clockwise seen from above. The Oxford vehicle frame
is x forward / y right, and the encoder counts up in the direction of
rotation, so by default (``azimuth_sign=+1``) the converted angle is
``sweep_counter / encoder_size * 360`` wrapped into [-180, 180). This
direction agrees with the SDK, which draws forward up and right to the
right and takes the angle as ``arctan2(right, forward)``, but it has not
been checked against a real scan (``hardware_verified = False``): on a real recording, confirm that a target on the vehicle's right
reads near +90 degrees; pass ``azimuth_sign=-1`` if it reads -90 instead.
The metadata integers are read little-endian, matching the dataset's own
parsers on little-endian machines; check the decoded timestamps against the
file name (the scan's starting UNIX timestamp in microseconds) on a real
scan.

No velocity
-----------
This radar measures power versus range at each pointing direction; it does
not measure Doppler, so there is **no velocity** in the data. The frame
says so explicitly: ``meta["velocity_available"]`` is ``False``,
``meta["velocity_mps"]`` is NaN (never 0, which would look like
"stationary"), and the map axes carry no velocity axis.

A row is valid only when its flag byte is 255 (as in the SDK's
``load_radar``); other rows are azimuths the dataset interpolated after a
dropped packet. They are masked out of the map (NaN) rather than presented
as measurements, and ``meta["valid"]`` keeps the per-row flag.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Iterator

import numpy as np

from . import Adapter, Frame, register_device

#: Metadata columns at the start of every row (timestamp, sweep counter, valid).
METADATA_COLUMNS = 11
#: Encoder counts per revolution in the published configuration.
DEFAULT_ENCODER_SIZE = 5600
#: Range bin size in metres in the published configuration (4.38 cm).
DEFAULT_RANGE_RESOLUTION_M = 0.0438
#: Published image size: 400 azimuths x (11 metadata + 3768 range bins).
PUBLISHED_SHAPE = (400, METADATA_COLUMNS + 3768)

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _png_header(path) -> tuple[int, int, int, int] | None:
    """(width, height, bit depth, colour type) from a PNG IHDR, or None.

    Read directly so :meth:`OxfordRadar.matches` needs no optional package:
    a PNG starts with an 8-byte signature, then the IHDR chunk (length,
    ``IHDR``, width and height as big-endian uint32, bit depth, colour
    type). Colour type 0 is greyscale.
    """
    try:
        with open(path, "rb") as fh:
            head = fh.read(8 + 4 + 4 + 13)
    except OSError:
        return None
    if len(head) < 29 or head[:8] != _PNG_SIGNATURE or head[12:16] != b"IHDR":
        return None
    width, height = struct.unpack(">II", head[16:24])
    return width, height, head[24], head[25]


@register_device
class OxfordRadar(Adapter):
    """Oxford Radar RobotCar polar scan PNG -> ``kind="rd"`` range-azimuth map.

    Not yet checked against a real scan (``hardware_verified = False``):
    first check that the decoded timestamps match the file name and that a
    target on the vehicle's right reads near +90 degrees (see the module
    docstring). The options are described in :meth:`open`.
    """

    name = "oxford-radar"
    description = "Oxford Radar RobotCar polar scan PNG (Navtech CTS350-X, range-azimuth power)"
    kind = "rd"
    file_patterns = ("*.png",)
    vendor_docs = (
        "https://oxford-robotics-institute.github.io/radar-robotcar-dataset/documentation",
    )
    hardware_verified = False

    def matches(self, path) -> bool:
        # ".png" is generic, so look inside: claim only an 8-bit greyscale
        # PNG of the published scan size, or one inside the dataset's
        # radar/ folder (the Velodyne PNGs live in velodyne_left/right).
        if not super().matches(path):
            return False
        header = _png_header(path)
        if header is None:
            return False
        width, height, bit_depth, colour_type = header
        if bit_depth != 8 or colour_type != 0 or width <= METADATA_COLUMNS:
            return False
        if (height, width) == PUBLISHED_SHAPE:
            return True
        return Path(path).parent.name.lower() == "radar"

    def open(
        self,
        path,
        *,
        range_resolution_m: float = DEFAULT_RANGE_RESOLUTION_M,
        encoder_size: int = DEFAULT_ENCODER_SIZE,
        azimuth_sign: int = 1,
        **_,
    ) -> Iterator[Frame]:
        """Read one polar scan PNG and yield a single range-azimuth frame.

        Parameters
        ----------
        range_resolution_m : float, default ``0.0438``
            Range bin size in metres. 4.38 cm is the dataset paper's value;
            the dataset SDK hard-codes 4.32 cm, so check which your release
            uses. Bin ``i`` is labelled at its centre,
            ``(i + 0.5) * range_resolution_m``, as in the SDK.
        encoder_size : int, default ``5600``
            Encoder counts per revolution, for converting the sweep
            counter to azimuth.
        azimuth_sign : {+1, -1}, default ``+1``
            ``+1`` when the encoder counts clockwise from straight ahead
            (RadarBench azimuth, + toward the right); ``-1`` flips it.

        Yields
        ------
        Frame
            ``rd`` is the power map normalised to 0..1 with shape
            ``(n_azimuths, n_range_bins)`` and NaN rows where the valid
            flag is not 255; ``rd_axes`` names the dims ``("angle", "range")``
            with ``angle_deg`` and ``range`` (metres) axes. There is no
            velocity axis: this radar does not measure Doppler.
        """
        if range_resolution_m <= 0:
            raise ValueError(f"range_resolution_m must be positive, got {range_resolution_m!r}")
        if encoder_size <= 0:
            raise ValueError(f"encoder_size must be positive, got {encoder_size!r}")
        if azimuth_sign not in (-1, 1):
            raise ValueError(f"azimuth_sign must be +1 or -1, got {azimuth_sign!r}")
        try:
            from PIL import Image
        except ImportError as e:  # optional dependency, imported lazily
            raise ImportError(
                "reading Oxford Radar RobotCar PNG scans needs Pillow: pip install Pillow"
            ) from e

        with Image.open(path) as image:
            if image.mode != "L":
                raise ValueError(
                    f"expected an 8-bit greyscale ('L') PNG, got mode {image.mode!r}; "
                    "Oxford polar scans store one byte per pixel"
                )
            data = np.asarray(image)
        if data.ndim != 2 or data.shape[1] <= METADATA_COLUMNS:
            raise ValueError(
                f"expected a 2-D image wider than the {METADATA_COLUMNS} metadata "
                f"columns, got shape {data.shape}"
            )

        # Metadata bytes, little-endian as in the dataset's own parsers.
        timestamps_us = (
            np.ascontiguousarray(data[:, :8]).view("<i8").ravel().astype(np.int64)
        )
        sweep_counter = (
            np.ascontiguousarray(data[:, 8:10]).view("<u2").ravel().astype(np.int64)
        )
        valid = data[:, 10] == 255  # the SDK's rule: anything else was interpolated

        azimuth_deg = azimuth_sign * (sweep_counter / encoder_size * 360.0)
        azimuth_deg = (azimuth_deg + 180.0) % 360.0 - 180.0

        power = data[:, METADATA_COLUMNS:].astype(np.float32) / 255.0
        power[~valid] = np.nan  # interpolated rows are not measurements

        n_bins = power.shape[1]
        yield Frame(
            t=float(timestamps_us[0]) / 1e6 if len(timestamps_us) else 0.0,
            rd=power,
            rd_axes={
                "dims": ("angle", "range"),
                "angle_deg": azimuth_deg,
                "range": (np.arange(n_bins) + 0.5) * range_resolution_m,  # bin centres
            },
            meta={
                "frame_number": 0,
                "device_convention": (
                    "Oxford Radar RobotCar: sweep_counter/encoder_size*360 deg "
                    f"clockwise from forward, azimuth_radarbench = wrap(that) * ({azimuth_sign:+d}); "
                    "power 0..1, no Doppler"
                ),
                "timestamps_us": timestamps_us,
                "sweep_counter": sweep_counter,
                "valid": valid,
                "velocity_available": False,
                "velocity_mps": math.nan,
                "azimuth_sign": azimuth_sign,
                "encoder_size": encoder_size,
                "range_resolution_m": range_resolution_m,
            },
        )
