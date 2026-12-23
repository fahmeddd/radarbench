"""Synthetic aperture radar (SAR): imaging for any radar the library models.

First principles in one paragraph
---------------------------------
A small antenna has a wide beam, so on its own it cannot tell apart two
targets at the same range. Move it along a path and record an echo at many
positions, and you have sampled the field a *large* antenna would have seen:
combine the echoes with the right phases and the result behaves like an
antenna as long as the path, with cross-range resolution ``lambda R / (2 L)``
(the 2: the path is travelled out and back). Everything in this package is a
way of doing that combination correctly and checking it against theory.

Module map
----------
geometry        Track (3-D positions + timestamps: rail, linear, circular, perturbed), Beam, scatterers
simdata         simulate_sar: raw data for FMCW / pulsed / coffee-can, stop-and-hop or within-chirp motion
compress        range profiles and wavenumber-domain data from each waveform's own range compression
backprojection  backproject: exact, any geometry, vectorised and chunked
omegak          omega_k: range migration + Stolt interpolation for straight uniform tracks
pfa             polar_format: spotlight imaging on the polar grid of spatial frequencies
autofocus       pga, pga_backprojection: phase-gradient autofocus
quality         impulse-response metrics (resolution, PSLR, ISLR), theory, moving-target shift
scenes          SARScene, SAR_SCENES, load_coffeecan_sar, IMAGE_FORMERS, form_image (Studio API)
legacy          the v0.3 helpers (simulate_rail_sar, cross_range_resolution, image_db)

See docs/sar.md for the beginner's guide and docs/tutorials/09_sar.md for a
runnable walk-through.
"""

from .autofocus import apply_phase_error, pga, pga_backprojection, residual_phase_rms
from .backprojection import backproject
from .compress import analytic, range_profiles, wavenumber_data
from .geometry import Beam, Track, as_scatterers, extended_target, rail_track
from .legacy import cross_range_resolution, image_db, simulate_rail_sar
from .omegak import omega_k
from .pfa import polar_format
from .quality import (
                      angular_resolution,
                      cross_range_resolution_theory,
                      grating_lobe_offsets,
                      image_contrast,
                      image_entropy,
                      impulse_response,
                      measure_irf,
                      moving_target_shift,
                      point_target_metrics,
                      radial_cuts,
                      radial_velocity_from_shift,
                      range_resolution_theory,
                      window_irf,
)
from .scenes import IMAGE_FORMERS, SAR_SCENES, SARScene, form_image, load_coffeecan_sar
from .simdata import simulate_sar

__all__ = [
    "Beam", "IMAGE_FORMERS", "SARScene", "SAR_SCENES", "Track", "analytic", "angular_resolution",
    "apply_phase_error", "as_scatterers", "backproject", "cross_range_resolution",
    "cross_range_resolution_theory", "extended_target", "form_image", "grating_lobe_offsets", "image_contrast",
    "image_db", "image_entropy", "impulse_response", "load_coffeecan_sar", "measure_irf",
    "moving_target_shift", "omega_k", "pga", "pga_backprojection", "point_target_metrics", "polar_format",
    "radial_cuts", "radial_velocity_from_shift", "rail_track", "range_profiles", "range_resolution_theory",
    "residual_phase_rms", "simulate_rail_sar", "simulate_sar", "wavenumber_data", "window_irf",
]
