"""Radar waveforms. Each implements :class:`Waveform`, so the rest of the library
works the same for all of them."""

from . import codes
from .base import C, Waveform, ula, ura
from .codes import MismatchedFilter, mls, mps_binary, p1, p2, p3, zadoff_chu
from .cw import CWDoppler
from .ddm import DDMMIMO
from .fmcw import FMCW
from .mimo import TDMMIMO
from .pmcw import PMCW
from .pulsed import LFMPulse, NLFMPulse, PhaseCodedPulse, Pulse, Pulsed, RectPulse, barker, frank, p4
from .stepped import SteppedFrequency

__all__ = [
    "C",
    "Waveform",
    "ula",
    "ura",
    "FMCW",
    "TDMMIMO",
    "DDMMIMO",
    "Pulsed",
    "CWDoppler",
    "Pulse",
    "RectPulse",
    "LFMPulse",
    "PhaseCodedPulse",
    "barker",
    "frank",
    "p4",
    "NLFMPulse",
    "SteppedFrequency",
    "PMCW",
    "codes",
    "MismatchedFilter",
    "p1",
    "p2",
    "p3",
    "zadoff_chu",
    "mps_binary",
    "mls",
]
