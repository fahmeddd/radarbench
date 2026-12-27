"""TI's raw files: the settings from mmWave Studio's log, captures split over files, and the exam on real recordings."""

import os

import numpy as np
import pytest

import radarbench as rb
from radarbench.devices import guess_device, open_recording
from radarbench.devices.ti_mmwave import encode_dca1000, parse_cfg
from radarbench.validation import ti_board

# the settings lines of a real log (doi 10.5281/zenodo.25006900, CC BY 4.0), as mmWave Studio writes them
LOG = """API:select_chip_version,IWR6843,0,
API:ChannelConfig,7,15,0,
API:AdcOutConfig,2,1,0,
API:ProfileConfig,0,1491308089,500,600,4000,0,0,2486,0,256,10000,0,0,30,0,
API:ChirpConfig,0,0,0,0,0,0,0,7,0,
API:FrameConfig,0,0,50,128,16000000,0,512,0,
"""


def test_studio_log_gives_the_published_settings():
    """The dataset's own table: 60 GHz, 90 MHz/us, 6.5 cm, +/-27.0 m/s, 128 chirps, 80 ms."""
    c = parse_cfg(LOG)
    wf = c.waveform()
    assert c.profile.start_freq_ghz == pytest.approx(60, abs=1e-3) and c.slope == pytest.approx(90e12, rel=1e-3)
    assert wf.raw_shape == (4, 128, 256) and c.frame_period == pytest.approx(0.08)
    assert wf.range_resolution == pytest.approx(0.065, abs=5e-4) and wf.max_velocity == pytest.approx(27.0, abs=0.05)
    c77 = parse_cfg("06-Oct-2026 14:07:50: " + LOG.replace("IWR6843", "AWR1843").replace("1491308089", "1435388860"))
    assert c77.profile.start_freq_ghz == pytest.approx(77, abs=1e-3)
    with pytest.raises(ValueError, match="FrameConfig"):
        parse_cfg(LOG[: LOG.index("API:FrameConfig")])
    with pytest.raises(NotImplementedError, match="differ"):
        parse_cfg(LOG.replace("ChirpConfig,0,0,0,0", "ChirpConfig,0,0,0,9"))


def test_capture_split_over_files_finds_its_own_log(tmp_path):
    wf = parse_cfg(LOG).waveform()
    cubes = [np.round(50 * rb.simulate_frame(wf, [rb.Target(4 - 0.1 * k, -1.2, snr_db=0)], rng=k)) for k in range(3)]
    data = b"".join(encode_dca1000(x, 1).tobytes() for x in cubes)
    cut = len(data) // 2 + 6  # in the middle of a frame
    for k, part in enumerate((data[:cut], data[cut:])):
        (tmp_path / f"walk_Raw_{k}.bin").write_bytes(part)
    (tmp_path / "walk_LogFile.txt").write_text(LOG)
    assert guess_device(tmp_path / "walk_Raw_0.bin") == ["ti-dca1000"]
    got = list(open_recording(tmp_path / "walk_Raw_0.bin"))
    assert [f.t for f in got] == pytest.approx([0, 0.08, 0.16])
    for f, x in zip(got, cubes):
        np.testing.assert_array_equal(f.raw, x)
    d = max(rb.RadarPipeline(wf).process(got[2].raw).detections, key=lambda d: d.snr_db)
    assert d.range == pytest.approx(3.8, abs=0.02) and d.velocity == pytest.approx(-1.2, abs=0.05)


def test_the_measuring_scripts_on_a_simulated_person():
    wf = rb.FMCW(60.8e9, 3.0e9, 30.8e-6, 2.6e6, 80, 4, 17e-6, n_rx=4)
    chest = lambda t: 1.5 + 0.004 * np.sin(2 * np.pi * 0.25 * t)  # noqa: E731
    wall = rb.Target(2.6, snr_db=20)
    rng = np.random.default_rng(0)
    frames = [rb.simulate_frame(wf, [rb.Target(chest(t), snr_db=5), wall], rng=rng) for t in np.arange(0, 16, 0.04)]
    assert ti_board.breathing_distance(frames, wf, 0.04) == pytest.approx(1.5, abs=0.02)


@pytest.mark.realdata
def test_exam_on_a_real_ti_board():
    """Marks written on 27 Dec 2026 before the recordings were opened (docs/validation/25_a_real_ti_board.md)."""
    found = ti_board.files(os.environ.get("RADARBENCH_DATA_DIR") or "/none")
    seated = [k for k in ti_board.SEATED if k in found]
    walkers = [k for k in ti_board.WALKERS if k in found]
    if not seated or len(walkers) < 10:
        pytest.skip("set RADARBENCH_DATA_DIR to a folder with ti_iwr6843/ (see radarbench/validation/ti_board.py)")
    for k in seated:
        assert ti_board.seated_distance(found[k]) == pytest.approx(ti_board.SEATED[k], abs=0.25), k
    s = ti_board.score([ti_board.approach(found[k]) for k in walkers])
    assert s["same_direction"] >= 0.95 and s["approaching"] >= 9
    assert s["speed_difference"] <= 0.25 and s["relative"] <= 0.15


@pytest.mark.parametrize(
    "chip,ghz,slope", [("AWR1642", 77, 60), ("IWR1443", 77, 60), ("AWR2944", 77, 60), ("IWR6443", 57.75, 45)]
)
def test_the_chip_sets_the_frequency_scale(chip, ghz, slope):
    log = LOG.replace("IWR6843", chip).replace("1491308089", "1435388860").replace(",2486,", ",1243,")
    c = parse_cfg(log)
    assert c.profile.start_freq_ghz == pytest.approx(ghz, rel=1e-4) and c.slope / 1e12 == pytest.approx(slope, rel=1e-3)


def test_studio_log_with_leftovers_of_earlier_setups():
    extra = LOG.replace(
        "API:ChirpConfig,0", "API:ProfileConfig,1,1491308089,500,600,4000,0,0,1000,0,64,5000,0,0,30,0,\nAPI:ChirpConfig,0"
    )
    extra = extra.replace("API:FrameConfig", "API:ChirpConfig,5,5,1,77,0,0,0,1,0,\nAPI:FrameConfig")
    assert parse_cfg(extra).waveform() == parse_cfg(LOG).waveform()
