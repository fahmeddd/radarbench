# Rules for a radar reader

A reader turns one radar's files, or its live stream, into `Frame` objects. After that, everything in RadarBench works on that radar unchanged. These are the rules every reader follows. For a worked example, see [add your own radar](devices.md#4-tutorial-add-your-own-radar-about-50-lines).

## 1. Use public sources only

Write the reader from public documentation or open-source code, and list the links in `vendor_docs`. Read downloaded code, but do not run it. Copy only from MIT, BSD or Apache licensed code, and credit it.

## 2. Say what the radar gives

Set `kind` to `raw`, `rd` (range-Doppler maps), `points`, `tracks` or `speed`. For raw data, also give a `Waveform`: without it, a sample number cannot be turned into metres or a phase into m/s.

## 3. Convert to RadarBench's directions and units

| quantity | rule |
|---|---|
| velocity | positive = moving away |
| axes | x to the right, y straight ahead, z up, seen from the radar |
| angles | azimuth positive to the right, elevation positive upwards |
| units | metres, seconds, m/s, degrees |

Many vehicle datasets use x ahead and y to the left. For those, `x = -y_theirs` and `y = x_theirs`. Write the device's own convention in the docstring and in `meta["device_convention"]`.

**Can the sign of the velocity not be proven from the documentation?** Then accept `doppler_sign=+1` or `-1`, which multiplies the velocity after conversion. The name is the same in every reader, so Studio can offer one control for all of them.

**Range-Doppler maps** name their axes in `rd_axes["dims"]`, from `"range"`, `"doppler"` and `"angle"`. The values go in `rd_axes["range"]`, `rd_axes["velocity"]` and `rd_axes["angle_deg"]`.

**Is the strength of a point not a signal-to-noise ratio in dB?** Then set `meta["snr_db_is"]` to what it is, for example `"rcs_dBsm"` or `"intensity"`.

## 4. Test it byte for byte

In `tests/test_devices_<family>.py`, build a file exactly as the documentation describes, read it back and compare the values. For raw data and maps, also simulate a target, write it in the device's format, read it, run `RadarPipeline`, and check range **and velocity** against the truth. A wrong velocity sign is the most common mistake, and a range-only test does not catch it.

## 5. Be honest about hardware

`hardware_verified` stays `False` until a recording of a real radar with a known target has been read correctly. Say in the docstring what to check first.

## 6. Keep `import radarbench` light

Import optional packages (`h5py`, `pyserial`) inside the function that needs them. Tests that need them start with `pytest.importorskip`.
