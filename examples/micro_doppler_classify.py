"""Micro-Doppler: spectrograms of a drone, bird, person and vehicle, then a classifier.

Model parameters come from published measurements (docs/references.md). The
classifier here is trained on simulated data only; see examples/real_data.py
for training it on your own labelled recordings.

Run:  python examples/micro_doppler_classify.py
"""


import radarbench as orad
from radarbench import microdoppler as md

# A 24 GHz CW motion sensor. Sampling at 40 kHz covers +/-125 m/s, enough for
# most rotor blade tips (~50-240 m/s); 512-sample windows give ~1 m/s bins.
radar = orad.CWDoppler(fc=24.125e9, sample_rate=40e3, n_samples=4096)
WIN, HOP = 512, 64
print(f"Unambiguous velocity: +/-{radar.max_velocity:.0f} m/s\n")

# 1. One spectrogram per class, using measured parameters.
examples = {
    "drone (DJI Phantom 4 preset)": md.drone_from_preset("DJI Phantom 4", body_velocity=4.0),
    "bird (350 g, Pennycuick wingbeat)": md.BirdModel(300, 10.0, wing_length=0.4 * md.bird_from_mass(0.35)[0],
                                                      flap_rate_hz=md.bird_from_mass(0.35)[2]),
    "person walking 1.4 m/s": md.HumanModel(300, 1.4, gait_rate_hz=0.95),
    "vehicle 15 m/s": md.VehicleModel(300, 15.0),
}
specs = {}
for name, model in examples.items():
    x = md.simulate_micro_doppler(model, radar, duration=1.0, snr_db=25, rng=0)
    specs[name] = md.spectrogram(x, radar.pri, radar.wavelength, window_len=WIN, hop=HOP)
    f = dict(zip(md.FEATURE_NAMES, md.extract_features(specs[name])))
    print(f"{name:<36} spread p90 {10 ** f['doppler_spread_p90'] - 1:6.1f} m/s   "
          f"cadence {f['cadence_hz']:5.1f} Hz   body {f['body_speed']:5.1f} m/s")

# 2. Train and test on a simulated dataset spread over measured parameter ranges.
print("\nBuilding dataset (~15 s)...")
X, y, names = md.make_dataset(radar, n_per_class=100, duration=1.0, snr_db_range=(5, 25),
                              window_len=WIN, hop=HOP, rng=1)
Xtr, Xte, ytr, yte = md.train_test_split(X, y, test_fraction=0.3, rng=2)
clf = md.SoftmaxClassifier().fit(Xtr, ytr, names)
print(md.classification_report(yte, clf.predict(Xte), names))
clf.save("micro_doppler_classifier.npz")

try:
    import matplotlib.pyplot as plt

    from radarbench.plotting import plot_spectrogram

    fig, axes = plt.subplots(2, 2, figsize=(13, 7))
    zoom = [(-80, 80), (-5, 25), (-10, 10), (0, 30)]  # each class on a readable scale
    for ax, (name, s), lim in zip(axes.ravel(), specs.items(), zoom):
        plot_spectrogram(s, ax, title=name, v_limits=lim)
    fig.tight_layout()
    fig.savefig("micro_doppler.png", dpi=110)
    print("\nSaved micro_doppler.png")
except ImportError:
    pass
