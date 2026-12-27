# About the project

## How it was made

RadarBench is Fahim Ahmed's project. He defined what it should be (an open-source
radar toolkit for learning and testing radar processing), which radars and recordings it must work with, the conventions it
follows, and the standard it is held to: every result checked against physics,
with velocity verified alongside range. Development was AI-assisted.

The test suite, the [verified behaviour](checked.md) table and the
[real-data page](validation.md) say exactly what has been checked.
Parts are proven on real recordings from public datasets and MIT's coffee-can radar, but none yet on
radar hardware of the project's own, so most of the processing chain is still **beta**. Bug reports,
reviews and real recordings with known truth are very welcome.

## Meet Blip

<img src="img/brand/radarbench_mascot.png" alt="Blip, the RadarBench mascot" width="128" align="right">

Blip is RadarBench's mascot: a little lab robot with a radar dish for a head
and a screen for a face, working at a test bench with a wrench in hand and an
oscilloscope showing a radar return. That's what RadarBench is for: putting
radar processing on the bench to build, measure and test it. The logo, icon
and social card are in [docs/img/brand](https://github.com/fahmeddd/radarbench/tree/main/docs/img/brand) and are covered by the
same MIT license as the code.

## Acknowledgements

RadarBench builds on other people's work, credited in detail in
[docs/references.md](references.md):

- **The MIT coffee-can radar** course by Gregory L. Charvat and colleagues
  (MIT Lincoln Laboratory, MIT OpenCourseWare RES.LL-003, CC BY-NC-SA). No
  course files are included in this repository.
- **AERIS-10**, the open-source pulsed-LFM phased-array radar by Nawfal Motii
  (MIT license), for its documented data format.
- **OpenRadar** by PreSense, whose TI DCA1000 data format we studied; our
  reader is an independent implementation.
- **Stone Soup**, the Stone Soup tracking framework (https://github.com/dstl/Stone-Soup,
  MIT licence): `radarbench.tracking_gnn` is a port of its global nearest neighbour
  tracker (version 1.9.1), adapted with credit; its licence notice is in
  [THIRD_PARTY_LICENSES](https://github.com/fahmeddd/radarbench/blob/main/THIRD_PARTY_LICENSES).
- **doatools.py** by Mianzhi Wang (https://github.com/morriswmz/doatools.py, MIT licence):
  `radarbench.angle_doatools` ports its direction finding methods (MUSIC, root-MUSIC, ESPRIT,
  Min-Norm, MVDR, CML, AML, WSF, spatial smoothing, MDL/AIC) and Cramér–Rao bounds.
- **Acoular** by the Acoular Development Team (https://github.com/acoular/acoular, BSD 3-Clause
  licence): `radarbench.angle_cleansc` ports its CLEAN-SC deconvolution.
- **pyroomacoustics** by EPFL-LCAV, Robin Scheibler and contributors
  (https://github.com/LCAV/pyroomacoustics, MIT licence): `radarbench.angle_srp` ports its SRP-PHAT.
  These three ports are checked against the libraries' own outputs (docs/validation.md, section 11);
  their licence notices are in THIRD_PARTY_LICENSES.
- **asterix-specs** by Zoran Bošnjak and contributors
  (https://github.com/zoranbosnjak/asterix-specs, BSD 3-Clause licence): the item layouts in
  `radarbench.devices.asterix` are made from its definitions of EUROCONTROL's public standard.
- **FilterPy** by Roger R. Labbe Jr (https://github.com/rlabbe/filterpy, MIT licence):
  `radarbench.filters_filterpy` ports its Kalman, extended and unscented Kalman, IMM and g-h
  (alpha-beta) filters and its process-noise helpers (version 2.0.0), checked against FilterPy itself
  (docs/validation.md, section 12); its licence notice is in THIRD_PARTY_LICENSES. Roger Labbe's book
  *Kalman and Bayesian Filters in Python* is the best free introduction to these filters.
- **Published measurements** used by the simulators (Barbosa et al.,
  Semkin et al., Ritchie et al. / UCL NetRAD, Pennycuick, MITRE gait studies)
  and the **textbooks** behind the standard methods (Richards, Skolnik,
  Rohling, Schmidt, Roy & Kailath, Carrara/Goodman/Majewski, Bar-Shalom and
  others).
- **Manufacturer documentation** from Texas Instruments, Infineon, Acconeer,
  OmniPreSense and Analog Devices for the device readers.
- **Public datasets** used to test RadarBench on real data: KTH/SAAB 77 GHz
  (people, birds, multirotors), the University of Glasgow human-activity set,
  RadarScenes, the clinical radar vital-signs dataset by Schellenberger et
  al., and the raw-ADC automotive dataset by Xiangyu Gao et al. (none are included in this repository; see the real-data page for licences).
- **Contributors:** [ShashankS1011](https://github.com/ShashankS1011) (log-CFAR, CSV
  detection reader, speed-limit warning, truth overlays, report units, doc examples,
  Tutorial 1 exercise), [kanalia7355](https://github.com/kanalia7355) (Oxford Radar
  RobotCar reader, velocity unfolding from a speed hint),
  [madireis](https://github.com/madireis) (CSV detection writer) and
  [jay23606](https://github.com/jay23606) (Blackman-Harris and Nuttall windows).
  Thank you!

## How to cite

If RadarBench helps your work, please cite it:

```bibtex
@software{radarbench,
  author  = {Ahmed, Fahim},
  title   = {{RadarBench}: an open-source radar signal-processing toolkit in Python},
  year    = {2026},
  version = {0.5.1},
  url     = {https://github.com/fahmeddd/radarbench},
  license = {MIT},
  note    = {AI-assisted development}
}
```

GitHub's "Cite this repository" button uses [CITATION.cff](https://github.com/fahmeddd/radarbench/blob/main/CITATION.cff).

The methods are textbook and published ones; please also cite the original
sources listed in [docs/references.md](references.md) for the specific
methods and measured parameters you rely on.
