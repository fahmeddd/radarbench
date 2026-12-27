# Contributing to RadarBench

Thank you for helping. This page explains how to set up a development copy, what a good
change looks like, and how releases are made. No prior open-source experience is assumed.

**First time here?** Jump to [Good first issues](#4-good-first-issues): small, well-described
tasks picked so you can make a useful change in an afternoon without knowing radar already.
**Want to know where things are?** [How the code is organised](docs/architecture.md) is a one-page map: what each module does and where a change belongs.
Have a real radar? [Adding a radar reader](#5-adding-a-radar-reader) and the
["Help test my radar"](https://github.com/fahmeddd/radarbench/issues/new?template=device_support.yml)
form are the most valuable things you can do for the project.

## 1. Set up a development copy

```bash
git clone https://github.com/fahmeddd/radarbench.git
cd radarbench
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
python -m pip install -e ".[dev]"
```

`-e` ("editable") means Python imports the package straight from your folder, so your edits
take effect without reinstalling. The `dev` extra installs everything: Studio, plotting,
HDF5, test, lint and docs tools.

## 2. Run the checks CI will run

```bash
python -m pytest -q -p no:cacheprovider -n auto tests   # the test suite, on all processor cores
ruff check .                                     # lint (style and likely bugs)
mkdocs build --strict                            # the docs site; broken links fail
```

GitHub runs the same tests on Linux, Windows and macOS with Python 3.10 to 3.13 for every
pull request, so a change that passes here will almost always pass there.

### Running the tests

Two tiers, chosen with pytest markers (registered in `pyproject.toml`):

```bash
python -m pytest -q -p no:cacheprovider -m "not slow and not realdata" tests   # fast tier, while you work
python -m pytest -q -p no:cacheprovider tests                                  # full suite, before you push
```

- `slow` marks a test that takes about 3 s or more; `realdata` marks a test that needs a
  downloaded dataset (`RADARBENCH_DATA_DIR`, see `docs/validation.md`) and is skipped without it.
  The slow list is in `tests/conftest.py`, chosen from `python -m pytest --durations=0`.
- How long they take (measured December 2026 on a 2-core machine, with the datasets present):
  the fast tier runs about 1680 tests in 5.5-6.5 minutes; the full suite runs about 1810 tests in
  31-39 minutes, most of it in the real-data checks (timings vary with the machine's load).
- CI always runs the **full** suite; the fast tier is only a shortcut for quick iteration.
- `RADARBENCH_SLOW=1` still switches on the few full-data re-runs that are skipped by default.
- Real-data checks can reuse the detections of earlier runs: set `RADARBENCH_CACHE_DIR` to a
  folder and the detection step (FFTs, CFAR, angle) of each recording is saved there and read back
  next time, bit for bit, so changing the tracker or grouping only re-runs those. Any change to the
  input files, the settings or the detection code makes it recompute. It is off when the variable
  is unset; delete the folder to clear it. If you edit a RadarBench file while Python is running (in a
  notebook, say), the cache switches itself off until you restart Python, because the code in memory
  would no longer match the files.

While you work, run only the tests of the file you change, e.g. `python -m pytest tests/test_metrics*.py`; GitHub runs the rest.

**Changed a tutorial?** Its notebook is made from it: run `python notebooks/build_notebooks.py` and commit both.

## 3. What a good change looks like

- **Every change comes with a test that checks physics against a prediction**, not just that
  the code runs. Example: a new CFAR detector should be tested by feeding it pure noise and
  checking the measured false-alarm rate matches the requested `pfa`; a range estimate should
  land within a fraction of a range bin of the true target. Where results are checked, check
  **velocity (Doppler vs truth) as well as range**.
- **Explain from first principles.** Docstrings, error messages and docs are read by
  beginners. Say *why*, from the physics up, in plain words: what the quantity means, where a
  formula comes from, what goes wrong if a setting is wrong.
- **Generic, published methods only.** Cite the textbook or paper in `docs/references.md`.
- **Keep the conventions** (see "Conventions" in `docs/inside.md`): phase `exp(-j2*pi*fc*tau)`,
  positive velocity = moving away, axes x right / y boresight / z up.
- Keep pull requests focused: one feature or fix per pull request is easiest to review.

## 4. Good first issues

Issues labelled
[`good first issue`](https://github.com/fahmeddd/radarbench/labels/good%20first%20issue)
are small and self-contained, and say in their text what physics you need, which files to
touch, and how to know you are done (the *acceptance criteria*, always including a test).
Other labels tell you what kind of work it is: `docs` (writing and tutorials), `algorithm`
(a signal-processing method), `device support` (reading a real radar's files) and
`help wanted` (bigger, but we would love help).

How to pick one up, step by step:

1. **Comment on the issue** ("I'd like to try this") so two people do not do the same work.
   A maintainer will reply and assign it to you. Questions are welcome in the same thread;
   there are no silly ones.
2. **Read the background it links.** Most issues point at one tutorial section or one
   function. [Tutorial 1](docs/tutorials/01_first_frame.md) explains, from scratch, how a
   radar measures range (echo delay turned into a beat frequency) and velocity (the echo's
   phase stepping from chirp to chirp, the Doppler effect); almost everything else builds
   on it.
3. **Write the test first.** A test here checks the physics, not just that code runs:
   simulate a target whose true range and velocity you chose, run your change, and assert
   the result is within a fraction of a bin of the truth, for **range and velocity**. The
   quickest pattern to copy is the README quickstart (`tests/test_readme_quickstart.py`
   runs it) or section 5 of Tutorial 1.
4. **Make the change, run the checks** in section 2, and open a pull request (section 6).
   A draft pull request early on is fine and is a good way to ask for help.

Not sure where to start? The docs label is the gentlest: reading a tutorial as a beginner
and fixing whatever confused you is a real contribution.

## 5. Adding a radar reader

A *reader* (in the code, an *adapter*) turns one radar's files into RadarBench `Frame`
objects, so the whole toolkit works on that radar unchanged. Every reader answers the same
five questions about the bytes on disk: how big each number is and in which byte order;
real or complex (I/Q) samples; in what order receivers, chirps and samples were written;
what waveform made them (sets the range and velocity scales); and which way is positive.

- **Start with the walk-through:** [Supported radars, section 4: add your own radar](docs/devices.md#4-tutorial-add-your-own-radar-about-50-lines)
  builds a complete reader in about 50 lines and then tests it.
- **The rules every reader follows** are in [docs/devices_contract.md](docs/devices_contract.md), one page:
  public documentation only (list it in `vendor_docs`), velocity **+ = moving away**, axes
  x right / y boresight / z up, a `doppler_sign` option when the sign cannot be proven from
  the documentation, optional dependencies imported lazily, and `hardware_verified = False`
  until someone checks a real recording.
- **Where things live:** readers are in `radarbench/devices/` (one file per family, for
  example `omnipresense.py` for a simple speed sensor or `ti_mmwave.py` for raw ADC data)
  and register themselves with `@register_device`. Their tests are in
  `tests/test_devices_<family>.py`.
- **The test that matters:** build a file byte-for-byte in the documented format (simulate
  a target with `radarbench.simulate_frame`, encode it), read it back with your reader, run
  `RadarPipeline`, and check range **and velocity** against the truth. A velocity with the
  wrong sign is the most common bug in a new reader, and a range-only test will not catch it.
- **Have the radar itself?** Record a known target (something at a measured distance,
  ideally moving at a known speed) and report what you got with the
  ["Help test my radar"](https://github.com/fahmeddd/radarbench/issues/new?template=device_support.yml)
  form. That is how a reader earns `hardware_verified = True`.

## 6. Pull requests

1. Fork the repository on GitHub and create a branch: `git checkout -b my-change`.
2. Make the change with its test; run the checks above.
3. Add a line under `## [Unreleased]` in `CHANGELOG.md`.
4. Push and open a pull request. Describe what changed and how you tested it.

## 7. Releasing (maintainers)

### One-time setup

**PyPI trusted publishing** lets GitHub upload to PyPI without any stored password or token:
PyPI checks a signed statement from GitHub saying which repository and workflow is asking.

1. Sign in at <https://pypi.org> (create an account and turn on two-factor authentication).
2. Go to **Your account -> Publishing -> Add a new pending publisher** and fill in:
   - PyPI Project Name: `radarbench`
   - Owner: `fahmeddd`
   - Repository name: `radarbench`
   - Workflow name: `release.yml`
   - Environment name: `pypi`
3. On GitHub, open the repository **Settings -> Environments -> New environment**, name it
   `pypi`. Optionally add yourself under "Required reviewers" so each upload waits for your
   approval click.
4. Before the first real release you can rehearse without publishing: on GitHub open
   **Actions -> Release -> Run workflow**. A manual run builds and tests everything but
   skips the PyPI upload and the GitHub release (those only run for a pushed `v*` tag).

**GitHub Pages** for the docs: **Settings -> Pages -> Build and deployment -> Source:
GitHub Actions**. The site appears at <https://fahmeddd.github.io/radarbench/> after the
next push to `main`.

### Each release

1. Set the version in **one place**: `__version__` in `radarbench/__init__.py`
   (packaging reads it from there).
2. Move the `## [Unreleased]` notes in `CHANGELOG.md` under a new version heading.
3. Commit, then tag and push:
   ```bash
   git tag v0.3.1
   git push origin main v0.3.1
   ```
4. The **Release** workflow then checks the tag matches `__version__`, builds the sdist and
   wheel, smoke-tests the wheel, builds and smoke-tests the Studio apps (Windows, macOS
   Apple-silicon and Intel, Linux), publishes to PyPI, and creates the GitHub release with
   all files attached.

The Studio apps are not code-signed (signing certificates cost money). First launch:
Windows shows "Windows protected your PC" (click **More info -> Run anyway**); macOS says the
app "cannot be opened" (right-click the app -> **Open** -> **Open**).

## 8. Building the Studio app yourself

```bash
python -m pip install ".[studio,hdf5]" pyinstaller
pyinstaller packaging/studio.spec --noconfirm --clean
# run: dist/RadarBenchStudio/RadarBenchStudio   (Windows: RadarBenchStudio.exe)
```

## Code of conduct

Everyone taking part agrees to the [Code of Conduct](CODE_OF_CONDUCT.md).
