# Model trained with blade fading

Three LightGBM models (different random starts), averaged; trained on **all** recordings of `split.json`, the former exam included, as recorded, weakened and with faded blades. It is the one to start from,
but no untouched recording is left to examine it: `fading.json` holds what whole-flight cross-validation says about this way of training. The model that sat the exam is in `../model/`.

Trained on Doppler pictures from Z. Guo, "MathWorks Radar Drone Classification Project Training Dataset", Zenodo, 2025, https://doi.org/10.5281/zenodo.15224888, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Please credit that dataset if you use or pass on these files.
