---
title: Gut Endoscopy Finder
emoji: 🔬
colorFrom: green
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
license: cc-by-4.0
short_description: Research demo that classifies GI endoscopy images
---

# Gut Endoscopy Finder

**Research and teaching demo only. Not a medical device. Not for diagnosis or treatment.**

Upload one endoscopy image. An ensemble of EfficientNet-B0 and ResNet50, fine-tuned on HyperKvasir, shows its
top-3 classes with calibrated confidence, a Grad-CAM heatmap of where it looked, a warning when it is unsure
(top probability below 60%) or when the image looks unusual, and, for polyps, a polyp outline from a U-Net.
University machine-learning project. The datasets are not included.

Trained on the HyperKvasir dataset (Borgli et al., CC BY 4.0). Research and teaching demo only.

## Files the Space needs
The Space root must contain:
- `app.py`, `inference.py`, `style.css`, `requirements.txt`, `README.md`, and `examples/` (optional) from `app/`
- `src/data.py`, `src/models_cls.py`, `src/models_seg.py`, `src/gradcam.py`, `src/calibrate_website.py` from the project
- `models/hyperkvasir_efficientnet_b0.pt` and `models/classes.json` (made by `src/export_for_app.py`;
  the `.pt` files are over 10 MB, so they must be stored with Git LFS on Hugging Face)
- optional (notebook 06; each one missing = a fallback, listed in the "About the model" tab):
  `models/hyperkvasir_resnet50.pt` + `.json`, `models/polyp_unet_resnet34.pt` + `.json`,
  `models/website_calibration.json`
- optional: `examples/` with `examples.csv` (test-split images only, from `src/select_examples.py`)
- optional: the test summary CSV and `website_ensemble_test.csv` in `results/` (the "About the model" and
  "Known limits" tabs)

Run locally from the project folder: `python app/app.py`. Smoke test: `python app/tests_smoke.py`.
