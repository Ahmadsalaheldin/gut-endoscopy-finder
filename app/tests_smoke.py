# Smoke tests for the website's inference code (no real weights needed; the page tests run only if Gradio
# is installed). Uses RANDOMLY initialised models written to a temporary folder: only for testing, never shipped.
# Covers version 2 too: ensemble, temperatures, flip averaging, unusual-image warning, polyp outline,
# test-split gallery, measured limits, and a fallback for every missing or wrong optional file.
# Run:  python app/tests_smoke.py   (optional: path to a sample image as the first argument)

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inference                                # noqa: E402
from inference import InputProblem, check_endoscopy_like, load_model, predict   # noqa: E402
from calibrate_website import combine, ece, fit_temperature, fit_threshold, model_logits, softmax   # noqa: E402
from models_cls import build_classifier, build_efficientnet   # noqa: E402

CLASSES = ["cecum", "esophagitis", "polyps", "pylorus", "ulcerative-colitis", "z-line"]


def sample_image() -> Image.Image:
    """A real sample image if a path is given, otherwise a reddish synthetic picture with some texture."""
    if len(sys.argv) > 1:
        return Image.open(sys.argv[1]).convert("RGB")
    rng = np.random.default_rng(0)
    shade = np.linspace(0.4, 1.0, 600)[None, :] * np.linspace(0.5, 1.0, 480)[:, None]   # dark-to-bright structure
    pixels = np.stack([220 * shade, 110 * shade, 95 * shade], axis=2).astype(np.float32)   # reddish tissue colours
    pixels += rng.normal(0, 25, pixels.shape)
    return Image.fromarray(pixels.clip(0, 255).astype(np.uint8))


def random_model_files(folder: Path) -> tuple[Path, Path]:
    """Write random weights and a classes file, in the same format as src/export_for_app.py."""
    torch.manual_seed(0)
    model_file, classes_file = folder / "model.pt", folder / "classes.json"
    torch.save(build_efficientnet(len(CLASSES), pretrained=False).state_dict(), model_file)
    classes_file.write_text(json.dumps({"classes": CLASSES, "run": "random-test", "best_epoch": 0}))
    return model_file, classes_file


def extra_files(folder: Path) -> dict:
    """Random ResNet50 and U-Net weights, and a calibration file that matches them (format of notebook 06)."""
    from models_seg import build_seg_model
    torch.manual_seed(1)
    files = {"resnet_file": folder / "resnet.pt", "unet_file": folder / "unet.pt",
             "calibration_file": folder / "calibration.json"}
    torch.save(build_classifier("resnet50", len(CLASSES), pretrained=False).state_dict(), files["resnet_file"])
    (folder / "resnet.json").write_text(json.dumps({"classes": CLASSES, "run": "random-resnet", "best_epoch": 0}))
    torch.save(build_seg_model("unet_resnet34", pretrained=False).state_dict(), files["unet_file"])
    files["calibration_file"].write_text(json.dumps(calibration()))
    return files


def calibration(effnet_run: str = "random-test") -> dict:
    return {"classes": CLASSES, "models": {"efficientnet": {"run": effnet_run, "temperature": 2.0},
                                           "resnet50": {"run": "random-resnet", "temperature": 1.5}},
            "ensemble_weights": {"efficientnet": 0.3, "resnet50": 0.7},
            "ood": {"threshold": 0.999, "flagged_hyperkvasir_val": 0.05, "flagged_kvasir_capsule_val": 0.6,
                    "flagged_noise": 0.9}}


def check_version2(tmp: Path, model_file: Path, classes_file: Path, image: Image.Image) -> None:
    """Ensemble, calibration, flip averaging, warnings, outline, and the fallbacks."""
    files = extra_files(tmp)
    missing = {"resnet_file": tmp / "no.pt", "unet_file": tmp / "no_unet.pt", "calibration_file": tmp / "no.json"}

    # 8. the calibration maths: a 3x over-confident model gets temperature about 3; thresholds separate groups
    rng = np.random.default_rng(0)
    true_logits = rng.normal(0, 2, (4000, 4))
    labels = np.array([rng.choice(4, p=p) for p in softmax(true_logits)])
    t = fit_temperature(3 * true_logits, labels)
    assert 2.6 <= t <= 3.4, f"fitted temperature {t}"
    assert ece(softmax(3 * true_logits, t), labels) < ece(softmax(3 * true_logits), labels), "temperature must help"
    assert fit_threshold(np.array([0.9, 0.95, 0.99]), np.array([0.3, 0.5])) == 0.9, "threshold"

    # 9. everything there: ensemble with the fitted temperatures and weights, flip averaging
    full = load_model(model_file, classes_file, **files)
    assert full.resnet is not None and full.unet is not None and full.ood_threshold == 0.999 and not full.notes
    result = predict(full, image)
    x = inference._TRANSFORM(image)[None]
    with torch.inference_mode():
        expected = combine([model_logits(full.model, x).numpy(), model_logits(full.resnet, x).numpy()],
                           [2.0, 1.5], [0.3, 0.7])[0]
        mirrored = model_logits(full.model, x.flip(3))
        assert torch.allclose(model_logits(full.model, x), mirrored, atol=1e-5), "flip averaging: mirror gives the same"
    assert np.allclose(list(result.probabilities.values()), expected, atol=1e-5), "ensemble probabilities"
    assert abs(sum(result.probabilities.values()) - 1) < 1e-4
    assert result.unusual, "a random model is never 99.9% sure: the unusual-image warning must show"

    # 10. polyp outline: drawn only for "polyps"; the ring is green, the inside unchanged
    disc = np.zeros((256, 256), bool)
    disc[(np.arange(256)[:, None] - 128) ** 2 + (np.arange(256)[None, :] - 128) ** 2 < 60 ** 2] = True
    plain = Image.new("RGB", (300, 300), (120, 60, 50))
    drawn = np.asarray(inference.draw_outline(plain, disc))
    green = (drawn == inference.OUTLINE_COLOUR).all(axis=2)
    assert 0 < green.sum() < 0.1 * green.size and (drawn[150, 150] == (120, 60, 50)).all(), "outline ring"
    top = result.top_class
    full.classes = [("polyps" if c == top else top if c == "polyps" else c) for c in full.classes]  # make top "polyps"
    real_mask = inference.polyp_mask
    assert inference.polyp_mask(full.unet, image).shape == (256, 256)
    inference.polyp_mask = lambda unet, picture: disc            # a known mask, to check the drawing path
    try:
        polyp = predict(full, image)
    finally:
        inference.polyp_mask = real_mask
    assert polyp.top_class == "polyps" and polyp.outlined is not None and "Green line" in polyp.polyp_note
    assert polyp.outlined.size == polyp.display_image.size

    # 11. fallbacks: nothing optional -> EfficientNet alone, temperature 1, no warning, no outline
    alone = load_model(model_file, classes_file, **missing)
    assert alone.resnet is None and alone.unet is None and alone.ood_threshold is None and len(alone.notes) == 3
    assert alone.weights == {"efficientnet": 1.0} and alone.temperatures["efficientnet"] == 1.0
    own_top = predict(alone, image).top_class                      # make its own top class "polyps"; no U-Net
    alone.classes = [("polyps" if c == own_top else own_top if c == "polyps" else c) for c in alone.classes]
    no_unet = predict(alone, image)
    assert no_unet.outlined is None and "not available" in no_unet.polyp_note and not no_unet.unusual
    # calibration for another EfficientNet run, or a broken file: ignored, plain average of the two models
    for text in [json.dumps(calibration("another-run")), "{ broken json"]:
        files["calibration_file"].write_text(text)
        other = load_model(model_file, classes_file, **files)
        assert other.ood_threshold is None and other.temperatures == {"efficientnet": 1.0, "resnet50": 1.0}
        assert other.weights == {"efficientnet": 0.5, "resnet50": 0.5} and "not used" in other.notes[-1]
    # calibration fine, ResNet50 missing: only the EfficientNet temperature is used, no warning
    files["calibration_file"].write_text(json.dumps(calibration()))
    half = load_model(model_file, classes_file, **{**files, "resnet_file": missing["resnet_file"]})
    assert half.temperatures["efficientnet"] == 2.0 and half.ood_threshold is None and half.weights == {"efficientnet": 1.0}
    # a ResNet50 with other classes is refused
    (tmp / "resnet.json").write_text(json.dumps({"classes": CLASSES[:5], "run": "random-resnet"}))
    wrong = load_model(model_file, classes_file, **files)
    assert wrong.resnet is None and "classes differ" in " ".join(wrong.notes)
    (tmp / "resnet.json").write_text(json.dumps({"classes": CLASSES, "run": "random-resnet"}))
    print("version 2 inference: ensemble, calibration, outline and fallbacks OK")

    # 12. the page (only if Gradio is installed)
    try:
        import gradio  # noqa: F401
    except ImportError:
        print("Gradio not installed: page checks skipped")
        return
    import app
    app.LOADED = load_model(model_file, classes_file, **files)
    app.EXAMPLES_DIR, app.RESULTS_DIR = tmp / "examples", tmp / "results"
    app.EXAMPLES_DIR.mkdir()
    app.RESULTS_DIR.mkdir()
    assert app.example_images() == [], "no examples.csv: no gallery"
    image.save(app.EXAMPLES_DIR / "polyps_1.jpg")
    image.save(app.EXAMPLES_DIR / "not_listed.jpg")             # not in the list: never shown
    (app.EXAMPLES_DIR / "examples.csv").write_text("file,class,id\npolyps_1.jpg,polyps,hyperkvasir/x\nmissing.jpg,cecum,y\n")
    assert [Path(p).name for p in app.example_images()] == ["polyps_1.jpg"], "gallery: listed images only"
    assert app.limits_markdown() == app.LIMITS_TEXT + app.LIMITS_END, "no results yet: the current limits text"
    rows = [{"setting": "calibrated ensemble", "band": "all", "images": 9, "accuracy": .8, "mean_confidence": .8,
             "macro_f1": .7, "ece": .05, "flagged_unusual": .1},
            {"setting": "calibrated ensemble", "band": "0%-60%", "images": 0},
            {"setting": "calibrated ensemble", "band": "60%-80%", "images": 9, "accuracy": .8, "mean_confidence": .7},
            {"setting": "ensemble without temperatures", "band": "all", "images": 9, "accuracy": .8, "ece": .12}]
    import pandas as pd
    pd.DataFrame(rows).to_csv(app.RESULTS_DIR / "website_ensemble_test.csv", index=False)
    limits = app.limits_markdown()
    assert "Measured on the HyperKvasir test set (9 images" in limits and "0.120 without" in limits and "60%" in limits
    app.LOADED = alone                                           # no calibration: back to the current text
    assert app.limits_markdown() == app.LIMITS_TEXT + app.LIMITS_END
    app.LOADED = load_model(model_file, classes_file, **files)
    image.save(tmp / "upload.jpg")
    shown, overlay, top3, summary = app.classify(str(tmp / "upload.jpg"))
    assert shown is not None and "Unusual image" in summary and "Top-3" in top3
    assert "Please upload" in app.classify(None)[3]
    assert "Ensemble: 0.3 x EfficientNet-B0" in app.about_model_markdown()
    app.build_demo()
    print("page: gallery, limits, warnings and build OK")


def main() -> None:
    """Run every check; stop at the first failure with a clear message."""
    with tempfile.TemporaryDirectory() as tmp:
        model_file, classes_file = random_model_files(Path(tmp))
        none = Path(tmp) / "none"                                  # version 1 checks: no optional files
        loaded = load_model(model_file, classes_file, none / "r.pt", none / "u.pt", none / "c.json")
        image = sample_image()

        # 1. preprocessing: the same validation transform gives 3 x 224 x 224
        assert inference._TRANSFORM(image).shape == (3, 224, 224), "preprocessing shape"
        # 2. probabilities sum to 1
        result = predict(loaded, image)
        assert abs(sum(result.probabilities.values()) - 1) < 1e-4, "probabilities do not sum to 1"
        # 3. heatmap has the size of the shown image, values 0-1
        assert result.heatmap.shape == (result.display_image.size[1], result.display_image.size[0]), "heatmap size"
        assert result.overlay.size == result.display_image.size, "overlay size"
        assert 0 <= result.heatmap.min() and result.heatmap.max() <= 1, "heatmap range"
        # 4. low-confidence path: a random 6-class model is unsure, so the flag must be set
        print(f"top: {result.top_class} {result.top_probability:.2f}, low confidence: {result.low_confidence}")
        assert result.low_confidence == (result.top_probability < inference.LOW_CONFIDENCE), "low-confidence flag"
        # 5. missing model file -> FileNotFoundError (the app turns it into a friendly message)
        try:
            load_model(Path(tmp) / "missing.pt", Path(tmp) / "classes.json")
            raise AssertionError("missing model was not detected")
        except FileNotFoundError:
            pass
        # 6. non-endoscopy inputs are refused with a friendly reason
        for bad in [Image.new("RGB", (50, 50), "red"), Image.new("RGB", (400, 400), (90, 90, 90)),
                    image.convert("L").convert("RGB")]:
            try:
                check_endoscopy_like(bad)
                raise AssertionError("bad input was accepted")
            except InputProblem as problem:
                print("refused:", problem)
        check_endoscopy_like(image)             # the sample itself must pass
        # 7. percentages: one decimal, capped at 99.9%, tiny values as <0.1%
        cases = {0.87: "87.0%", 0.9986: "99.9%", 1.0: "99.9%", 0.0004: "<0.1%", 0.00051: "0.1%", 0.123: "12.3%"}
        for value, expected in cases.items():
            assert inference.format_percent(value) == expected, f"format_percent({value}) gave {inference.format_percent(value)}"
        check_version2(Path(tmp), model_file, classes_file, image)
    print("All smoke tests passed.")


if __name__ == "__main__":
    main()
