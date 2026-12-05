# Smoke tests for the website's inference code (no Gradio needed, no real weights needed).
# Uses a RANDOMLY initialised model written to a temporary folder: only for testing, never shipped.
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
from models_cls import build_efficientnet       # noqa: E402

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


def main() -> None:
    """Run every check; stop at the first failure with a clear message."""
    with tempfile.TemporaryDirectory() as tmp:
        loaded = load_model(*random_model_files(Path(tmp)))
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
    print("All smoke tests passed.")


if __name__ == "__main__":
    main()
