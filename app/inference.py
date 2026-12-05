# Model loading, input checks, prediction and Grad-CAM for the website. No Gradio here,
# so the smoke tests can run without it. CPU only.
# Research and teaching demo only. Not a medical device. Not for diagnosis or treatment.

from __future__ import annotations

import json
import logging
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from matplotlib import colormaps                # colour map for the heatmap
from PIL import Image, UnidentifiedImageError

# Find the project code: src/ next to this file (Space layout) or one folder up (this repository)
HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "src").is_dir() else HERE.parent
sys.path.insert(0, str(ROOT / "src"))
from data import make_transform                 # noqa: E402  the SAME preprocessing as validation
from gradcam import gradcam_heatmap             # noqa: E402  the SAME Grad-CAM as the report figures
from models_cls import build_efficientnet, count_parameters   # noqa: E402

MODEL_FILE = ROOT / "models" / "hyperkvasir_efficientnet_b0.pt"
CLASSES_FILE = ROOT / "models" / "classes.json"
LOW_CONFIDENCE = 0.60                           # below this top probability: show the "unsure" warning
MIN_SIDE = 100                                  # smaller images (in pixels) are rejected
MIN_CONTRAST = 8.0                              # pixel standard deviation below this = almost one colour
MIN_COLOUR = 6.0                                # mean channel difference below this = grey-scale picture
DISPLAY_SIDE = 512                              # images are shown at most this big (faster, enough for a screen)

log = logging.getLogger("gut-endoscopy-finder")
_LOCK = threading.Lock()                        # one request at a time uses the model (Grad-CAM changes its state)
_TRANSFORM = make_transform(train=False)        # resize 224 + ImageNet normalisation


class InputProblem(Exception):
    """A problem with the user's image that we explain in plain words (not a crash)."""


@dataclass
class LoadedModel:
    """The model and what the website shows about it."""
    model: torch.nn.Module
    classes: list[str]
    info: dict
    total_parameters: int


@dataclass
class Result:
    """Everything one prediction gives the interface."""
    probabilities: dict[str, float]             # class -> probability, all classes
    top_class: str
    top_probability: float
    low_confidence: bool
    display_image: Image.Image                  # the upload, resized for the screen
    overlay: Image.Image                        # Grad-CAM heatmap on top of display_image
    heatmap: np.ndarray                         # values 0-1, same height x width as display_image


def load_model(model_file: Path = MODEL_FILE, classes_file: Path = CLASSES_FILE) -> LoadedModel:
    """Load the classes and the trained weights once, on the CPU. Raises FileNotFoundError if missing."""
    for path in (model_file, classes_file):
        if not path.exists():
            raise FileNotFoundError(f"{path.name} not found in {path.parent}")
    info = json.loads(classes_file.read_text(encoding="utf-8"))
    classes = list(info["classes"])
    model = build_efficientnet(len(classes), pretrained=False)
    model.load_state_dict(torch.load(model_file, map_location="cpu", weights_only=True))
    model.eval()                                # evaluation mode: dropout off, batch norm fixed
    total, _ = count_parameters(model)
    return LoadedModel(model, classes, info, total)


def open_upload(path: str | None) -> Image.Image:
    """Open the uploaded file as an RGB image, or raise InputProblem with a friendly reason."""
    if not path:
        raise InputProblem("Please upload an image first.")
    try:
        with Image.open(path) as image:
            image.load()
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as error:
        log.warning("Unreadable upload %s: %s", path, error)
        raise InputProblem("This file could not be read as an image. Please upload a JPG or PNG photo.") from None


def check_endoscopy_like(image: Image.Image) -> None:
    """Simple checks that the picture could be an endoscopy image. These are rough rules, not a detector."""
    width, height = image.size
    if min(width, height) < MIN_SIDE:
        raise InputProblem(f"The image is very small ({width} x {height} pixels). "
                           f"Please upload an endoscopy image at least {MIN_SIDE} pixels on each side.")
    pixels = np.asarray(image.resize((128, 128)), dtype=np.float32)
    if pixels.std() < MIN_CONTRAST:
        raise InputProblem("The image is almost one single colour, so it does not look like an endoscopy image.")
    colour = np.abs(pixels - pixels.mean(axis=2, keepdims=True)).mean()   # how far channels are from grey
    if colour < MIN_COLOUR:
        raise InputProblem("The image looks black-and-white. The model expects a colour endoscopy image.")


def make_overlay(image: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Colour the heatmap (inferno colour map) and blend it over the image."""
    coloured = (colormaps["inferno"](heatmap)[..., :3] * 255).astype(np.uint8)
    return Image.blend(image, Image.fromarray(coloured), alpha)


def predict(loaded: LoadedModel, image: Image.Image) -> Result:
    """Class probabilities and a Grad-CAM overlay for one RGB image."""
    tensor = _TRANSFORM(image)                  # 3 x 224 x 224, exactly as for validation images
    with _LOCK:
        with torch.inference_mode():
            probs = torch.softmax(loaded.model(tensor[None]), dim=1)[0]
        top = int(probs.argmax())
        heatmap_224 = gradcam_heatmap(loaded.model, tensor, top)   # explains the top class
    display = image.copy()
    display.thumbnail((DISPLAY_SIDE, DISPLAY_SIDE))                # keep the shape, at most 512 px
    heatmap = np.asarray(Image.fromarray((heatmap_224 * 255).astype(np.uint8)).resize(display.size, Image.BILINEAR),
                         dtype=np.float32) / 255
    probabilities = {c: float(p) for c, p in zip(loaded.classes, probs)}
    top_probability = float(probs[top])
    return Result(probabilities, loaded.classes[top], top_probability, top_probability < LOW_CONFIDENCE,
                  display, make_overlay(display, heatmap), heatmap)


def format_percent(probability: float) -> str:
    """Probability -> text with one decimal, never '100.0%' (capped at 99.9%) and tiny values as '<0.1%'."""
    percent = round(100 * probability, 1)
    if percent < 0.1:
        return "<0.1%"
    return f"{min(percent, 99.9):.1f}%"


def top_k(probabilities: dict[str, float], k: int = 3) -> list[tuple[str, float]]:
    """The k most likely classes with their probabilities, highest first."""
    return sorted(probabilities.items(), key=lambda item: item[1], reverse=True)[:k]


def nice_name(name: str) -> str:
    """Class folder name -> readable words, e.g. 'z-line' stays, 'ulcerative-colitis' -> 'ulcerative colitis'."""
    return name if name == "z-line" else name.replace("-", " ")
