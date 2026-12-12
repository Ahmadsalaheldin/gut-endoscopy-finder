# Model loading, input checks, prediction and Grad-CAM for the website. No Gradio here,
# so the smoke tests can run without it. CPU only.
# Version 2: an ensemble of EfficientNet-B0 and ResNet50, temperature-scaled confidence, flip test-time
# averaging, an "unusual image" warning, and a polyp outline from the U-Net ResNet34. Every extra file is
# optional: if one is missing or does not match, the website falls back and says so in "About the model".
# Research and teaching demo only. Not a medical device. Not for diagnosis or treatment.

from __future__ import annotations

import json
import logging
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from matplotlib import colormaps                # colour map for the heatmap
from PIL import Image, ImageFilter, UnidentifiedImageError
from torchvision.transforms import functional as TF

# Find the project code: src/ next to this file (Space layout) or one folder up (this repository)
HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "src").is_dir() else HERE.parent
sys.path.insert(0, str(ROOT / "src"))
from calibrate_website import combine, model_logits   # noqa: E402  the SAME maths as the calibration notebook
from data import MEAN, STD, make_transform      # noqa: E402  the SAME preprocessing as validation
from gradcam import gradcam_heatmap             # noqa: E402  the SAME Grad-CAM as the report figures
from models_cls import build_classifier, build_efficientnet, count_parameters   # noqa: E402

MODELS = ROOT / "models"
MODEL_FILE = MODELS / "hyperkvasir_efficientnet_b0.pt"         # required
CLASSES_FILE = MODELS / "classes.json"                         # required
RESNET_FILE = MODELS / "hyperkvasir_resnet50.pt"               # optional: second ensemble model (+ .json)
UNET_FILE = MODELS / "polyp_unet_resnet34.pt"                  # optional: polyp outline
CALIBRATION_FILE = MODELS / "website_calibration.json"         # optional: temperatures, weights, threshold
SEG_SIZE = 256                                  # the U-Net was trained on 256 x 256 images
MASK_THRESHOLD = 0.5                            # pixels with polyp probability >= 0.5 are inside the outline
OUTLINE_COLOUR = (0, 255, 140)                  # bright green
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
    """The models and what the website shows about them. Only the EfficientNet-B0 is required."""
    model: torch.nn.Module                      # EfficientNet-B0 (also used for Grad-CAM)
    classes: list[str]
    info: dict
    total_parameters: int                       # of the EfficientNet-B0
    resnet: torch.nn.Module | None = None       # ResNet50: the second ensemble model
    unet: torch.nn.Module | None = None         # U-Net ResNet34: polyp outline
    temperatures: dict = field(default_factory=lambda: {"efficientnet": 1.0, "resnet50": 1.0})
    weights: dict = field(default_factory=lambda: {"efficientnet": 1.0})
    ood_threshold: float | None = None          # top probability below this = "unusual image"
    calibration: dict | None = None             # website_calibration.json, if it was used
    notes: list[str] = field(default_factory=list)   # what is missing, and what the website does instead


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
    unusual: bool = False                       # top probability below the unusual-image threshold
    outlined: Image.Image | None = None         # display_image with the polyp outline (top class "polyps")
    polyp_note: str = ""                        # what happened with the outline, in words


def load_model(model_file: Path = MODEL_FILE, classes_file: Path = CLASSES_FILE, resnet_file: Path = RESNET_FILE,
               unet_file: Path = UNET_FILE, calibration_file: Path = CALIBRATION_FILE) -> LoadedModel:
    """Load everything once, on the CPU. The EfficientNet-B0 and classes.json are required (FileNotFoundError
    if missing); the ResNet50, the U-Net and the calibration are optional: each falls back with a note."""
    for path in (model_file, classes_file):
        if not path.exists():
            raise FileNotFoundError(f"{path.name} not found in {path.parent}")
    info = json.loads(classes_file.read_text(encoding="utf-8"))
    classes = list(info["classes"])
    model = build_efficientnet(len(classes), pretrained=False)
    model.load_state_dict(torch.load(model_file, map_location="cpu", weights_only=True))
    model.eval()                                # evaluation mode: dropout off, batch norm fixed
    total, _ = count_parameters(model)
    loaded = LoadedModel(model, classes, info, total)
    loaded.resnet, resnet_run = _load_resnet(resnet_file, classes, loaded.notes)
    loaded.unet = _load_unet(unet_file, loaded.notes)
    _use_calibration(loaded, calibration_file, resnet_run)
    for note in loaded.notes:
        log.warning(note)
    return loaded


def _load_resnet(path: Path, classes: list[str], notes: list[str]):
    """The ResNet50 and its run name, or (None, None) with a note."""
    if not path.exists():
        notes.append("ResNet50 file not found: the EfficientNet-B0 works alone (no ensemble).")
        return None, None
    try:
        info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if list(info["classes"]) != classes:
            raise ValueError("its classes differ from classes.json")
        resnet = build_classifier("resnet50", len(classes), pretrained=False)
        resnet.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return resnet.eval(), info.get("run")
    except Exception as error:
        notes.append(f"ResNet50 could not be used ({error}): the EfficientNet-B0 works alone (no ensemble).")
        return None, None


def _load_unet(path: Path, notes: list[str]):
    """The U-Net ResNet34 for the polyp outline, or None with a note."""
    if not path.exists():
        notes.append("U-Net file not found: no polyp outline.")
        return None
    try:
        from models_seg import build_seg_model                 # needs segmentation_models_pytorch
        unet = build_seg_model("unet_resnet34", pretrained=False)
        unet.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return unet.eval()
    except Exception as error:
        notes.append(f"U-Net could not be used ({error}): no polyp outline.")
        return None


def _use_calibration(loaded: LoadedModel, path: Path, resnet_run: str | None) -> None:
    """Use website_calibration.json only for the exact models it was fitted on (same classes, same runs).
    Without it: temperature 1, equal weights, no unusual-image warning."""
    if loaded.resnet is not None:
        loaded.weights = {"efficientnet": 0.5, "resnet50": 0.5}   # default: plain average
    if not path.exists():
        loaded.notes.append("Calibration file not found: confidence is not temperature-scaled and there is "
                            "no unusual-image warning.")
        return
    try:
        calibration = json.loads(path.read_text(encoding="utf-8"))
        fitted = calibration["models"]
        if calibration["classes"] != loaded.classes or fitted["efficientnet"]["run"] != loaded.info.get("run"):
            raise ValueError("it was fitted for another EfficientNet-B0 or other classes")
        loaded.temperatures["efficientnet"] = float(fitted["efficientnet"]["temperature"])
        if loaded.resnet is None:               # fitted for the pair: only the EfficientNet temperature still fits
            loaded.notes.append("Calibration: only the EfficientNet-B0 temperature is used (it was fitted for the "
                                "ensemble), so there is no unusual-image warning.")
        elif fitted["resnet50"]["run"] != resnet_run:
            raise ValueError("it was fitted for another ResNet50")
        else:
            loaded.temperatures["resnet50"] = float(fitted["resnet50"]["temperature"])
            loaded.weights = {k: float(v) for k, v in calibration["ensemble_weights"].items()}
            loaded.ood_threshold = float(calibration["ood"]["threshold"])
        loaded.calibration = calibration
    except Exception as error:
        loaded.temperatures = {"efficientnet": 1.0, "resnet50": 1.0}
        loaded.notes.append(f"Calibration file not used ({error}): confidence is not temperature-scaled and "
                            "there is no unusual-image warning.")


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


def polyp_mask(unet: torch.nn.Module, image: Image.Image) -> np.ndarray:
    """U-Net polyp mask (256 x 256, True = polyp), preprocessed exactly as in Part B (src/data_seg.py)."""
    x = TF.normalize(TF.to_tensor(image.resize((SEG_SIZE, SEG_SIZE), Image.BILINEAR)), MEAN, STD)
    with torch.inference_mode():
        probability = torch.sigmoid(unet(x[None]))[0, 0].numpy()
    return probability >= MASK_THRESHOLD


def draw_outline(image: Image.Image, mask: np.ndarray, width: int = 3) -> Image.Image:
    """Draw the edge of the mask on the image: the mask minus the mask shrunk by 'width' pixels."""
    full = Image.fromarray(mask.astype(np.uint8) * 255).resize(image.size, Image.NEAREST)
    inner = full.filter(ImageFilter.MinFilter(2 * width + 1))  # shrink the mask
    edge = np.asarray(full) > np.asarray(inner)
    pixels = np.asarray(image).copy()
    pixels[edge] = OUTLINE_COLOUR
    return Image.fromarray(pixels)


def predict(loaded: LoadedModel, image: Image.Image) -> Result:
    """Ensemble probabilities, a Grad-CAM overlay and (for "polyps") a polyp outline for one RGB image."""
    tensor = _TRANSFORM(image)                  # 3 x 224 x 224, exactly as for validation images
    members = [("efficientnet", loaded.model)] + ([("resnet50", loaded.resnet)] if loaded.resnet is not None else [])
    with _LOCK:
        with torch.inference_mode():            # each model: average of the image and its mirror (flip TTA)
            logits = [model_logits(model, tensor[None]).numpy() for _, model in members]
        probs = combine(logits, [loaded.temperatures[name] for name, _ in members],
                        [loaded.weights[name] for name, _ in members])[0]
        top = int(probs.argmax())
        heatmap_224 = gradcam_heatmap(loaded.model, tensor, top)   # EfficientNet-B0's view of the top class
        mask = polyp_mask(loaded.unet, image) if loaded.classes[top] == "polyps" and loaded.unet is not None else None
    display = image.copy()
    display.thumbnail((DISPLAY_SIDE, DISPLAY_SIDE))                # keep the shape, at most 512 px
    heatmap = np.asarray(Image.fromarray((heatmap_224 * 255).astype(np.uint8)).resize(display.size, Image.BILINEAR),
                         dtype=np.float32) / 255
    probabilities = {c: float(p) for c, p in zip(loaded.classes, probs)}
    top_probability = float(probs[top])
    unusual = loaded.ood_threshold is not None and top_probability < loaded.ood_threshold
    outlined, polyp_note = None, ""
    if loaded.classes[top] == "polyps":
        if mask is None:
            polyp_note = "No polyp outline: the segmentation model is not available."
        elif not mask.any():
            polyp_note = "The segmentation model found no polyp area (probability 0.5 or more)."
        else:
            outlined = draw_outline(display, mask)
            polyp_note = (f"Green line: polyp outline from the U-Net segmentation model (probability 0.5 or more), "
                          f"{mask.mean():.0%} of the image.")
    return Result(probabilities, loaded.classes[top], top_probability, top_probability < LOW_CONFIDENCE,
                  display, make_overlay(display, heatmap), heatmap, unusual, outlined, polyp_note)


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
