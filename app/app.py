# Gut Endoscopy Finder: Gradio website (Part C). Upload one endoscopy image, see the top-3 classes,
# a Grad-CAM heatmap and a plain-language sentence. CPU only. The models are loaded once at start.
# Version 2: ensemble of two models with calibrated confidence, an unusual-image warning, a polyp outline,
# and a gallery of test-split examples. Missing optional files fall back (see inference.py).
# Run locally:  python app/app.py            (public temporary link: python app/app.py --share)
# Research and teaching demo only. Not a medical device. Not for diagnosis or treatment.

from __future__ import annotations

import html
import inspect
import logging
import os
import sys
from pathlib import Path

import gradio as gr
import pandas as pd

from inference import (HERE, LOW_CONFIDENCE, ROOT, InputProblem, LoadedModel, check_endoscopy_like,
                       format_percent, load_model, nice_name, open_upload, predict, top_k)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("gut-endoscopy-finder")

DISCLAIMER = "Research and teaching demo only. Not a medical device. Not for diagnosis or treatment."
EXAMPLES_DIR = HERE / "examples"
RESULTS_DIR = ROOT / "results"
EXAMPLES_CREDIT = ("Example images from the HyperKvasir <strong>test split</strong> (never used for training or tuning). "
                   "Borgli H. et al., HyperKvasir, <em>Scientific Data</em> 7, 283 (2020). CC BY 4.0.")
UNUSUAL_TEXT = ("This image may not look like the HyperKvasir images the model learned from (for example, another "
                "camera, capsule endoscopy, or not an endoscopy image). The result may be meaningless.")
PLACEHOLDER = ('<div class="gef-card gef-placeholder">Upload an endoscopy image and press '
               '<span class="gef-key">Submit</span>. The result appears here.</div>')
TOP3_EMPTY = '<div class="gef-card gef-top3"><p class="gef-top3-title">Top-3 classes</p><p class="gef-small">No result yet.</p></div>'
CONFIDENCE_NOTE = "Confidence is how sure the model is, not how often it is right. A model can be sure and still wrong."
# Runs in the browser when the page opens: switch Gradio to its light theme (adds ?__theme=light once)
FORCE_LIGHT = """() => {
  const url = new URL(window.location.href);
  if (url.searchParams.get('__theme') !== 'light') {
    url.searchParams.set('__theme', 'light');
    window.location.replace(url.href);
  }
}"""

# Load the model ONCE when the app starts; if it fails, the app still opens and explains why
LOADED: LoadedModel | None = None
LOAD_ERROR = ""
try:
    LOADED = load_model()
    log.info("Model loaded: %d classes, %d parameters", len(LOADED.classes), LOADED.total_parameters)
except Exception as error:                      # missing or broken model file: log the real error
    log.exception("Could not load the model")
    LOAD_ERROR = ("The trained model is not available on this server yet (the model file is missing or "
                  "could not be read). Please try again later.")


# ---------- small HTML pieces ----------

def message(text: str, kind: str = "info") -> str:
    """A coloured message card. kind: 'info', 'warning' or 'error'."""
    titles = {"info": "Note", "warning": "Please check your image", "error": "Something went wrong"}
    return (f'<div class="gef-card gef-message gef-message-{kind}" role="status">'
            f'<p class="gef-message-title">{titles[kind]}</p><p>{html.escape(text)}</p></div>')


def result_card(top_class: str, top_probability: float, low_confidence: bool, unusual: bool = False,
                polyp_note: str = "") -> str:
    """The plain-language sentence, a coloured confidence bar, and the warnings and outline note if needed."""
    percent = html.escape(format_percent(top_probability))   # "<0.1%" must be escaped in HTML
    level = "low" if low_confidence else "high"
    warning = ""
    if unusual:
        warning += f'<div class="gef-warning" role="alert"><strong>Unusual image.</strong> {html.escape(UNUSUAL_TEXT)}</div>'
    if low_confidence:
        warning += ('<div class="gef-warning" role="alert"><strong>Low confidence, the model is unsure.</strong> '
                    f'The top probability is below {round(100 * LOW_CONFIDENCE)}%. Treat this result with extra '
                    'caution.</div>')
    if polyp_note:
        warning += f'<p class="gef-small">{html.escape(polyp_note)}</p>'
    return (f'<div class="gef-card gef-result">'
            f'<p class="gef-sentence">The model thinks this looks most like: '
            f'<strong>{html.escape(nice_name(top_class))}</strong> ({percent})</p>'
            f'<div class="gef-conf" aria-label="Confidence {percent}">'
            f'<div class="gef-conf-fill gef-conf-{level}" style="width:{100 * top_probability:.1f}%"></div></div>'
            f'<p class="gef-conf-label">Confidence of the top class: {percent}</p>'
            f'<p class="gef-small">{CONFIDENCE_NOTE}</p>{warning}</div>')


def top3_card(probabilities: dict[str, float]) -> str:
    """Top-3 classes, each with a one-decimal percentage and a thin bar."""
    rows = "".join(
        f'<li><div class="gef-top3-row"><span>{html.escape(nice_name(c))}</span>'
        f'<span class="gef-top3-pct">{html.escape(format_percent(p))}</span></div>'
        f'<div class="gef-top3-bar"><div style="width:{100 * p:.1f}%"></div></div></li>'
        for c, p in top_k(probabilities))
    return f'<div class="gef-card gef-top3"><p class="gef-top3-title">Top-3 classes</p><ol>{rows}</ol></div>'


# ---------- what the buttons do ----------

def classify(path: str | None):
    """Submit button: returns (shown image, Grad-CAM overlay, top-3 HTML, result HTML). Never raises."""
    empty = (None, None, TOP3_EMPTY)
    if LOADED is None:
        return (*empty, message(LOAD_ERROR, "error"))
    try:
        image = open_upload(path)               # unreadable or missing file -> InputProblem
        check_endoscopy_like(image)             # too small, one colour, grey-scale -> InputProblem
        result = predict(LOADED, image)
        shown = result.outlined if result.outlined is not None else result.display_image   # with polyp outline
        return (shown, result.overlay, top3_card(result.probabilities),
                result_card(result.top_class, result.top_probability, result.low_confidence, result.unusual,
                            result.polyp_note))
    except InputProblem as problem:             # a problem with the image: explain it
        return (*empty, message(str(problem), "warning"))
    except Exception:                           # anything else: log it, show a friendly message
        log.exception("Prediction failed for %s", path)
        return (*empty, message("The image could not be analysed. Please try another image.", "error"))


def clear():
    """Clear button: empty the upload and every result."""
    return None, None, None, TOP3_EMPTY, PLACEHOLDER


# ---------- tab texts ----------

def metrics_markdown() -> str:
    """Test-set metrics of the website's model, read from results/ if the file is there."""
    files = sorted(p for p in RESULTS_DIR.glob("hyperkvasir_efficientnet*_test_summary.csv") if "masked" not in p.name)
    if not files:
        return "_Test-set metrics are not available here yet (no results file found)._"
    try:
        row = pd.read_csv(files[-1]).iloc[0]
        return ("| Test images | Accuracy | Macro-F1 | MCC | Macro ROC-AUC |\n|---|---|---|---|---|\n"
                f"| {int(row['test_images'])} | {row['accuracy']:.3f} | {row['macro_f1']:.3f} | "
                f"{row['mcc']:.3f} | {row['macro_roc_auc']:.3f} |\n\n"
                f"_Source: `{files[-1].name}`. The test set was used once, after training._")
    except Exception:
        log.exception("Could not read %s", files[-1])
        return "_The test-set metrics file could not be read._"


def setup_markdown() -> str:
    """How the loaded models are combined, in words (also says what is missing)."""
    if LOADED is None:
        return ""
    lines = ["- Each model sees the image twice, as it is and mirrored left-right; the two answers are averaged."]
    if LOADED.resnet is not None:
        weights = LOADED.weights
        lines.append(f"- Ensemble: {weights['efficientnet']:g} x EfficientNet-B0 + {weights['resnet50']:g} x ResNet50.")
    temperatures = {k: v for k, v in LOADED.temperatures.items() if k in LOADED.weights}
    if any(t != 1.0 for t in temperatures.values()):
        lines.append("- Confidence calibrated on validation images (temperature " +
                     ", ".join(f"{k} {v:g}" for k, v in temperatures.items()) + ").")
    if LOADED.ood_threshold is not None:
        lines.append(f"- Unusual-image warning when the top probability is below {LOADED.ood_threshold:.1%}.")
    if LOADED.unet is not None:
        lines.append("- When the top class is polyps, a U-Net (ResNet34 encoder) draws the polyp outline.")
    lines += [f"- _{note}_" for note in LOADED.notes]
    return "\n".join(lines)


def about_model_markdown() -> str:
    """Classes, parameter count (computed from the loaded model), data, training setup, metrics."""
    if LOADED is None:
        model_part = f"_{LOAD_ERROR}_"
    else:
        classes = "\n".join(f"- {nice_name(c)}" for c in LOADED.classes)
        run = LOADED.info.get("run", "not recorded")
        epoch = LOADED.info.get("best_epoch", "not recorded")
        model_part = (f"**Classes ({len(LOADED.classes)}):**\n{classes}\n\n"
                      f"**Parameters:** {LOADED.total_parameters:,} (EfficientNet-B0, counted from the loaded model)\n\n"
                      f"**Training run:** `{run}`, best epoch {epoch}\n\n**How the answer is made:**\n{setup_markdown()}")
    name = ("EfficientNet-B0 and ResNet50" if LOADED is not None and LOADED.resnet is not None else "EfficientNet-B0")
    return f"""
### Model
{name}, pretrained on ImageNet and fine-tuned on HyperKvasir images. The heatmap comes from the EfficientNet-B0.

{model_part}

### Data
- **HyperKvasir** (labelled images, CC BY 4.0): 6 classes chosen for this project. Ulcerative colitis grades
  and esophagitis grades are merged, so the model does not grade disease.
- **Kvasir-Capsule** was used in the project for a second model and for cross-dataset tests; this website uses
  the HyperKvasir model only.
- One fixed 70 / 15 / 15 train / validation / test split, with near-duplicate images kept in one split.

### Training setup
- Images resized to 224 x 224 pixels and normalised with ImageNet statistics (the website does exactly the same).
- Light augmentation for training only: flips, rotation up to 10 degrees, small colour changes.
- Class-weighted cross-entropy loss, Adam optimiser; the epoch with the best validation macro-F1 is kept.

### Test-set results
{metrics_markdown()}

### Heatmap
Grad-CAM shows which regions raised the score of the predicted class. It explains the model, not the disease.
"""


LIMITS_TEXT = """
### Known limits
- **Small datasets.** Some classes have only a few hundred training images.
- **Two public datasets only.** The model learned from HyperKvasir images (one hospital in Norway); it was
  not tested on images from other hospitals, endoscopes or video processors, where it may do much worse.
- **It can be wrong**, also when it looks confident. A high probability is not a guarantee.
- **Confidence is not accuracy.** The percentage says how sure the model is, not how often it is right.
  A model can be sure and still wrong.
- **Shortcut risk.** Many lower-GI images in HyperKvasir have a green position box and text in a corner.
  The model may partly use such marks instead of the tissue. Check the heatmap: brightness on the corner box
  is a warning sign.
- **Only the classes it knows.** Any image is forced into one of its classes, even if it shows something else.
- **Simple input checks.** The size, colour and contrast checks catch obvious non-endoscopy pictures, not all.
"""
LIMITS_END = "\n**Research and teaching demo only. Not a medical device. Not for diagnosis or treatment.**\n"


def measured_markdown() -> str:
    """Measured numbers of the website setup (notebook 06), or "" until they exist (then the text stays as before)."""
    test_file = RESULTS_DIR / "website_ensemble_test.csv"
    if LOADED is None or LOADED.ood_threshold is None or not test_file.exists():
        return ""
    try:
        table = pd.read_csv(test_file)
        calibrated = table[table["setting"] == "calibrated ensemble"]
        plain = table[(table["setting"] == "ensemble without temperatures") & (table["band"] == "all")].iloc[0]
        total = calibrated[calibrated["band"] == "all"].iloc[0]
        bands = "".join(f"| {r.band} | {int(r.images)} | " + ("-" if pd.isna(r.accuracy) else f"{r.accuracy:.1%}") + " |\n"
                        for r in calibrated[calibrated["band"] != "all"].itertuples())
        ood = LOADED.calibration["ood"]
        return f"""
### Measured on the HyperKvasir test set ({int(total.images)} images, used once)
- Accuracy {total.accuracy:.1%}, macro-F1 {total.macro_f1:.3f}.
- Calibration error (ECE, 0 = confidence matches accuracy): {plain.ece:.3f} without temperature scaling,
  {total.ece:.3f} with it.
- How often the model is right, by its confidence:

| Confidence | Test images | Right |
|---|---|---|
{bands}
- The unusual-image warning (fitted on validation images) flagged {ood['flagged_kvasir_capsule_val']:.0%} of
  Kvasir-Capsule images and {ood['flagged_noise']:.0%} of random-noise images, but also
  {ood['flagged_hyperkvasir_val']:.0%} of normal HyperKvasir validation images and {total.flagged_unusual:.0%} of the
  test images. It is a rough check: it misses some unusual images and warns on some normal ones.
"""
    except Exception:
        log.exception("Could not read the measured website numbers")
        return ""


def limits_markdown() -> str:
    return LIMITS_TEXT + measured_markdown() + LIMITS_END


def example_images() -> list[str]:
    """The gallery: only the images listed in examples/examples.csv (written by src/select_examples.py from
    the test split). No list, or no images: no gallery."""
    manifest = EXAMPLES_DIR / "examples.csv"
    if not manifest.exists():
        return []
    try:
        files = pd.read_csv(manifest)["file"]
    except Exception:
        log.exception("Could not read %s", manifest)
        return []
    return [str(EXAMPLES_DIR / f) for f in files if (EXAMPLES_DIR / f).exists()]

ABOUT_PROJECT = """
### About the project
A university machine-learning project on gastrointestinal endoscopy images:
- **Part A:** classify findings (SVM baseline, EfficientNet-B0).
- **Part B:** segment polyps (U-Net models).
- **Cross-dataset tests:** train on one dataset, test on another, and report the drops honestly.
- **Part C:** this website.

**Author:** Your name

Datasets: HyperKvasir (CC BY 4.0) and Kvasir-Capsule / KvasirCapsule-SEG (research and education use).
The data is not included in this website.
"""


# ---------- the page ----------

def build_demo() -> tuple[gr.Blocks, dict]:
    """Build the page. Returns the Blocks and the theme/css settings (passed where this Gradio version wants them)."""
    theme = gr.themes.Soft(primary_hue="teal", secondary_hue="blue", neutral_hue="slate", radius_size="lg",
                           font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"])
    # Always light: give every dark-mode colour the same value as its light-mode colour,
    # so the page looks the same even if the browser asks for dark mode
    for name in dir(theme):
        if name.endswith("_dark") and hasattr(theme, name.removesuffix("_dark")):
            setattr(theme, name, getattr(theme, name.removesuffix("_dark")))
    style = {"theme": theme, "css": (HERE / "style.css").read_text(encoding="utf-8"), "js": FORCE_LIGHT}
    # Gradio 4-5 take theme and css in gr.Blocks(); Gradio 6 takes them in launch()
    in_blocks = {k: v for k, v in style.items() if k in inspect.signature(gr.Blocks.__init__).parameters}
    with gr.Blocks(title="Gut Endoscopy Finder", analytics_enabled=False, **in_blocks) as demo:
        gr.HTML(f'<div class="gef-banner" role="note">{DISCLAIMER}</div>'
                '<header class="gef-header"><h1>Gut Endoscopy Finder</h1>'
                '<p>Upload an endoscopy image to see what a trained model thinks it shows, and where it looked.</p>'
                '</header>')
        with gr.Tabs():
            with gr.Tab("Classify"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1, elem_classes="gef-panel"):
                        upload = gr.Image(type="filepath", label="Endoscopy image", sources=["upload", "clipboard"],
                                          height=320)
                        with gr.Row():
                            clear_button = gr.Button("Clear", variant="secondary")
                            submit_button = gr.Button("Submit", variant="primary")
                        examples = example_images()
                        if examples:            # hidden when there are no test-split examples
                            gr.Examples([[p] for p in examples], inputs=[upload], label="Example images",
                                        examples_per_page=12)
                            gr.HTML(f'<p class="gef-caption">{EXAMPLES_CREDIT}</p>')
                    with gr.Column(scale=2, elem_classes="gef-panel"):
                        summary = gr.HTML(PLACEHOLDER)
                        labels = gr.HTML(TOP3_EMPTY)    # top-3 classes with one-decimal percentages
                        with gr.Row():
                            shown = gr.Image(label="Your image", interactive=False, height=300)
                            overlay = gr.Image(label="Grad-CAM heatmap", interactive=False, height=300)
                        gr.HTML('<p class="gef-caption">Bright areas influenced the prediction most. '
                                'For polyps, a green line may show the outline found by the segmentation model.</p>')
            with gr.Tab("About the model"):
                gr.Markdown(about_model_markdown(), elem_classes="gef-text")
            with gr.Tab("Known limits"):
                gr.Markdown(limits_markdown(), elem_classes="gef-text")
            with gr.Tab("About the project"):
                gr.Markdown(ABOUT_PROJECT, elem_classes="gef-text")
        gr.HTML(f'<div class="gef-footer" role="contentinfo">{DISCLAIMER}</div>')   # our own footer

        submit_button.click(classify, inputs=upload, outputs=[shown, overlay, labels, summary])
        clear_button.click(clear, outputs=[upload, shown, overlay, labels, summary])
    in_launch = {k: v for k, v in style.items() if k not in in_blocks}
    return demo, in_launch


if __name__ == "__main__":
    demo, launch_style = build_demo()
    # footer_links=[]: no "Use via API", "Built with Gradio" or "Settings" links (Gradio 6; older versions: show_api)
    extra = {"footer_links": []} if "footer_links" in inspect.signature(gr.Blocks.launch).parameters \
        else {"show_api": False}
    # Share mode (python app/app.py --share, or GEF_SHARE=1): Gradio makes a free temporary public link
    share = "--share" in sys.argv or os.environ.get("GEF_SHARE") == "1"
    link_file = ROOT / "share_link.txt"
    if share:
        link_file.unlink(missing_ok=True)       # never leave an old, dead link behind
    demo.queue(max_size=20).launch(**launch_style, **extra, share=share, prevent_thread_lock=True)
    if share and demo.share_url:
        link_file.write_text(demo.share_url + "\n", encoding="utf-8")
        log.info("PUBLIC LINK: %s (also saved in %s)", demo.share_url, link_file.name)
    elif share:
        log.error("The public link could not be created (see the Gradio message above). "
                  "The website runs locally only.")
    demo.block_thread()                         # keep the server running until stopped
