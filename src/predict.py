# Load any trained Part A model and get class probabilities for a set of images.
# Shared by evaluate.py (own test set) and cross_dataset.py (the other dataset), so both use the same code.
# Research project only, not a diagnostic tool.

from pathlib import Path
import joblib
import torch
from torch.utils.data import DataLoader
from data import WORKERS, suffix
from models_cls import CNN_MODELS, build_classifier, count_parameters

ALL_MODELS = ["svm", "cnnsvm"] + CNN_MODELS


def file_name(dataset, model, run, mask_overlay=False):
    """The name all files of one trained model start with, e.g. hyperkvasir_svm or kvasir_capsule_<run>.
    The SVM's run is 'svm' unless another is given (svm_owndecision: the re-run scored by the SVM's own decision)."""
    if model == "svm":
        run = run or "svm"
    return f"{dataset}_{run}{suffix(mask_overlay)}"


def load_classifier(dataset, model, run, checkpoints, mask_overlay=False, device="cpu"):
    """Returns (name, classes, predict, params). predict(images) gives (probabilities, predicted class numbers):
    one row of class probabilities per image, and the class the model chooses.
    CNNs choose the class with the highest probability. SVMs choose with their own decision (the one C was
    tuned on); their probabilities come from an extra fit (Platt scaling) and are used only for ROC-AUC,
    because on small data the two can disagree.
    images: a Dataset with .rows (file paths) and .mask_overlay, giving (image tensor, label) pairs."""
    name = file_name(dataset, model, run, mask_overlay)
    checkpoints = Path(checkpoints)
    if model in CNN_MODELS:
        saved = torch.load(checkpoints / f"{name}_best.pt", map_location=device)
        arch = saved.get("arch", "efficientnet")               # runs from before ResNet50 / small CNN: EfficientNet
        if arch != model:
            raise ValueError(f"{name} is a {arch} model, not {model}")
        net = build_classifier(arch, len(saved["classes"]), saved["dropout"], pretrained=False)
        net.load_state_dict(saved["model"])
        net.to(device).eval()

        def predict(images):
            loader = DataLoader(images, batch_size=64, num_workers=WORKERS)
            with torch.no_grad():
                probs = torch.cat([torch.softmax(net(x.to(device)), dim=1).cpu() for x, _ in loader]).numpy()
            return probs, probs.argmax(axis=1)                 # chosen class = highest probability

        total, trainable = count_parameters(net)
        params = {"total_parameters": total, "trainable_parameters": trainable,
                  "note": f"{arch}, best epoch {saved['epoch']}"}
        return name, saved["classes"], predict, params

    saved = joblib.load(checkpoints / f"{name}.joblib")        # svm and cnnsvm: a scikit-learn pipeline
    svc = saved["model"][-1]                                   # the SVM inside the pipeline
    svm_total = svc.support_vectors_.size + svc.dual_coef_.size + svc.intercept_.size
    svm_learned = svc.dual_coef_.size + svc.intercept_.size
    if model == "svm":
        from svm_baseline import features_of                   # needs scikit-image (HOG)

        def predict(images):
            features = features_of(images)
            return saved["model"].predict_proba(features), saved["model"].predict(features)

        params = {"total_parameters": svm_total, "trainable_parameters": svm_learned,
                  "note": "SVM: stored support vectors + learned coefficients"}
    else:
        from cnn_svm import cnn_features, feature_extractor
        extractor = feature_extractor(device)                  # the same frozen ImageNet CNN as in training

        def predict(images):
            features = cnn_features(images, extractor, device)
            return saved["model"].predict_proba(features), saved["model"].predict(features)

        cnn = count_parameters(extractor)[0]
        params = {"total_parameters": cnn + svm_total, "trainable_parameters": svm_learned,
                  "note": f"CNN-SVM: frozen EfficientNet-B0 ({cnn} parameters, not trained) + SVM"}
    return name, saved["classes"], predict, params
