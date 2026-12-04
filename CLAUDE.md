# Gut Endoscopy Finder

University ML project, shown to a doctor. Goal: classify gastrointestinal findings (Part A), segment polyps (Part B), test both across datasets, and ship a public website (Part C).

## Rules for working on this project
- The student must be able to explain every line in a presentation. Keep code short, simple, and commented. No clever tricks.
- One small step at a time. After each step, show the result and wait.
- Never fake or round up results. Report real numbers, including failures.
- Research project only, not a diagnostic tool. Every page and report carries that disclaimer.
- Python and PyTorch. Training runs on a GPU (Colab T4, or the laptop if it has an NVIDIA GPU: check first).
- No data leakage: one image keeps one split (train/val/test) in every part.

## Datasets (all 2020 or later)
| Dataset | Use | Size | Source |
|---|---|---|---|
| HyperKvasir labeled images | Part A | 10,662 images, 23 classes | https://huggingface.co/datasets/SimulaMet-HOST/HyperKvasir (file `hyper-kvasir-labeled-images.zip`, 3.9 GB) |
| HyperKvasir segmented images | Part B train/val/test | 1,000 images + 1,000 masks | same repo, `hyper-kvasir-segmented-images.zip` (46 MB) |
| Kvasir-Capsule | Part A | 47,238 images, 14 classes | official Google Drive folder id `18vEHN1CG7oNFKdT2NmhtJjrFhb3tLG1Z`, folder `labelled_images/` (14 `.tar.gz`, one per class) |
| KvasirCapsule-SEG | Part B test only | 55 polyp images + masks | https://datasets.simula.no/kvasir-capsule-seg/ (`kvasir-capsule-seg.zip`, 2.66 MB) |
| PolypGen | Part B external test | 1,537 single-frame images with masks | paper https://doi.org/10.1038/s41597-023-01981-y (download link NOT verified yet) |

Licenses: HyperKvasir CC BY 4.0. Kvasir-Capsule and KvasirCapsule-SEG: research and education only, cite the papers. Do not redistribute the data.

## Verified facts about the data
- HyperKvasir images are `.jpg`, one folder per class. Segmentation layout: `segmented-images/images/` and `segmented-images/masks/`, same file names, 1,000 each. The segmented images are copies of images in the `polyps` class folder, so use one shared ID per image.
- Kvasir-Capsule: this Drive copy stores `.jpg` (the paper says PNG). Total matches 47,238. Class folder names have spaces and capitals (`Normal clean mucosa`).
- With gdown, download only `labelled_images/` (about 521 MB). Skip all videos. The newer gdown (6.5.2, used on the laptop) has no 50-file limit and does not need `remaining_ok=True` (that option was removed). In Colab, run `pip install -U gdown` first so Colab matches the laptop.
- In Colab, use `%%bash` for shell loops. A `!` line replaces `$f` with a Python variable.

HyperKvasir class counts: bbps-2-3 1148, polyps 1028, cecum 1009, dyed-lifted-polyps 1002, pylorus 999, dyed-resection-margins 989, z-line 932, retroflex-stomach 764, bbps-0-1 646, ulcerative-colitis-grade-2 443, esophagitis-a 403, retroflex-rectum 391, esophagitis-b-d 260, ulcerative-colitis-grade-1 201, ulcerative-colitis-grade-3 133, impacted-stool 131, barretts-short-segment 53, barretts 41, ulcerative-colitis-grade-0-1 35, ulcerative-colitis-grade-2-3 28, ulcerative-colitis-grade-1-2 11, ileum 9, hemorrhoids 6.

Kvasir-Capsule class counts: Normal clean mucosa 34338, Ileocecal valve 4189, Reduced mucosal view 2906, Pylorus 1529, Angiectasia 866, Ulcer 854, Foreign body 776, Lymphangiectasia 592, Erosion 506, Blood - fresh 446, Erythema 159, Polyp 55, Blood - hematin 12, Ampulla of vater 10.

Overlapping classes between the two datasets: Polyp and Pylorus. Others have different names or meanings. Decide the cross-dataset design in Step 2.

## Plan
**Part A, classification.** Pick 5 to 7 classes (drop classes under about 100 images). Split 70/15/15, Kvasir-Capsule by video. Models: SVM on color/HOG features, small CNN from scratch, fine-tuned EfficientNet-B0 or ResNet50, CNN-SVM hybrid. Class-weighted loss, macro-F1. Small tuning table (learning rate, batch size, optimizer, dropout). Report precision, recall, F1, confusion matrix, ROC-AUC, parameter counts, Grad-CAM.

**Part B, polyp segmentation.** Split the 1,000 HyperKvasir polyps 800/100/100. Models: U-Net from scratch, U-Net with pretrained encoder (segmentation_models_pytorch), DeepLabV3+ or Attention U-Net. Losses: BCE, Dice, BCE+Dice. Report Dice, IoU, precision, recall, overlays.

**Cross-dataset tests (the unique angle).** Part A: train on one dataset, test on the other, on shared classes. Part B: train on HyperKvasir, test on PolypGen and KvasirCapsule-SEG, then fine-tune with a little PolypGen data. Expect big drops and explain them (domain shift, imbalance, shortcuts, tiny test sets).

**Part C, website.** A Gradio app, hosted free on Hugging Face Spaces for a public link. The user uploads an endoscopy image and sees: top-3 class probabilities, a Grad-CAM heatmap, and a polyp mask overlay, plus the disclaimer and a short "how it works" and "known limits" section. Show the cross-dataset results honestly on a results page. Keep the dataset itself out of the repo; only the trained weights go in.

## Where things run
The laptop (MSI, Intel Core i7, 32 GB RAM) has no NVIDIA GPU. Write code, run the website, and write the report in VS Code. Train models in Google Colab (T4 GPU). Code lives in this folder; Colab runs it; weights, figures, and tables are saved to Google Drive after every run and copied back here. Save checkpoints often, because free Colab sessions disconnect.

## What the doctor must be able to see (build these from the start)
1. Dataset: table of classes and image counts, class-balance bar chart, sample images per class.
2. Data cleaning: a log of every step with counts before and after (corrupted files, duplicates and near-duplicates, tiny classes dropped, overlay/marker check, image-mask pair check).
3. Preprocessing: resize, normalization, augmentation, with before-and-after example images.
4. Validation: a table of train/validation/test sizes, what each set is for, test set used once at the end.
5. Graphs: training vs validation loss and accuracy per epoch (classification), Dice per epoch (segmentation).
6. Heatmaps: Grad-CAM examples for correct and wrong predictions.
7. Confusion matrix (the doctor asked for this specifically, so make it prominent): for every Part A model on the test set, one with raw counts and one row-normalized (recall per class), with readable class labels. Also one for each cross-dataset test. Use them to explain which classes get confused and why.
8. Cross-dataset results.
Save every figure to `results/` as a PNG and every table as CSV, with clear names, so they go straight into the report and slides.

## Order of work
1. Project folder, virtual environment, data download scripts, class counts (Step 1 is done in Colab; repeat it as scripts).
2. Choose classes, build the shared leak-free splits.
3. Part A baselines, then deep models, then tuning.
4. Part A cross-dataset tests, Grad-CAM.
5. Part B models and tests.
6. Website.
7. Report and presentation slides.

## Folder layout
```
data/        (not committed)
src/         data.py, splits.py, models_cls.py, models_seg.py, train.py, evaluate.py
notebooks/   Colab notebooks
app/         app.py (Gradio), weights/
results/     tables and figures
report/
```