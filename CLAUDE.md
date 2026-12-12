# Gut Endoscopy Finder

University ML project, shown to a doctor. Goal: classify gastrointestinal findings (Part A), segment polyps (Part B), test both across datasets, and ship a public website (Part C).

## Rules for working on this project
- The student must be able to explain every line in a presentation. Keep code short, simple, and commented. No clever tricks.
- Work in bigger steps. Ask only when a real decision is needed.
- Never fake or round up results. Report real numbers, including failures.
- Research project only, not a diagnostic tool. Every page and report carries that disclaimer.
- Python and PyTorch. Training runs on a GPU (Colab T4, or the laptop if it has an NVIDIA GPU: check first).
- No data leakage: one image keeps one split (train/val/test) in every part.

## Working rules (speed)
1. Work in big steps: do all independent parts of a request in one go, and run independent commands and file reads in parallel, not one after another.
2. Do not re-read files or re-run checks that already passed in this session unless the file changed.
3. Always run the checks that matter (syntax check, smoke tests, leakage checks, anything that proves the result is correct). Never skip or shorten them to save time.
4. Keep the final report short: at most 12 lines: what changed, what was checked, what could not be checked, and the exact next command for me. No long recaps, no repeating what the prompt said.
5. Do not ask me questions for choices that have a clear default; pick the default, say which in one line, and continue. Ask only when a wrong guess would be costly or hard to undo.
6. Use plain, short words: I must be able to explain everything to my doctor.
7. Commit after every finished piece with a clear message; never push (I type ! git push).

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

Overlapping classes between the two datasets: Polyp and Pylorus. Others have different names or meanings.

## Decisions (Step 2)
- **HyperKvasir, 6 classes:** polyps, pylorus, cecum, z-line, esophagitis (esophagitis-a + esophagitis-b-d merged), ulcerative-colitis (all 6 grades merged; we detect the disease, we do not grade it). All other classes dropped: dye (shortcut), bowel-prep ratings, camera views, impacted stool, too few images (barretts, hemorrhoids, ileum).
- **Kvasir-Capsule classes:** Normal clean mucosa, Ileocecal valve, Pylorus, Angiectasia, Ulcer, Erosion, Blood - fresh, Foreign body, Lymphangiectasia, plus any other real-finding class (not a quality label like Reduced mucosal view) with at least 100 images from at least 3 different videos. Video ID = the part of the file name before `_` (e.g. `131368cc17e44240_28955.jpg` is video `131368cc17e44240`). Polyp (55) is test-only.
- **Normal clean mucosa:** reduced to about 3,000 frames, the same number from every video (fixed seed).
- **Splits:** one `results/splits.csv` for the whole project, 70/15/15, fixed seed 42. HyperKvasir near-duplicate groups (same average hash) stay in one split. Kvasir-Capsule is split by video: rarest class first, every kept class gets at least one video in train, val and test; the remaining videos fill towards 70/15/15 by frames. A chosen Kvasir-Capsule class with fewer than 3 videos is logged and dropped (or made test-only if it is shared with HyperKvasir, e.g. Pylorus). A HyperKvasir polyp image and its segmentation copy share one ID and one split, so Part B uses the same 70/15/15 split (not 800/100/100). Kvasir-Capsule Polyp and the 55 KvasirCapsule-SEG images (the same pictures) are test-only: no model ever trains on them.
- **Cross-dataset tests:** HyperKvasir model tested on Kvasir-Capsule Pylorus and Polyp; Kvasir-Capsule model tested on HyperKvasir Pylorus.
- **Overlay corner** (green position box and text in HyperKvasir): decide after looking at sample images (mask it, or keep it and check with Grad-CAM). Log the choice.
- **Overlay mask (2026-12-05):** the `--mask_overlay` experiment blacks out 3 rectangles in `OVERLAY_BOX` (src/data.py), read from `results/overlay_samples_grid.png`: green box (0.00, 0.66, 0.35, 1.00), patient-info text (0.00, 0.08, 0.27, 0.70), magnet icon (0.92, 0.75, 1.00, 0.90).
- **Data on Colab:** zips stay on Drive; each session copies them to Colab's local disk and unzips there (fast). Notebook 02 checks every stage (14 archives on Drive, copy sizes, `gzip -t`, per-class counts) and stops on any difference. Every notebook ends with `drive.flush_and_unmount()`, because Colab writes to Drive in the background and can lose the last files if the session ends first.

## Plan
**Part A, classification.** Classes and splits as in "Decisions (Step 2)" above. Models: SVM on color/HOG features, small CNN from scratch, fine-tuned EfficientNet-B0 or ResNet50, CNN-SVM hybrid. Class-weighted loss, macro-F1. Small tuning table (learning rate, batch size, optimizer, dropout). Report precision, recall, F1, confusion matrix, ROC-AUC, parameter counts, Grad-CAM.

**Part B, polyp segmentation.** Use the shared 70/15/15 split of the 1,000 HyperKvasir polyps (about 700/150/150) from `results/splits.csv`. Models: U-Net from scratch, U-Net with pretrained encoder (segmentation_models_pytorch), DeepLabV3+ or Attention U-Net. Losses: BCE, Dice, BCE+Dice. Report Dice, IoU, precision, recall, overlays.

**Cross-dataset tests (the unique angle).** Part A: train on one dataset, test on the other, on shared classes. Part B: train on HyperKvasir, test on PolypGen and KvasirCapsule-SEG, then fine-tune with a little PolypGen data. Expect big drops and explain them (domain shift, imbalance, shortcuts, tiny test sets).

**Part C, website.** A Gradio app, hosted free on Hugging Face Spaces for a public link. The user uploads an endoscopy image and sees: top-3 class probabilities, a Grad-CAM heatmap, and a polyp mask overlay, plus the disclaimer and a short "how it works" and "known limits" section. Show the cross-dataset results honestly on a results page. Keep the dataset itself out of the repo; only the trained weights go in.
- Part C code: `app/app.py` (Gradio page), `app/inference.py` (model, checks, Grad-CAM; reuses `src/data.py`, `src/models_cls.py`, `src/gradcam.py`), `app/style.css`, `app/tests_smoke.py`. Weights: `src/export_for_app.py` turns a `*_best.pt` checkpoint into `models/hyperkvasir_efficientnet_b0.pt` + `models/classes.json` (committed; Git LFS on Hugging Face).
- The website refuses unreadable, tiny, one-colour and grey-scale images, warns below 60% top probability, and never shows a stack trace.
- Website v2 (notebook 06): ensemble EfficientNet-B0 + ResNet50 with flip averaging, temperatures, ensemble weight and unusual-image threshold fitted on validation only (`models/website_calibration.json`), tested once on HyperKvasir test (`results/website_ensemble_test.csv`); U-Net ResNet34 polyp outline (threshold 0.5) when the top class is polyps; gallery from the test split only (`app/examples/examples.csv`). Each optional file falls back if missing. Author in "About the project" is still the placeholder "Your name".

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
src/         download_*.py, count_classes.py, clean_data.py, make_splits.py,
             data.py, models_cls.py, svm_baseline.py, train_cnn.py, cnn_svm.py, predict.py, hparams.py,
             summarise_hparams.py, backfill_hparams.py, cross_dataset.py, run_all.py,
             seg_hparams.py, summarise_seg_hparams.py, saving.py,
             calibrate_website.py, select_examples.py, export_for_app.py,
             evaluate.py, gradcam.py, show_overlay_mask.py,
             data_seg.py, models_seg.py, train_seg.py, evaluate_seg.py
notebooks/   Colab notebooks
app/         app.py (Gradio), inference.py, style.css, tests_smoke.py, examples/
models/      exported website weights (committed)
results/     tables and figures
report/
```