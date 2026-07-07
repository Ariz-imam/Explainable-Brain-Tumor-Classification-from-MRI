# Explainable Brain Tumor Classification from MRI
### Classical Image Processing • Deep Learning • Explainable AI • Ablation Study

A compact, defensible research-style project combining classical image
processing, texture analysis, and deep learning transfer learning for
computational medical image analysis — built to align with research in
signal & image processing, computer vision, AI/ML, and medical diagnostics.

> **Framing, stated honestly:** this is not a novel state-of-the-art
> algorithm. It is a complete, small research-style pipeline designed to
> investigate the impact of classical image preprocessing on deep
> learning-based brain tumor classification — the kind of controlled,
> experimental thinking a research supervisor looks for, executed at a
> scope that can be fully understood and defended by its author.

---

## 1. Motivation & Scope

MRI-based tumor diagnosis benefits from automated support tools that are
both accurate and interpretable. This project builds a full pipeline:

```
MRI Image
   │
   ├── (Ablation Arm A: RAW)            ├── (Ablation Arm B: PREPROCESSED)
   │    resize + normalize               │    CLAHE → median filter → resize → normalize
   │
   ▼
EfficientNet-B0 (ImageNet transfer learning)
   │
   ▼
Classification: glioma / meningioma / pituitary / notumor
   │
   ▼
Grad-CAM (explainability)
   │
   ▼
Evaluation: Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix

(separately) GLCM texture analysis — classical signal/image processing,
comparing texture statistics (contrast, energy, homogeneity, correlation)
across tumor classes.
```

**On GLCM specifically:** the GLCM texture analysis is exploratory and is
*not* used as input to the CNN — the CNN trains directly on the
CLAHE/median-filtered images, not on hand-crafted GLCM features. Its
purpose is to demonstrate classical texture-analysis reasoning
independently, and to investigate whether the four tumor classes exhibit
statistically distinguishable texture characteristics (visible in
`results/plots/glcm_feature_distributions.png`). If asked "why compute
GLCM if the CNN doesn't use it," that's the answer: it's a separate,
complementary piece of classical image analysis, not a feature-engineering
step feeding the deep learning model.

**Deliberately excluded, and why:** segmentation (adds Dice/IoU/U-Net
defense surface), multi-model comparison beyond the ablation (dilutes
focus), Docker/Kubernetes deployment (this is a research fellowship, not
an infra role), wavelet/STFT time-frequency analysis (harder to defend
under follow-up questions than GLCM, for equivalent "signal processing"
credit).

---

## 2. Dataset

**Brain Tumor MRI Dataset** (Masoud Nickparvar, Kaggle)
`kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset`

- 7,023 MRI images, 4 classes: `glioma`, `meningioma`, `pituitary`, `notumor`
- Pre-split into `Training/` and `Testing/` folders, each with 4 class subfolders

### Setup
```bash
# Option A: Kaggle CLI
pip install kaggle
kaggle datasets download -d masoudnickparvar/brain-tumor-mri-dataset
unzip brain-tumor-mri-dataset.zip -d data/

# Option B: manual download from the Kaggle page, then unzip into ./data/
```

After setup, confirm this structure exists:
```
data/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

---

## 3. Installation

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

---

## 4. Running the project

```bash
# Full pipeline: GLCM analysis + ablation study (raw vs preprocessed) + training + eval + Grad-CAM
python run_pipeline.py

# Skip GLCM, just run the ablation/training study
python run_pipeline.py --skip-glcm

# Only run GLCM texture analysis (fast, no training)
python run_pipeline.py --glcm-only
```

Outputs land in:
```
results/
├── plots/
│   ├── preprocessing_steps.png            original -> CLAHE -> median -> final
│   ├── glcm_feature_distributions.png     GLCM boxplots per tumor class
│   ├── training_curves_raw.png             loss + accuracy curves, raw arm
│   ├── training_curves_preprocessed.png    loss + accuracy curves, preprocessed arm
│   ├── confusion_matrix_raw.png
│   ├── confusion_matrix_preprocessed.png
│   ├── roc_curve_raw.png
│   ├── roc_curve_preprocessed.png
│   └── ablation_comparison.png             bar chart comparing both arms
├── models/               best_model_raw.pt, best_model_preprocessed.pt
├── logs/                 training history, metrics JSON, ablation comparison CSV
└── gradcam_examples/     Grad-CAM heatmap overlays per class
```

Each stage can also be run independently (see each file's `if __name__ ==
"__main__"` block), e.g. `python -m src.train`, `python -m src.evaluate`.

---

## 5. Methodology & Design Decisions (Interview Prep)

Every choice below has a one-paragraph justification. Read this section
until you can answer each question without notes.

**Why CLAHE?**
MRI slices often have poor *local* contrast — a tumor can blend into
surrounding tissue in one region of the image while contrast is fine
elsewhere. Global histogram equalization would over-amplify noise in flat
regions to fix contrast elsewhere. CLAHE equalizes contrast within small
tiles independently and clips the histogram to cap noise amplification.

**Why median filter, not Gaussian blur?**
MRI acquisition introduces salt-and-pepper-style noise. A median filter
removes this while preserving edges — critical, since a tumor's boundary
*is* the diagnostically important edge. A Gaussian/mean filter would blur
that boundary along with the noise.

**Why GLCM instead of wavelets/STFT for "signal processing"?**
GLCM (Gray-Level Co-occurrence Matrix) captures how pairs of pixel
intensities co-occur at a given distance/angle — a classical, well-
established texture descriptor in medical image analysis. It has a clean,
short explanation (contrast = local variation, energy = uniformity,
homogeneity = closeness to the diagonal, correlation = linear dependency
between neighboring pixels). Time-frequency methods are appropriate for
1D or non-stationary signals but introduce many further layers to defend
(window size, mother wavelet choice, sampling assumptions) that add risk
without adding proportional value here.

**Why EfficientNet-B0 for transfer learning?**
Pretrained on ImageNet; far fewer parameters than ResNet50/VGG-scale
networks at comparable accuracy, which matters when the dataset is only a
few thousand medical images — a bigger network overfits faster. Its
compound scaling (balancing depth, width, and resolution) gives strong
accuracy-per-parameter, and torchvision ships pretrained weights directly.

**Why freeze the backbone initially?**
With ~5,000 training images, fine-tuning millions of pretrained
parameters from the start risks catastrophic forgetting of useful
ImageNet features and overfitting. Freezing the convolutional backbone
and training only the new classifier head first is the standard, safer
transfer-learning recipe.

**Why macro-averaged Precision/Recall/F1, not just accuracy?**
The four classes are not perfectly balanced, and in a diagnostic setting,
missing a real tumor (false negative on any tumor class) is far more
costly than accuracy alone reflects. Macro-averaging treats each class
equally regardless of its sample count, so a model can't hide poor
performance on a minority class behind good performance on a majority one.

**Why ROC-AUC (one-vs-rest) as well?**
Accuracy and F1 depend on a fixed decision threshold (argmax). ROC-AUC
evaluates ranking quality across all thresholds, showing whether the
model's confidence scores are well-calibrated to discriminate each class
from the rest — useful supplementary evidence beyond a single operating
point.

**Why Grad-CAM specifically?**
Grad-CAM computes the gradient of the predicted class's score with
respect to the last convolutional layer's feature maps, uses the averaged
gradient per channel as an importance weight, and produces a spatial
heatmap. It requires no architecture changes and directly answers "why
should a clinician trust this prediction?" by showing which pixels drove
the decision — ideally overlapping the actual tumor region.

**Why the ablation study (raw vs. preprocessed), and why is this the
project's "research contribution"?**
Reporting one accuracy number for one pipeline is a tutorial, not
research. Training the identical architecture on raw vs.
CLAHE+median-filtered inputs isolates the causal effect of the
preprocessing step — the same logic as a controlled experiment. This
is a small but genuine instance of the scientific method, not just a
model-fitting exercise.

**What did the ablation study actually find?**
The raw arm slightly outperformed the preprocessed arm on every metric
(accuracy 0.810 vs. 0.797, ROC-AUC 0.946 vs. 0.940 — see Section 8 for
full numbers). The likely explanation is that CLAHE and median filtering
shift the image away from the contrast/noise statistics that
EfficientNet-B0's ImageNet-pretrained filters were learned on, so
preprocessing that would typically help a classical or hand-crafted
feature pipeline doesn't automatically help a transfer-learning CNN. I'd
also be upfront that each arm was only trained once, so part of this small
gap could be ordinary training variance rather than a fully robust effect
— a stronger version of this experiment would repeat each arm across
multiple seeds.

**What would you do with more time/data?**
Extend to lesion segmentation (U-Net) to localize tumor boundaries
precisely rather than only classify, and/or incorporate the genomic
data the lab also works on (e.g. multimodal fusion of imaging with
genomic markers) — natural next steps this project is scoped to leave
for future work. I would also validate on an external, independent MRI
dataset to check that performance generalizes beyond this single source's
acquisition characteristics, rather than reporting only an in-distribution
train/test split.

---

## 6. Resume / CV Bullet

Use language that reflects the full scope of what's built, not just "CNN classifier":

> Developed an explainable medical image analysis pipeline for brain
> tumor diagnosis using CLAHE-based preprocessing, EfficientNet-B0
> transfer learning, Grad-CAM explainability, GLCM texture analysis, and
> an ablation study comparing raw vs. preprocessed MRI images.

---

## 7. Repository Structure

```
Medical-Brain-Tumor-AI/
├── README.md
├── requirements.txt
├── config.py                 all paths & hyperparameters
├── data/                      Kaggle dataset goes here (not tracked in git)
├── src/
│   ├── preprocessing.py       CLAHE, median filter, normalization
│   ├── texture_features.py    GLCM texture analysis
│   ├── dataset.py             PyTorch Dataset + DataLoaders
│   ├── model.py                EfficientNet-B0 transfer learning
│   ├── train.py                training loop + early stopping
│   ├── evaluate.py             metrics + confusion matrix
│   ├── gradcam.py               Grad-CAM heatmaps
│   └── ablation.py              raw-vs-preprocessed comparison study
├── run_pipeline.py             single entry point
└── results/                    generated outputs (plots, models, logs)
```

---

## 8. Results

Both ablation arms were trained for 15 epochs (frozen EfficientNet-B0
backbone, classifier head only) on the Brain Tumor MRI Dataset test split
(1,600 images, 400 per class).

| Metric | Raw | Preprocessed (CLAHE + Median) |
|---|---|---|
| Accuracy | 0.8100 | 0.7969 |
| Precision (macro) | 0.8256 | 0.8176 |
| Recall (macro) | 0.8100 | 0.7969 |
| F1 (macro) | 0.8062 | 0.7921 |
| ROC-AUC (macro, OvR) | 0.9462 | 0.9401 |

Full plots for both arms are in `results/plots/` (training curves,
confusion matrices, ROC curves) and Grad-CAM overlays are in
`results/gradcam_examples/`.

**Interpretation — the raw arm slightly outperformed the preprocessed
arm on every metric (~1–1.5 points).** This is a real, reportable finding,
not a failed experiment, and it's worth stating plainly rather than
downplaying: preprocessing did not help here, and the likely explanation
is transfer-learning-specific. EfficientNet-B0's pretrained low-level
filters were learned on ImageNet's natural-photo contrast and noise
statistics; CLAHE deliberately alters local contrast and the median filter
removes fine texture detail, both of which shift the input further from
the distribution those pretrained filters expect. Classical preprocessing
that helps a hand-crafted-feature pipeline (e.g. GLCM + SVM) does not
automatically help a pretrained deep network, and this ablation is
evidence of exactly that gap.

**Honest caveat:** each arm was trained once, with one random seed for
classifier-head initialization and one train/validation split. A gap of
this size (~1.3 points accuracy) could partly reflect ordinary run-to-run
training variance rather than a robust effect of preprocessing. A more
rigorous version of this study would repeat each arm across 3–5 seeds and
report mean ± standard deviation before treating the difference as
conclusive.

---

## 9. Notes on Reproducibility

All randomness is seeded (`config.RANDOM_SEED = 42`) for the train/val
split and model initialization, so results are reproducible on the same
hardware/library versions specified in `requirements.txt`.
