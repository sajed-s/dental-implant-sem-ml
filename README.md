# SEM Damage Burden Index: Image Analysis and Transfer Learning
 
Code for automated assessment of instrumentation-related surface alterations on titanium dental implants from scanning electron microscopy (SEM) images.
 
The study combines two approaches:
 
1. **Five fixed image-analysis pipelines** (Fiji/ImageJ) that extract interpretable texture and edge metrics.
2. **A transfer-learning regression model** (ImageNet-pretrained ResNet-18) that predicts the visual **Damage Burden Index (DBI)** directly from SEM images.
> **Status:** research code accompanying a manuscript in preparation. Not intended for clinical use.
 
## Background
 
SEM shows localized surface changes at high resolution, but its assessment is usually qualitative and observer-dependent. In a companion study, blinded inspectors scored SEM images with an ordinal framework and derived the DBI (Extent × Severity, range 0–16). This repository explores whether image metrics and deep learning can reproduce that score automatically.
 
## Dataset
 
- 40 sandblasted, large-grit, acid-etched (SLA) titanium implants (Core-1, Cybermed, Korea)
- 39 instrumented implants, 13 per group:
  - glycine air-abrasion
  - nickel-titanium rotary brushing
  - metal-tip ultrasonic instrumentation
- 1 pristine control implant
- Two simulated exposure conditions (1 and 5 years of supportive therapy)
- Thread and valley regions imaged at **1000×** (3.73 px/µm) and **2000×** (7.50 px/µm)
- **321 physical fields** (642 images): 320 paired-magnification fields and 1 single-view field after artifact exclusion
**Reference label:** for each evaluator, DBI = Extent × Severity. An evaluator's score is invalid for an image if they flagged it as an artifact. An image is kept if at least two valid evaluators remain, and its label is their mean DBI. Field-level DBI is the mean over the available magnifications.
 
The data are not included in this repository (see [Data availability](#data-availability)).
 
## Methods
 
### Fixed image-analysis pipelines
 
![Five image-analysis pipelines](image_analysis_pipelines.png)
 
Images are cropped to a standard region: 729 × 355 px for 1000× thread images and 768 × 768 px for all other regions. Five pipelines are then applied in Fiji/ImageJ (v1.54p):
 
| Pipeline | Preprocessing | Primary metric(s) |
|---|---|---|
| Edge Response | Gaussian blur (σ = 1), Sobel | Edge-rich area (220–255 and 235–255); median Sobel response |
| GLCM Texture | Raw grayscale; 0° and 90°; offset 1 px (1000×) / 2 px (2000×) | Mean entropy |
| FFT | Raw grayscale; windowing; DC component excluded; 64 radial bins | Normalized spectral centroid; radial spectral entropy; directional anisotropy (0.10–0.75) |
| Local Texture Homogenization | Gaussian blur; 64 × 64 px tiles; base-2 histogram entropy | Area with tile entropy < 5.0 bits (%) |
| Low-Edge / Low-Variance | Gaussian blur; edge response ≤ 20th percentile ∩ 32 × 32 px tiles with variance < 500 | Area meeting both conditions (%) |
 
Group differences were tested with Kruskal–Wallis and Mann–Whitney U tests, association with DBI with Spearman correlation, and rank agreement between pipelines with Kendall's W.
 
### Transfer-learning model
 
![ResNet-18 architecture](resnet18_architecture.png)
 
- **Backbone:** ResNet-18 pretrained on ImageNet, fine-tuned end to end
- **Head:** Dropout (p = 0.20) → Linear (512 → 1)
- **Input:** grayscale image replicated to 3 channels, resized to 256 × 256, ImageNet normalization
- **Views:** each 1000× and 2000× image is an independent sample through the same network, with no magnification indicator
- **Field prediction:** mean of the available view predictions
- **Training:** MSE loss, Adam (lr 1e-4, weight decay 1e-4), batch size 16, up to 60 epochs, ReduceLROnPlateau (factor 0.5, patience 5), early stopping (patience 10)
- **Augmentation:** horizontal/vertical flips and rotation of ±15° (training only)
All splits are **implant-disjoint**: every field from an implant stays in one partition. The control implant is used for training only.
 
## Results
 
### Fixed pipelines
 
All primary metrics differed among the four groups (p < 0.001) and were associated with DBI (p < 0.001). The strongest correlations were:
 
| Metric | Spearman ρ with DBI |
|---|---|
| Low-edge/low-variance area | 0.869 |
| Median Sobel response | −0.866 |
| Low-entropy area | 0.838 |
 
Rank concordance among the five pipelines was high (Kendall's W = 0.869), rising to 0.884 when DBI was added.
 
### ResNet-18 (manuscript protocol: 5 seeded implant-disjoint splits)
 
| Level | RMSE | MAE | R² |
|---|---|---|---|
| 1000× images | 1.605 ± 0.240 | 1.257 ± 0.182 | 0.871 ± 0.043 |
| 2000× images | 1.630 ± 0.356 | 1.160 ± 0.263 | 0.872 ± 0.065 |
| All images | 1.626 ± 0.245 | 1.209 ± 0.176 | 0.871 ± 0.049 |
| **Field level** | **1.304 ± 0.155** | **0.990 ± 0.163** | **0.915 ± 0.029** |
 
At field level, Pearson r was 0.960 ± 0.015, the calibration slope was 1.008 ± 0.062, and 89.2% of predictions were within ±2 DBI units of the reference. For comparison, the human reference scores at 1000× and 2000× differ by a mean absolute 1.03 DBI points.
 
### Sensitivity analysis: 5-fold cross-validation (this notebook)
 
The notebook repeats the model comparison with **5 outer folds in which each implant is tested exactly once**. Folds are stratified by treatment group only, and **DBI values are not used to build the splits**. Pooled out-of-fold results over 312 treated fields:
 
| Model | RMSE | MAE | R² | Within ±2 DBI |
|---|---|---|---|---|
| Plain 18-layer CNN (random init) | 1.28 | 0.95 | 0.924 | 89% |
| ResNet-18 (random init) | 1.29 | 0.99 | 0.922 | 90% |
| **ResNet-18 (ImageNet)** | **1.02** | **0.78** | **0.952** | **95%** |
 
ImageNet pretraining improved accuracy, while residual connections alone did not. These results use a different split protocol from the manuscript table and are reported as a separate sensitivity analysis.
 
## Repository structure
 
```
.
├── notebooks/
│   └── sem_dbi_cnn_5fold_cv.ipynb   # data checks, 5-fold CV, three CNN configurations
├── image_analysis_pipelines.png     # pipeline overview figure
├── resnet18_architecture.png        # model architecture figure
├── requirements.txt
└── README.md
```
 
The Fiji/ImageJ macros for the fixed pipelines are not included yet.
 
## Usage
 
```bash
pip install -r requirements.txt
export SEM_PROJECT_DIR=/path/to/project   # Windows: set SEM_PROJECT_DIR=E:\path\to\project
jupyter notebook notebooks/sem_dbi_cnn_5fold_cv.ipynb
```
 
Expected project layout:
 
```
<SEM_PROJECT_DIR>/
├── SEM_Workflow_All_Endpoints_Master_...xlsx   # QC sheet and blinded scores
├── SEM_3Rater_Score_Datasheet_RepeatCorrected.xlsx
└── data/clean/                                 # 641 PNG images
```
 
You can override the workbook names with the `SEM_MASTER_WORKBOOK` and `SEM_SCORE_WORKBOOK` environment variables. Results go to `<SEM_PROJECT_DIR>/outputs/`: predictions, fold and pooled metrics, learning curves, an Excel audit workbook and a run manifest. A GPU is recommended; the original run used an NVIDIA RTX 2060.
 
## Limitations
 
- Internal validation only. All splits come from one implant study, one implant system, three instrumentation methods and three evaluators.
- Only one pristine control implant.
- 1000× thread images are resized to a square input, which distorts their aspect ratio.
- Outputs are 2D image descriptors and do not measure 3D roughness, material loss or biological response.
- External validation on independent implants, instruments and SEM settings is needed before wider use.
## Data availability
 
The SEM images and scoring data are available from the corresponding author on reasonable request.
 
## Ethics
 
In vitro study with no human participants, specimens, animals or patient data. Approved by the Ethics Committee of the Faculty of Dentistry, Mashhad University of Medical Sciences (IR.MUMS.DENTISTRY.REC.1404.073).
 
## Acknowledgments
 
Implant fixtures were provided free of charge by Shayegan Venus Iranian Company.
 
## Citation
 
Manuscript in preparation. Citation details will be added on publication.
 
