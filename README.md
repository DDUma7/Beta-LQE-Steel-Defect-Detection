# Beta-LQE Steel Defect Detection

Research implementation of Beta-distribution-based localization quality estimation (Beta-LQE) with GMP-inspired and DRA-inspired feature enhancement in a YOLO11s detector, evaluated for steel surface defect detection.

**Authors:** Durgadevi T and M. Sathya, Pondicherry University. M. Sathya is the corresponding author of the associated manuscript.

## Repository contents

| Directory | Contents |
|---|---|
| notebooks/ | Standalone Colab training, dataset preparation, smoke checks and evaluation code for NEU-DET and GC10-DET |
| configs/ | Actual saved configuration JSON for the final experiments |
| datasets/ | Acquisition instructions, frozen split membership and dataset/manifest fingerprints |
| results/ | Saved validation/test metrics, predictions, training histories, quality arrays, NEU-DET ablations and GC10-DET rescoring diagnostics |
| figures/ | Architecture and quantitative plots, without dataset-image figures |
| scripts/ | Release consistency checker and original research audit scripts |
| requirements.txt | Dependencies (recorded versions where available) |

## Results

Final held-out test results, percentages (one training seed, 42).

| Dataset | Model | AP50:95 | AP50 | AP75 | AR100 |
|---|---|---:|---:|---:|---:|
| NEU-DET | Baseline | 33.69 | 64.86 | 31.20 | 55.60 |
| NEU-DET | Beta-LQE | 37.52 | 67.93 | 38.48 | 58.87 |
| GC10-DET | Baseline | 23.16 | 49.07 | 19.53 | 36.72 |
| GC10-DET | Beta-LQE | 21.09 | 43.45 | 19.04 | 37.34 |

The proposed model improves AP50:95 by 3.83 percentage points on NEU-DET and decreases it by 2.07 points on GC10-DET. These are dataset-specific results, not evidence of universal improvement. The GC10-DET diagnosis compares Beta-LQE with and without quality rescoring. The NEU-DET ablation includes baseline, GMP, DRA, GMP+DRA, Beta only and full. All results in this package are historical outputs from the supplied executed research archive, not newly run experiments. Confidence intervals in the supplied audit are conditional on fixed trained models, not multiple training seeds.

## Reproduction in Google Colab

1. Follow [dataset instructions](datasets/README.md), including data-use terms. Open the relevant notebook in Google Colab and select a GPU runtime. Use separate fresh runtimes for each dataset.
2. Run the notebook top to bottom in its default smoke mode (GPU required). Mount Google Drive when prompted. The notebook uses the same Drive folder conventions as the original run (NEU: Beta_LQE_Materials; GC: Beta_LQE_GC10_DET).
3. Change MODE to "train" in the configuration cell, then rerun the notebook to train baseline and full. Original hyperparameters are 100 maximum epochs, batch 16, 640 input size, seed 42, early stopping patience 30, learning rate 0.001 and weight decay 0.0005. The code uses YOLO11s pretrained weights. Training uses validation, not the final test split, for checkpoint selection.
4. For NEU-DET, enable RUN_EXTENDED_VAL for validation diagnostics, RUN_FINAL_TEST for held-out test metrics, RUN_VISUALIZATIONS for test confusion matrices and examples (requires final test), and RUN_ABLATIONS for the four additional training variants. When both RUN_ABLATIONS and RUN_FINAL_TEST are enabled, the ablation test evaluation also runs. For GC10-DET, enable RUN_FINAL_TEST and then RUN_DIAGNOSTICS to compare quality rescoring and per-class AP.
5. Check generated configs and results against the saved files. The original runtime recorded NVIDIA L4 and PyTorch 2.14.1+cu130 with Ultralytics 8.3.40. Other dependency versions were not recorded. Exact values and timed latency may vary by runtime, seed, hardware, or library version.
6. Model checkpoint files are not included; evaluation-only runs require the matching locally trained best.pt files. The notebooks default to smoke mode to avoid unintended long training.

## Verification

Run from the repository root:
```bash
python scripts/verify_release.py
```
Checks file integrity, split counts and uniqueness, saved configurations and saved result cross-consistency. Does not rerun GPU training or recalculate COCO AP.

The architecture audit can be run with compatible dependencies:
```bash
python scripts/verify_architecture.py notebooks/Beta_LQE_NEU_DET_Colab.ipynb
```
The supplied research audit (`scripts/audit_results.py`) requires a complete original results tree with local full split manifests and corresponding ground-truth annotations (not distributed in this release). Its reported historical outputs are in `results/audited_metrics.json`. Keep source data local; do not upload full audit inputs publicly without permission.

## Notes on release and attribution

This is a GitHub-ready research package, prepared from the executed combined notebook: output cells cleared, NEU and GC workflows separated, optional stages guarded. Model/loss/training computations were retained. Runtime setup and dataset acquisition were cleaned. Data-dependent runs of these cleaned notebooks have not been rerun; only static and saved-result checks are performed. Results CSV/JSON folder fields use repository-relative experiment paths instead of Colab Drive paths. Five-epoch preliminary runs, images, ground-truth annotations, manuscript drafts and model weights are excluded. See the individual results files for exact values; AP/AR size categories use the 640 input coordinate frame. Blank/NaN denotes unavailable metrics, not zero.

The dataset providers and dependencies retain their own rights and licenses. Confirm permission for public code sharing with both authors, check third-party dependencies (including Ultralytics) and dataset terms before setting the repository to Public. No software license has been assigned pending author approval. Cite the relevant base work, datasets and the associated article when publication details are available; see CITATION.cff and dataset instructions.
