# Dataset acquisition and split reconstruction

No source images, original XML labels, reconstructed bounding-box manifests or COCO ground-truth JSON are distributed here. Obtain the original detection datasets from their providers under applicable terms. The saved split membership files contain sample IDs, relative paths, image hashes and the GC10-DET group key; the full manifest hash records the original experiment identity. A different archive or split is a different experiment.

## NEU-DET
- The original notebook identifies the author's dataset page: https://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/index.htm
- Obtain the detection release with Pascal VOC XML annotations (not NEU-CLS). Place the file named `NEU-DET.zip` in `MyDrive/Beta_LQE_Materials/` in Google Drive, or change the ARCHIVE and ROOT paths consistently.
- Expected ZIP SHA256: `cf04bb0b05d364f23e05031b191b20b908a0e5eb11466df74ee7fba98ec835d5`.
- 1,800 images; six classes; original stratified 80/10/10 split: 1,440/180/180; seed 42.
- Dataset reference: Song and Yan, Applied Surface Science (2013), https://doi.org/10.1016/j.apsusc.2013.05.009. Consult the dataset page for the specific detection release and terms.

## GC10-DET
- Original authors’ repository (identified in the source notebook): https://github.com/lvxiaoming2019/GC10-DET-Metallic-Surface-Defect-Datasets
- The executed code uses Kaggle mirror version 1: https://www.kaggle.com/datasets/alex000kim/gc10det
- The notebook downloads with `kagglehub.dataset_download("alex000kim/gc10det/versions/1")`. Obtain access under the provider's terms. The mirror's licensing was not established; do not redistribute images or raw annotations without permission.
- Observed archive inventory: 2,312 JPG, 2,294 XML. After matching, correction and deduplication, 2,291 usable annotated images, 10 classes, 532 groups. Frozen group-aware split: 1,825 train / 234 validation / 232 test (426/53/53 groups).
- Dataset reference: Lv et al., Sensors (2020), https://doi.org/10.3390/s20061562.

## Check reconstructed data
Both notebooks retain the original preprocessing/split algorithms and assert the expected full manifest hash before training. Optionally check the manifest file from a local run with:
`python scripts/verify_release.py --manifest NEU_DET /path/to/split_manifest.json`
or replace NEU_DET with GC10_DET.
The provided membership lists do not contain bounding boxes or the original annotation records. The notebook regenerates those locally from authorized data.
