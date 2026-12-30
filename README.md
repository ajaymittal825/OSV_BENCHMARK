# Offline Signature Verification: Meta-Analysis and Cross-Dataset Benchmark

Code and data for the paper

> T. S. Mann, A. Mittal, A. Gupta, P. Kaplesh and S. Dhalla,
> "Offline Handwritten Signature Verification: A Survey of Methods and Evaluation Practice with a Cross-Dataset Benchmark,"
> submitted to IEEE Transactions on Biometrics, Behavior, and Identity Science.

The repository contains the values compiled from the literature for the meta-analysis (Section VI) and the code of the
benchmark (Section VII). It produces the following tables and figures of the paper.

| Paper | Content | Output |
|---|---|---|
| Table III, Section VI | Reported EERs by dataset and period, statistical tests | `table3_reported_eer.csv`, `meta_statistics.json` |
| Fig. 3 | Reported EERs against year | `figures/reported_eer.pdf` |
| Table VII, Fig. 4 | Baselines B1 to B4 with k = 1, 5 and 10 references | `osv_benchmark_results.csv`, `osv_benchmark_k5_extended.csv`, `figures/benchmark_references.png` |
| Section VII-D | Writer variation, random forgeries, threshold on test pairs, duplicate images | `osv_benchmark_k5_extended.csv`, `duplicates.csv`, `osv_benchmark_dedup.csv` |
| Table VIII | In-domain versus cross-dataset training | `osv_benchmark_domain.csv` |

Tables IV, V and VI are compiled from the cited papers. Their rows are in `data/meta/`.

## Contents

```
osvbench/          data loading, features, CNN, scoring, metrics, figures and meta-analysis
run_benchmark.py   runs everything from the command line
notebooks/         the same steps as a notebook, ready for Kaggle
weights/           trained CNN weights used in the paper, with SHA-256 sums
data/meta/         values compiled from the literature, each row with its source
expected/          results reported in the paper
```

## Datasets

The images are not included. We used the copy of CEDAR and BHSig260 at
https://www.kaggle.com/datasets/ishanikathuria/handwritten-signature-datasets
(CEDAR: 55 writers, 2640 PNG files; BHSig260-Bengali: 100 writers, 5400 TIFF files; BHSig260-Hindi: 160 writers, 8640 TIFF files).
CEDAR (Kalera, Srihari and Xu, 2004) and BHSig260 (Pal et al., 2016) belong to their original authors, whose papers should be cited.

The code looks for folders named `CEDAR`, `BHSig260-Bengali` and `BHSig260-Hindi` that contain one numbered folder per writer.
The writer of a BHSig260 image is taken from its folder. In BHSig260-Hindi, the genuine files in folder 123 carry the name of writer 124.

## Running on Kaggle

1. Create a notebook and import `notebooks/osv_benchmark_kaggle.ipynb`.
2. Add the dataset above as an input.
3. Add this repository as an input (upload it as a Kaggle dataset), or turn on Internet and set `GITHUB_URL` in the first cell.
4. Run all cells. A CPU session is enough, and the run takes about 10 to 15 minutes.

## Running locally

```bash
pip install -r requirements.txt
python run_benchmark.py --data-root /path/to/datasets --out results
```

Useful options: `--mode train` trains the CNNs again instead of loading `weights/`, `--skip-domain` skips Table VIII,
and `--compare` writes the differences from the values in `expected/` to `compare_*.csv`.

## Protocol

* Preprocessing: grey level, Otsu crop, inversion and resizing to 80 x 128 pixels with the aspect ratio kept. The CNNs use 64 x 96 images.
* References: for each writer, k references are drawn five times from the first 14 genuine signatures. The other 10 genuine signatures and all skilled forgeries are the test set.
* Training: the CNNs are trained on BHSig260-Hindi for the CEDAR and BHSig260-Bengali tests, and on BHSig260-Bengali for the BHSig260-Hindi test.
* Baselines: B1 LBP and HOG features with a writer-dependent RBF SVM; B2 CNN features with the same SVM; B3 CNN features with a writer-independent dichotomy model; B4 a Siamese CNN scored by cosine similarity.
* Metrics: global EER pooled over writers with a 95% bootstrap interval over writers, mean per-writer EER, and FRR and FAR at a global threshold fixed on held-out writers.

All random draws use fixed seeds.

## Results (k = 5, skilled forgeries)

Global EER [95% CI] / mean per-writer EER, in %:

| Baseline | CEDAR | BHSig260-Bengali | BHSig260-Hindi |
|---|---|---|---|
| B1 LBP+HOG, WD | 17.71 [14.57, 21.36] / 12.29 | 13.73 [11.77, 16.24] / 11.53 | 13.09 [11.60, 14.79] / 9.79 |
| B2 CNN, WD | 15.73 [12.56, 19.13] / 10.40 | 9.10 [7.54, 10.76] / 6.95 | 12.07 [10.78, 13.54] / 8.68 |
| B3 CNN, WI | 22.07 [18.92, 25.05] / 15.74 | 19.96 [17.55, 22.47] / 12.79 | 21.64 [19.55, 23.49] / 15.20 |
| B4 Siamese, WI | 28.46 [24.53, 32.50] / 16.94 | 26.46 [23.40, 29.19] / 15.97 | 32.30 [29.97, 34.76] / 19.03 |

These values were obtained with torch 2.16, scikit-learn 1.9.1, scikit-image 0.26 and OpenCV 5.0 on a 2-core CPU.
With other versions, for example on Kaggle, some values can differ by up to about 0.1 percentage points.
Training the CNNs again gives close but not identical values.

## Duplicate images in BHSig260

CEDAR has no duplicate files. In BHSig260-Bengali, 994 of the 5400 files (18.41%) are exact copies of another file of the
same writer, and 344 of the 1000 test genuine signatures in our protocol have a copy in the writer's reference pool.
BHSig260-Hindi has 32 such copies (0.37%). No copy crosses writers or mixes a genuine signature with a forgery.
Without these test images, the global EER of B2 on BHSig260-Bengali rises from 9.10% to 9.84%.
We suggest removing the duplicates from BHSig260-Bengali before using it.

## Citation

Please cite the paper above if you use this code or the compiled data. The BibTeX entry will be added after publication.

## License

The code is released under the MIT license (see `LICENSE`). The values in `data/meta/` are taken from the cited papers.
