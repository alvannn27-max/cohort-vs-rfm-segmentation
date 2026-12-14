# Cohort Analysis versus RFM for Customer Segmentation in E-Commerce

Code and results accompanying the manuscript *"Cohort Analysis versus RFM for Customer Segmentation in E-Commerce: A Comparative Evaluation on Two Public Transaction Datasets"* (manuscript in preparation).

The project compares two customer segmentation approaches on two public e-commerce datasets:

* **RFM segmentation** (rule-based quintile scores and k-means on log-transformed Recency, Frequency, Monetary values), and
* **Cohort-based segmentation** (acquisition-month retention matrices and k-means on 90-day post-acquisition activity trajectories).

They are compared on internal cluster validity, bootstrap stability, out-of-sample predictive validity (repeat purchase and revenue in a six-month holdout, five-fold cross-validated AUC with bootstrap confidence intervals), and the added value of combining the two approaches.

## Datasets (not included in this repository)

| Dataset | Source | License |
|---|---|---|
| Online Retail II | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (doi: 10.24432/C5CG6D) | CC BY 4.0 |
| Brazilian E-Commerce Public Dataset by Olist | [Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) | CC BY-NC-SA 4.0 |

Please download the data yourself and respect the licenses. Place the files as described in [`data/README.md`](data/README.md).

## Repository structure

```
.
├── Analisis_Kohort_vs_RFM.ipynb   # self-contained notebook (recommended: run in Google Colab)
├── code/                          # the same pipeline as separate Python scripts
│   ├── load.py                    # read the Online Retail II Excel file
│   ├── feas.py                    # cleaning and feasibility checks (both datasets)
│   ├── analysis.py                # RFM, cohort, evaluation (run: python code/analysis.py ori|olist)
│   └── figs.py                    # retention heatmaps (grayscale)
├── results/                       # outputs reported in the manuscript (CSV, JSON, PNG)
├── data/                          # place downloaded datasets here (ignored by git)
├── requirements.txt
└── LICENSE
```

## How to reproduce

### Option A: Google Colab (easiest)

1. Open [colab.research.google.com](https://colab.research.google.com), choose **Upload**, and select `Analisis_Kohort_vs_RFM.ipynb`.
2. Run all cells. When asked, upload two files: the Online Retail II ZIP and the Olist ZIP.
3. Runtime is about 8–12 minutes. A `hasil_analisis.zip` with all outputs is downloaded at the end.

### Option B: local machine

```bash
pip install -r requirements.txt
mkdir -p data/ori data/olist out
# put online_retail_II.xlsx in data/ori/ and the Olist CSV files in data/olist/
python code/load.py
python code/feas.py
python code/analysis.py ori
python code/analysis.py olist     # takes about 4-5 minutes
python code/figs.py
```

Run all commands from the repository root. Outputs are written to `out/`. The random seed is fixed at 42.

## Expected key results

Cross-validated AUC for predicting repeat purchase in the holdout period (reproduction should match within about 0.01):

| Approach | Online Retail II | Olist |
|---|---|---|
| Rule-based RFM | 0.739 | 0.534 |
| Clustered RFM | 0.730 | 0.537 |
| Cohort-trajectory clusters | 0.647 | 0.525 |
| RFM, first 90 days only | 0.651 | 0.509 |
| Combined RFM + cohort | 0.745 | 0.533 |
| Reference: continuous log-RFM | 0.772 | 0.565 |

Evaluated customers: 2,369 (Online Retail II) and 37,588 (Olist). See `results/` for all tables, profiles, and figures.

## Software

Developed with Python 3, pandas 3.0.6, NumPy 2.5.4, scikit-learn 1.9.1, and matplotlib 3.11.2. Other recent versions should give very similar results.

## Citation

This repository accompanies a manuscript that is currently in preparation. Citation details will be added after publication. Until then, please cite the datasets listed above and refer to this repository by its URL.

## License

The code is released under the MIT License (see `Muhammad Rafa Kuswanto, Luthfiah Az Zahra, Alifha Yashinta Rachman, Mohammad Givi Efgivia`). The datasets are **not** covered by this license; they remain under their original licenses.

## Contact

For questions or issues, please open an issue in this repository.
