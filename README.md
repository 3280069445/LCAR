# LCAR code and data

LCAR: Regional cross-modal dependence guides expression subspace selection.

This package provides **minimal reproducible demos** (LCAR spectral selection + mclust clustering + UMAP/spatial visualization) for the four datasets used in the paper. Downstream analyses, baseline comparisons, motivation ablations, and sensitivity sweeps are not included.

## Layout

```text
LCAR_code_and_data/
├── lcar_simple.py          # minimal LCAR algorithm (self-contained)
├── readout.R               # mclust EEE readout (rpy2-free; calls Rscript)
├── requirements.txt        # Python dependencies
├── A1/                     # 10x human lymph node A1 (RNA-ADT, K=7)
│   ├── main.py             # run LCAR, cluster, plot UMAP + spatial
│   ├── requirements.txt
│   └── data/
│       └── 10x_human_lymph_node_A1.npz
├── D1/                     # 10x human lymph node D1 (RNA-ADT, K=7)
│   ├── main.py
│   ├── requirements.txt
│   └── data/
│       └── 10x_human_lymph_node_D1.npz
├── E11/                    # MISAR-seq mouse brain E11 (RNA-ATAC, K=5)
│   ├── main.py
│   ├── requirements.txt
│   └── data/
│       └── Mouse_Brain_E11_S1.npz
└── E18/                    # MISAR-seq mouse brain E18 (RNA-ATAC, K=10)
    ├── main.py
    ├── requirements.txt
    └── data/
        └── Mouse_Brain_E18_S1.npz
```

## Environment

```bash
conda create -n lcar python=3.9
conda activate lcar
cd A1
pip install -r requirements.txt
```

Clustering uses the R package `mclust` via `readout.R` called through `Rscript`. Install R and `mclust`, then ensure `Rscript` is on your `PATH`:

```bash
export R_HOME=/path/to/your/R
```

If R/mclust is unavailable, set `--no-mclust` and the demo falls back to scikit-learn KMeans.

## Quick start

```bash
cd A1
python main.py
```

Outputs:

- printed mclust ARI at the reference K
- `results/scores.csv` — per-seed/per-K clustering metrics
- `results/embeddings.npz` — LCAR coordinates, coordinates, reference labels
- `results/predictions.npz` — cluster assignments keyed `seed_K`
- `results/umap_spatial.png` — UMAP + spatial clusters + reference annotation

Repeat for `D1`, `E11`, and `E18`.

Expected headline mclust ARIs (five-seed mean at the reference K, from the paper):

| Dataset | Modality pair | Reference K | LCAR mean ARI |
|---|---|---:|---:|
| A1 | RNA–ADT | 7 | 0.3504 |
| D1 | RNA–ADT | 7 | 0.4056 |
| E11 | RNA–ATAC | 5 | 0.6207 |
| E18 | RNA–ATAC | 10 | 0.6256 |

## Notes

- Inputs are barcode-aligned frozen ten-component assay blocks with global whitening (`mod0`, `mod1`, `coords`, `ids`, `labels`).
- The default allocation is 7 protected expression directions + 3 association-guided complementary directions (10-dimensional output).
- `lcar_simple.py` is dependency-light (numpy, scipy, scikit-learn, matplotlib) and does not require PyTorch or GPU.
- Results may differ in the last decimal from the archived paper values due to BLAS/LAPACK and R version differences; verify with actual tolerance.
