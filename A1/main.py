"""Minimal LCAR demo: LCAR + mclust + UMAP/spatial for 10x human lymph node A1 (K=7)."""
import os
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

warnings.filterwarnings("ignore")

# Make the sibling lcar_simple module importable.
sys_path = Path(__file__).resolve().parent.parent
if str(sys_path) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(sys_path))

from lcar_simple import run_section, DATASET_FILES, DISPLAY_K

SEED = 2027
N_CLUSTERS = 7
DATASET = "A1"
DATA_FILE = DATASET_FILES[DATASET]
file_fold = Path(__file__).resolve().parent / "data"
SAVE_FIG = Path(__file__).resolve().parent / "results" / "umap_spatial.png"


def main():
    os.makedirs(Path(__file__).resolve().parent / "results", exist_ok=True)
    data_path = file_fold / DATA_FILE
    out_dir = Path(__file__).resolve().parent / "results"

    df = run_section(data_path, out_dir, use_mclust=True)

    # Print headline ARI at the reference K.
    row = df[(df.K == N_CLUSTERS)].iloc[0]
    print(f"\nHeadline mclust ARI at K={N_CLUSTERS}: {row['ARI']:.4f}")

    # UMAP + spatial figure.
    z_path = out_dir / "embeddings.npz"
    with np.load(z_path) as d:
        z = d["lcar"]
        xy = d["coords"]
        labels = d["reference"]

    # Use the K=7, seed=2024 prediction for the figure.
    pred_path = out_dir / "predictions.npz"
    with np.load(pred_path) as d:
        # Find the prediction key for the reference K (seed_ K format).
        cand = [key for key in d.files if key.endswith(f"_{N_CLUSTERS}")]
        if not cand:
            raise KeyError(f"No prediction for K={N_CLUSTERS} in {pred_path}")
        pred = d[cand[0]].astype(int)

    fig, ax_list = plt.subplots(1, 3, figsize=(11, 3))
    ax_list[0].scatter(z[:, 0], z[:, 1], c=pred, s=10, cmap="tab10")
    ax_list[0].set_title(f"LCAR (PCs 1-2), ARI={row['ARI']:.3f}")
    ax_list[1].scatter(xy[:, 0], xy[:, 1], c=pred, s=10, cmap="tab10")
    ax_list[1].set_title("LCAR spatial")
    label_codes = pd.Categorical(labels).codes
    ax_list[2].scatter(xy[:, 0], xy[:, 1], c=label_codes, s=10, cmap="tab10")
    ax_list[2].set_title("Reference")
    plt.tight_layout(w_pad=0.3)
    plt.savefig(SAVE_FIG, dpi=200, bbox_inches="tight")
    print(f"Figure saved to {SAVE_FIG}")
    plt.close()


if __name__ == "__main__":
    main()
