"""Minimal LCAR implementation: local association-guided expression subspace selection + mclust clustering.

This is a self-contained, dependency-light reimplementation of the LCAR method described in
"Regional cross-modal dependence guides expression subspace selection".  It reproduces the
primary LCAR pipeline for one spatial multi-omics section:

  1. Load barcode-aligned frozen assay blocks (mod0=RNA, mod1=ADT/ATAC) and coordinates.
  2. Global-whiten each block.
  3. Estimate neighbourhood cross-modal association matrices (k=64).
  4. Build the candidate expression space from centre expression + neighbourhood means.
  5. Protect the dominant expression directions (p=7) and select m=3 association-guided
     complementary directions from the residual space via the joint local-association target.
  6. Cluster the resulting 10-dimensional coordinates with mclust (EEE) and report ARI.

External baselines, ablation sweeps, sensitivity analyses and figure rendering are intentionally
omitted.  See the parent LCAR project for the full experiment suite.
"""

from pathlib import Path
import hashlib
import subprocess
import tempfile

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


DATASET_FILES = {
    "A1": "10x_human_lymph_node_A1.npz",
    "D1": "10x_human_lymph_node_D1.npz",
    "E11": "Mouse_Brain_E11_S1.npz",
    "E18": "Mouse_Brain_E18_S1.npz",
}

FILENAME_TO_SECTION = {
    "10x_human_lymph_node_A1": "A1",
    "10x_human_lymph_node_D1": "D1",
    "Mouse_Brain_E11_S1": "E11",
    "Mouse_Brain_E18_S1": "E18",
}

DISPLAY_K = {"A1": 7, "D1": 7, "E11": 5, "E18": 10}

SEEDS = (2024, 2025, 2026)


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def scale(a):
    a = a - a.mean(0)
    return a / (np.sqrt(np.mean(a * a)) + 1e-12)


def invsqrt(a, ridge):
    vals, vec = np.linalg.eigh(a)
    factor = np.maximum(vals + ridge, 1e-10) ** -0.5
    return (vec * factor[..., None, :]) @ vec.swapaxes(-2, -1)


def global_whiten(a):
    z = StandardScaler().fit_transform(a[:, :10].astype(float))
    return z @ invsqrt(z.T @ z / len(z), 0.0)


def nearest(xy, k):
    return NearestNeighbors(n_neighbors=k).fit(xy).kneighbors(return_distance=False)


def components(a, d):
    return PCA(n_components=d, svd_solver="full").fit_transform(a)


def read(data_path):
    """Load a frozen LCAR input npz and globally whiten both assay blocks."""
    with np.load(data_path) as a:
        xy, ids, labels = a["coords"], a["ids"], a["labels"]
        blocks = [a["mod0"], a["mod1"]]
    assert len(np.unique(ids)) == len(ids) == len(labels) == len(xy)
    assert all(len(b) == len(ids) and np.isfinite(b).all() for b in blocks)
    return [global_whiten(b) for b in blocks], xy, ids, labels


def fit(blocks, xy, section="", d_x=10, d_y=10, D=10, p=7, q=10, k=64,
        ridge_x=0.5, ridge_y=0.5, alpha_x=0.5, alpha_y=0.5):
    """Core LCAR spectral selection.

    Returns z (n x D) sample-space coordinates and a diagnostics dict.
    """
    x, y = blocks
    n = len(x)

    # Neighbourhood cross-modal association operator (Eq. 2 in the paper).
    idx = nearest(xy, k)
    a, b = x[idx], y[idx]
    means = np.column_stack([a.mean(1), b.mean(1)])
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    kk = idx.shape[1]
    xx = np.matmul(a.transpose(0, 2, 1), a) / kk
    yy = np.matmul(b.transpose(0, 2, 1), b) / kk
    cross = np.matmul(a.transpose(0, 2, 1), b) / kk

    local = invsqrt(xx, ridge_x) @ cross @ invsqrt(yy, ridge_y)

    # Candidate expression space: centre expression + neighbourhood means.
    e = scale(np.column_stack([x, y]))
    u, s, _ = np.linalg.svd(scale(np.column_stack([e, scale(means)])), full_matrices=False)
    u = u[:, s > 1e-8 * s[0]]
    h = u.T @ e
    _, vv = eigh(h @ h.T / e.shape[1])
    protected = u @ vv[:, -p:]
    rest = u @ vv[:, :-p]

    # Joint local-association target: PCA of vectorised local association matrices.
    t = components(scale(local.reshape(n, -1)), q)

    # Select m = D - p complementary directions capturing maximal target energy.
    h2 = rest.T @ t
    _, qq = eigh(h2 @ h2.T / t.shape[1])
    z = np.column_stack([protected, rest @ qq[:, -(D - p):]])

    captured = np.linalg.eigvalsh(h2 @ h2.T)[-(D - p):].sum() / np.sum(t * t)
    orthogonality_error = float(np.max(np.abs(z.T @ z - np.eye(D))))

    return z, {
        "fraction_target_residual": float(captured),
        "orthogonality_error": orthogonality_error,
        "n_spots": n,
        "section": section,
    }


def mclust_cluster(z, ks, seeds=SEEDS, rscript="Rscript", readout_r_path=None):
    """Run mclust EEE clustering via the bundled readout.R script.

    Returns a dict keyed "seed_K" -> cluster labels (int array).
    """
    if readout_r_path is None:
        readout_r_path = Path(__file__).resolve().parent / "readout.R"
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        z_csv = td / "z.csv"
        jobs_csv = td / "jobs.csv"
        pred_csv = td / "pred.csv"
        np.savetxt(z_csv, z, delimiter=",", fmt="%.12g")
        jobs = [(s, kk) for s in seeds for kk in ks]
        pd.DataFrame(jobs, columns=["seed", "K"]).to_csv(jobs_csv, index=False)
        subprocess.run(
            [rscript, "--vanilla", str(readout_r_path), str(z_csv), str(jobs_csv), str(pred_csv)],
            check=True, capture_output=True, text=True,
        )
        out = pd.read_csv(pred_csv)
    return {f"{s}_{kk}": out[f"{s}_{kk}"].to_numpy(dtype=int) for s, kk in jobs}


def kmeans_cluster(z, ks, seeds=(0, 1, 2, 3, 4)):
    """Fallback KMeans clustering when R/mclust is unavailable."""
    out = {}
    for s in seeds:
        for kk in ks:
            out[f"{s}_{kk}"] = KMeans(n_clusters=kk, n_init=10, random_state=s).fit_predict(z)
    return out


def metrics(labels, pred, edges):
    valid = labels != ""
    if not valid.any():
        return {}
    a, b = labels[valid], pred[valid]
    i, j = edges
    keep = valid[i] & valid[j]
    i, j = i[keep], j[keep]
    from sklearn.metrics import (
        adjusted_rand_score, normalized_mutual_info_score, adjusted_mutual_info_score,
        homogeneity_score, v_measure_score, fowlkes_mallows_score, mutual_info_score,
        precision_recall_fscore_support,
    )
    prec, rec, f1, _ = precision_recall_fscore_support(
        labels[i] != labels[j], pred[i] != pred[j], average="binary", zero_division=0)
    return dict(
        ARI=adjusted_rand_score(a, b),
        NMI=normalized_mutual_info_score(a, b),
        AMI=adjusted_mutual_info_score(a, b),
        Homo=homogeneity_score(a, b),
        V_measure=v_measure_score(a, b),
        FMI=fowlkes_mallows_score(a, b),
        MI=mutual_info_score(a, b),
        BF1=f1, precision=prec, recall=rec,
    )


def eval_edges(xy):
    idx = nearest(xy, 6)
    return np.unique(
        np.sort(np.column_stack([np.repeat(np.arange(len(xy)), 6), idx.ravel()]), axis=1),
        axis=0,
    ).T


def run_section(data_path, out_dir, use_mclust=True, rscript="Rscript",
                readout_r_path=None, ks=None):
    """Run the minimal LCAR pipeline on one dataset and write results."""
    data_path = Path(data_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    section = FILENAME_TO_SECTION.get(data_path.stem, data_path.stem)
    blocks, xy, ids, labels = read(data_path)
    labels = np.asarray(labels, dtype=str)

    z, diag = fit(blocks, xy, section=section)

    # Save embeddings.
    np.savez_compressed(out_dir / "embeddings.npz", ids=ids, coords=xy,
                        reference=labels, lcar=z)

    # Determine K values.
    primary = len(set(labels) - {""}) or 10
    if ks is None:
        ks = sorted({primary, DISPLAY_K.get(section, primary)})

    # Spatial edges for boundary F1.
    edges = eval_edges(xy)

    # Clustering.
    if use_mclust:
        try:
            predictions = mclust_cluster(z, ks, rscript=rscript,
                                         readout_r_path=readout_r_path)
            readout_label = "EEE"
        except (FileNotFoundError, subprocess.CalledProcessError):
            predictions = kmeans_cluster(z, ks)
            readout_label = "KMeans"
    else:
        predictions = kmeans_cluster(z, ks)
        readout_label = "KMeans"

    records = []
    for key, pred in predictions.items():
        seed_str, k_str = key.split("_")
        seed = int(seed_str)
        kk = int(k_str)
        m = metrics(labels, pred, edges)
        records.append(dict(
            section=section, method="LCAR", readout=readout_label, seed=seed, K=kk,
            primary=(kk == primary), n=len(labels),
            n_labeled=int(np.sum(labels != "")), **m,
        ))
    df = pd.DataFrame(records)
    df.to_csv(out_dir / "scores.csv", index=False)
    np.savez_compressed(out_dir / "predictions.npz", ids=ids, coords=xy,
                        reference=labels, **predictions)

    # Print summary.
    print(f"\n=== {section} ===")
    print(f"spots={diag['n_spots']}, primary_K={primary}, ks={ks}, readout={readout_label}")
    print(f"fraction_target_residual={diag['fraction_target_residual']:.4f}, "
          f"orthogonality_error={diag['orthogonality_error']:.2e}")
    for _, row in df.iterrows():
        print(f"  seed={row['seed']} K={int(row['K'])} "
              f"ARI={row.get('ARI', float('nan')):.4f} "
              f"NMI={row.get('NMI', float('nan')):.4f}")
    return df


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Minimal LCAR demo for one section.")
    ap.add_argument("data", type=Path, help="Path to frozen npz input.")
    ap.add_argument("--out", type=Path, required=True, help="Output directory.")
    ap.add_argument("--no-mclust", action="store_true", help="Use KMeans instead of mclust.")
    ap.add_argument("--rscript", default="Rscript", help="Path to Rscript executable.")
    ap.add_argument("--readout-R", dest="readout_r", default=None,
                    help="Path to readout.R (defaults to sibling readout.R).")
    ap.add_argument("--K", type=int, nargs="*", default=None, help="Cluster counts to evaluate.")
    args = ap.parse_args()

    run_section(args.data, args.out, use_mclust=not args.no_mclust,
                rscript=args.rscript, readout_r_path=args.readout_r, ks=args.K)
