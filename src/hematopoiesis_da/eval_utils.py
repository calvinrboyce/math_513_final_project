"""Shared data loaders, holdout evaluation metrics, and plotting utilities
for comparing Adjoint Parameter Estimation, Augmented EnKF, and Weak SINDy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hematopoiesis_da.ode_model import GRNParams, simulate_grn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TWIN_DIR = PROJECT_ROOT / "data" / "twin"

# Known biological interactions in mouse hematopoiesis (source_gene, target_gene, expected_sign)
KNOWN_BIOLOGY_EDGES: list[tuple[str, str, int, str]] = [
    ("Sfpi1", "Gata1", -1, "PU.1 represses Gata1 (toggle switch)"),
    ("Gata1", "Sfpi1", -1, "Gata1 represses PU.1 (toggle switch)"),
    ("Gata1", "Klf1", +1, "Gata1 activates Klf1 (erythroid)"),
    ("Gata1", "Car2", +1, "Gata1 activates Car2 (erythroid)"),
    ("Sfpi1", "Cebpa", +1, "PU.1 activates Cebpa (myeloid)"),
    ("Sfpi1", "Mpo", +1, "PU.1 activates Mpo (myeloid)"),
    ("Gata1", "Gata2", -1, "Gata1 represses Gata2 (GATA switch)"),
    ("Gata1", "Zfpm1", +1, "Gata1 activates Zfpm1/FOG1 (erythroid)"),
    ("Gata1", "Epor", +1, "Gata1 activates Epor (erythroid)"),
    ("Sfpi1", "Irf8", +1, "PU.1 activates Irf8 (monocyte/DC)"),
    ("Sfpi1", "Elane", +1, "PU.1 activates Elane (neutrophil)"),
]


def load_twin_dataset(
    regime: Literal["low_noise", "sc_noise"] = "low_noise",
) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    """Load the synthetic twin-experiment dataset and ground-truth parameters.

    Returns:
        gt: dict with keys 'genes', 'params' (GRNParams), 'x0_erythroid',
            'x0_myeloid', 't_dense', 'X_dense_erythroid', 'X_dense_myeloid'.
        branches: dict with keys 'erythroid' and 'myeloid', each containing
            't', 'Y', 'X_true', 'holdout_random', 'holdout_window'.
    """
    gt_npz = np.load(TWIN_DIR / "twin_ground_truth.npz", allow_pickle=True)
    genes = [str(g) for g in gt_npz["genes"]]
    gt_params = GRNParams(
        alpha=gt_npz["alpha"].astype(float),
        W=gt_npz["W"].astype(float),
        gamma=gt_npz["gamma"].astype(float),
        activation=str(gt_npz["activation"]),
        slope=float(gt_npz["slope"]),
        midpoint=float(gt_npz["midpoint"]),
    )
    gt = {
        "genes": genes,
        "params": gt_params,
        "x0_erythroid": gt_npz["x0_erythroid"].astype(float),
        "x0_myeloid": gt_npz["x0_myeloid"].astype(float),
        "t_dense": gt_npz["t_dense"].astype(float),
        "X_dense_erythroid": gt_npz["X_dense_erythroid"].astype(float),
        "X_dense_myeloid": gt_npz["X_dense_myeloid"].astype(float),
    }

    csv_path = TWIN_DIR / f"twin_{regime}.csv"
    df = pd.read_csv(csv_path)
    branches: dict[str, dict[str, np.ndarray]] = {}
    for branch in ("erythroid", "myeloid"):
        sub = df[df["branch"] == branch].sort_values("pseudotime")
        branches[branch] = {
            "t": sub["pseudotime"].to_numpy(dtype=float),
            "Y": sub[genes].to_numpy(dtype=float),
            "X_true": sub[[f"{g}_true" for g in genes]].to_numpy(dtype=float),
            "holdout_random": sub["is_holdout_random"].to_numpy(dtype=bool),
            "holdout_window": sub["is_holdout_window"].to_numpy(dtype=bool),
        }
    return gt, branches


def load_paul15_dataset(
    n_genes: Literal[6, 12] = 6,
) -> tuple[list[str], dict[str, dict[str, np.ndarray]]]:
    """Load the processed Paul et al. (2015) hematopoiesis branches.

    Args:
        n_genes: 6 for the core toggle-switch subset, or 12 for the full panel.

    Returns:
        genes: list of gene names of length n_genes.
        branches: dict with keys 'erythroid' and 'myeloid', each containing
            't', 'Y', 'holdout_random', 'holdout_window', 't_binned', 'Y_binned',
            and 'x0_init' (mean expression of early cells t < 0.08).
    """
    npz = np.load(PROCESSED_DIR / "paul15_branches.npz", allow_pickle=True)
    all_genes = [str(g) for g in npz["genes"]]
    if n_genes == 6:
        genes = [str(g) for g in npz["core_6_genes"]]
    elif n_genes == 12:
        genes = all_genes
    else:
        raise ValueError("n_genes must be 6 or 12.")

    branches: dict[str, dict[str, np.ndarray]] = {}
    for branch in ("erythroid", "myeloid"):
        t = npz[f"t_{branch}"].astype(float)
        Y = npz[f"X_{branch}"][:, :n_genes].astype(float)
        binned_df = pd.read_csv(PROCESSED_DIR / f"branch_{branch}_binned.csv")
        early_mask = t <= 0.08
        x0_init = Y[early_mask].mean(axis=0) if early_mask.any() else Y[:10].mean(axis=0)
        branches[branch] = {
            "t": t,
            "Y": Y,
            "holdout_random": npz[f"holdout_random_{branch}"].astype(bool),
            "holdout_window": npz[f"holdout_window_{branch}"].astype(bool),
            "t_binned": binned_df["pseudotime"].to_numpy(dtype=float),
            "Y_binned": binned_df[genes].to_numpy(dtype=float),
            "x0_init": x0_init,
        }
    return genes, branches


def evaluate_twin_fit(
    params_hat: GRNParams,
    gt: dict[str, Any],
    branches: dict[str, dict[str, np.ndarray]],
    title: str = "Twin Experiment Evaluation",
) -> dict[str, float]:
    """Compare learned GRNParams against ground truth on the twin experiment."""
    genes = gt["genes"]
    p_true: GRNParams = gt["params"]

    w_rmse = float(np.sqrt(np.mean((params_hat.W - p_true.W) ** 2)))
    alpha_rmse = float(np.sqrt(np.mean((params_hat.alpha - p_true.alpha) ** 2)))
    gamma_rmse = float(np.sqrt(np.mean((params_hat.gamma - p_true.gamma) ** 2)))

    nz_mask = np.abs(p_true.W) > 1e-8
    sign_acc = float(np.mean(np.sign(params_hat.W[nz_mask]) == np.sign(p_true.W[nz_mask])))

    t_dense = gt["t_dense"]
    X_hat_ery = simulate_grn(gt["x0_erythroid"], t_dense, params_hat)
    X_hat_mye = simulate_grn(gt["x0_myeloid"], t_dense, params_hat)
    traj_rmse = float(
        np.sqrt(
            0.5
            * (
                np.mean((X_hat_ery - gt["X_dense_erythroid"]) ** 2)
                + np.mean((X_hat_mye - gt["X_dense_myeloid"]) ** 2)
            )
        )
    )

    metrics = {
        "W_rmse": w_rmse,
        "alpha_rmse": alpha_rmse,
        "gamma_rmse": gamma_rmse,
        "W_nonzero_sign_acc": sign_acc,
        "trajectory_rmse": traj_rmse,
    }
    print(f"=== {title} ===")
    for k, v in metrics.items():
        print(f"  {k:20s}: {v:.4f}")

    # Plot W_true vs W_hat
    vmax = float(max(np.abs(p_true.W).max(), np.abs(params_hat.W).max(), 1e-3))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=130)
    for ax, mat, label in zip(axes, [p_true.W, params_hat.W], ["True W*", "Estimated W_hat"]):
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_xticks(range(len(genes)), genes, rotation=45, ha="right")
        ax.set_yticks(range(len(genes)), genes)
        ax.set_xlabel("Regulator gene j")
        ax.set_ylabel("Target gene i")
        ax.set_title(label)
        plt.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(title)
    fig.text(
        0.5, 0.025,
        "Color bars indicate simulated RNA abundance units per unit of normalized pseudotime.",
        ha="center", va="bottom", fontsize=9, color="0.25",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    plt.show()

    # Plot trajectories
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.2), dpi=130, sharex=True)
    for j, (ax, g) in enumerate(zip(axes.ravel(), genes)):
        ax.scatter(branches["erythroid"]["t"], branches["erythroid"]["Y"][:, j], s=6, alpha=0.2, color="#d62728")
        ax.scatter(branches["myeloid"]["t"], branches["myeloid"]["Y"][:, j], s=6, alpha=0.2, color="#1f77b4")
        ax.plot(t_dense, gt["X_dense_erythroid"][:, j], color="#a50f15", lw=2.0, ls="--", label="Erythroid true")
        ax.plot(t_dense, X_hat_ery[:, j], color="#d62728", lw=2.0, label="Erythroid fit")
        ax.plot(t_dense, gt["X_dense_myeloid"][:, j], color="#08519c", lw=2.0, ls="--", label="Myeloid true")
        ax.plot(t_dense, X_hat_mye[:, j], color="#1f77b4", lw=2.0, label="Myeloid fit")
        ax.set_title(g, fontweight="bold")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0.94), ncol=4, fontsize=9, frameon=False)
    fig.suptitle(f"{title} — Trajectory Fit")
    fig.supxlabel("Normalized pseudotime", fontsize=11)
    fig.supylabel("Simulated RNA abundance (arbitrary units)", x=0.014, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    plt.show()

    return metrics


def evaluate_real_fit(
    params_hat: GRNParams,
    genes: list[str],
    branches: dict[str, dict[str, np.ndarray]],
    x0_dict: dict[str, np.ndarray] | None = None,
    title: str = "Paul15 Real Data Evaluation",
) -> dict[str, float]:
    """Evaluate learned GRNParams on held-out paul15 cells and check known biology."""
    t_dense = np.linspace(0.0, 1.0, 201)
    preds_dense: dict[str, np.ndarray] = {}
    rmses_rand, rmses_win, rmses_bin = [], [], []

    for branch in ("erythroid", "myeloid"):
        b = branches[branch]
        x0 = b["x0_init"] if x0_dict is None else x0_dict[branch]
        X_dense = simulate_grn(x0, t_dense, params_hat)
        preds_dense[branch] = X_dense

        # Interpolate ODE curve onto cell pseudotimes for holdout scoring
        X_at_cells = np.column_stack(
            [np.interp(b["t"], t_dense, X_dense[:, j]) for j in range(len(genes))]
        )
        X_at_bins = np.column_stack(
            [np.interp(b["t_binned"], t_dense, X_dense[:, j]) for j in range(len(genes))]
        )

        m_rand = b["holdout_random"]
        m_win = b["holdout_window"]
        rmses_rand.append(float(np.sqrt(np.mean((X_at_cells[m_rand] - b["Y"][m_rand]) ** 2))))
        rmses_win.append(float(np.sqrt(np.mean((X_at_cells[m_win] - b["Y"][m_win]) ** 2))))
        rmses_bin.append(float(np.sqrt(np.mean((X_at_bins - b["Y_binned"]) ** 2))))

    metrics = {
        "holdout_random_rmse": float(np.mean(rmses_rand)),
        "holdout_window_rmse": float(np.mean(rmses_win)),
        "binned_trend_rmse": float(np.mean(rmses_bin)),
    }
    print(f"=== {title} ===")
    for k, v in metrics.items():
        print(f"  {k:22s}: {v:.4f}")

    # Biological sanity check on W_hat
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    print("\nBiological Sanity Check (W[target, regulator]):")
    matches, total = 0, 0
    for src, dst, exp_sign, desc in KNOWN_BIOLOGY_EDGES:
        if src in gene_to_idx and dst in gene_to_idx:
            val = float(params_hat.W[gene_to_idx[dst], gene_to_idx[src]])
            ok = (val > 0 and exp_sign > 0) or (val < 0 and exp_sign < 0)
            matches += int(ok)
            total += 1
            status = "MATCH" if ok else "miss "
            sign_str = "+" if exp_sign > 0 else "-"
            print(f"  [{status}] {src:6s} -> {dst:6s} | learned={val:+7.3f} (expected {sign_str}) | {desc}")
    if total > 0:
        print(f"  Known-edge sign agreement: {matches}/{total} ({matches / total:.0%})")
        metrics["biology_sign_acc"] = matches / total

    # Plot learned W heatmap
    vmax = float(max(np.abs(params_hat.W).max(), 1e-3))
    fig, ax = plt.subplots(figsize=(0.55 * len(genes) + 2.5, 0.5 * len(genes) + 2.0), dpi=130)
    im = ax.imshow(params_hat.W, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(genes)), genes, rotation=45, ha="right")
    ax.set_yticks(range(len(genes)), genes)
    ax.set_xlabel("Regulator gene j")
    ax.set_ylabel("Target gene i")
    ax.set_title(f"{title} — Learned Regulatory Matrix W")
    plt.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    plt.show()

    # Plot trajectories vs binned trends
    ncols = 3 if len(genes) <= 6 else 4
    nrows = int(np.ceil(len(genes) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.8 * ncols, 2.8 * nrows), dpi=130, sharex=True)
    for j, (ax, g) in enumerate(zip(axes.ravel(), genes)):
        ax.scatter(branches["erythroid"]["t"], branches["erythroid"]["Y"][:, j], s=3, alpha=0.08, color="#d62728")
        ax.scatter(branches["myeloid"]["t"], branches["myeloid"]["Y"][:, j], s=3, alpha=0.08, color="#1f77b4")
        ax.plot(branches["erythroid"]["t_binned"], branches["erythroid"]["Y_binned"][:, j], color="#a50f15", lw=1.6, ls="--", label="Ery binned")
        ax.plot(t_dense, preds_dense["erythroid"][:, j], color="#d62728", lw=2.2, label="Ery ODE fit")
        ax.plot(branches["myeloid"]["t_binned"], branches["myeloid"]["Y_binned"][:, j], color="#08519c", lw=1.6, ls="--", label="Mye binned")
        ax.plot(t_dense, preds_dense["myeloid"][:, j], color="#1f77b4", lw=2.2, label="Mye ODE fit")
        ax.set_title(g, fontweight="bold")
    axes.ravel()[0].legend(fontsize=7.5)
    fig.suptitle(f"{title} — ODE Fit vs. Single-Cell & Binned Trends")
    fig.tight_layout()
    plt.show()

    return metrics
