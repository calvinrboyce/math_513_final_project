"""Generate the artificial (identical) twin experiment datasets for Math 513.

Uses the exact GRN ODE from the project proposal on the 6-gene core network:
    [Gata1, Sfpi1, Klf1, Cebpa, Car2, Mpo]

Simulates two bifurcating branches (erythroid vs. myeloid) from slightly
perturbed progenitor initial conditions using the SAME ground-truth regulatory
matrix W*, then generates:
    1. Clean dense ground-truth trajectories (twin_ground_truth.npz)
    2. Low-noise benchmark observations (twin_low_noise.csv)
    3. Realistic scRNA-seq-like observations with noise, dropout, and a sparse
       mid-differentiation window (twin_sc_noise.csv)

Usage:
    .venv/bin/python scripts/02_generate_twin_data.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hematopoiesis_da.ode_model import GRNParams, simulate_grn

ROOT_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT_DIR / "data" / "twin"
FIG_DIR = ROOT_DIR / "figures"

GENES = ["Gata1", "Sfpi1", "Klf1", "Cebpa", "Car2", "Mpo"]


def build_ground_truth_params() -> GRNParams:
    """Construct a biologically grounded 6-gene hematopoiesis toggle-switch GRN.

    Time domain is t in [0, 1] to match the normalized pseudotime of paul15.
    """
    # Indices: 0:Gata1, 1:Sfpi1, 2:Klf1, 3:Cebpa, 4:Car2, 5:Mpo
    # Chosen so alpha_i + sum_{W_ij < 0} W_ij > 0, guaranteeing x_i(t) >= 0 everywhere.
    alpha = np.array([4.0, 4.0, 1.5, 1.5, 0.3, 0.3], dtype=float)
    gamma = np.array([4.0, 4.0, 4.5, 4.5, 4.0, 4.0], dtype=float)

    W = np.zeros((6, 6), dtype=float)
    # Master TF toggle switch (mutual repression + self-activation)
    W[0, 0] = +7.0    # Gata1 -> Gata1
    W[0, 1] = -3.8    # Sfpi1 -| Gata1
    W[1, 1] = +7.0    # Sfpi1 -> Sfpi1
    W[1, 0] = -3.8    # Gata1 -| Sfpi1

    # Intermediate lineage TFs
    W[2, 0] = +9.0    # Gata1 -> Klf1
    W[2, 1] = -1.3    # Sfpi1 -| Klf1
    W[3, 1] = +9.0    # Sfpi1 -> Cebpa
    W[3, 0] = -1.3    # Gata1 -| Cebpa

    # Downstream effector markers
    W[4, 0] = +4.5    # Gata1 -> Car2
    W[4, 2] = +7.0    # Klf1  -> Car2
    W[5, 1] = +4.5    # Sfpi1 -> Mpo
    W[5, 3] = +7.0    # Cebpa -> Mpo

    return GRNParams(
        alpha=alpha,
        W=W,
        gamma=gamma,
        activation="sigmoid",
        slope=2.4,
        midpoint=1.35,
    )


def sample_uneven_times(
    rng: np.random.Generator,
    n_samples: int,
    sparse_middle: bool = False,
) -> np.ndarray:
    """Sample observation pseudotimes in [0, 1], optionally sparse in [0.35, 0.55]."""
    if not sparse_middle:
        t = rng.uniform(0.0, 1.0, size=n_samples)
    else:
        # Concentrate more cells near early progenitor and late mature states
        n_early = int(0.42 * n_samples)
        n_mid = int(0.10 * n_samples)
        n_late = n_samples - n_early - n_mid
        t = np.concatenate(
            [
                rng.uniform(0.0, 0.35, size=n_early),
                rng.uniform(0.35, 0.55, size=n_mid),
                rng.uniform(0.55, 1.0, size=n_late),
            ]
        )
    t = np.sort(t)
    t[0] = 0.0
    t[-1] = 1.0
    return t


def corrupt_observations(
    X_true: np.ndarray,
    rng: np.random.Generator,
    noise_std: float,
    dropout_prob: float,
) -> np.ndarray:
    """Add Gaussian measurement noise + random scRNA-seq dropout (zero inflation)."""
    Y = X_true + rng.normal(0.0, noise_std, size=X_true.shape)
    Y = np.maximum(Y, 0.0)
    if dropout_prob > 0.0:
        # Higher dropout probability at lower expression, averaging near dropout_prob
        p_drop = dropout_prob * np.exp(-0.35 * X_true)
        mask = rng.random(size=X_true.shape) < p_drop
        Y[mask] = 0.0
    return Y


def make_obs_df(
    branch: str,
    t: np.ndarray,
    Y: np.ndarray,
    X_true: np.ndarray,
    rng: np.random.Generator,
) -> pd.DataFrame:
    df = pd.DataFrame({"branch": branch, "pseudotime": t})
    for j, g in enumerate(GENES):
        df[g] = Y[:, j]
    for j, g in enumerate(GENES):
        df[f"{g}_true"] = X_true[:, j]
    df["is_holdout_random"] = rng.random(len(t)) < 0.20
    df["is_holdout_window"] = (t >= 0.40) & (t <= 0.55)
    return df


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    params = build_ground_truth_params()
    rng = np.random.default_rng(2026)

    # Slightly perturbed progenitor initial states around the bifurcation
    x0_ery = np.array([1.15, 0.85, 0.35, 0.35, 0.25, 0.25], dtype=float)
    x0_mye = np.array([0.85, 1.15, 0.35, 0.35, 0.25, 0.25], dtype=float)

    t_dense = np.linspace(0.0, 1.0, 201)
    X_dense_ery = simulate_grn(x0_ery, t_dense, params)
    X_dense_mye = simulate_grn(x0_mye, t_dense, params)

    # 1. Low-noise benchmark dataset (150 cells per branch, no dropout)
    t_low_ery = sample_uneven_times(rng, 150, sparse_middle=False)
    t_low_mye = sample_uneven_times(rng, 150, sparse_middle=False)
    X_low_ery = simulate_grn(x0_ery, t_low_ery, params)
    X_low_mye = simulate_grn(x0_mye, t_low_mye, params)
    Y_low_ery = corrupt_observations(X_low_ery, rng, noise_std=0.08, dropout_prob=0.0)
    Y_low_mye = corrupt_observations(X_low_mye, rng, noise_std=0.08, dropout_prob=0.0)
    df_low = pd.concat(
        [
            make_obs_df("erythroid", t_low_ery, Y_low_ery, X_low_ery, rng),
            make_obs_df("myeloid", t_low_mye, Y_low_mye, X_low_mye, rng),
        ],
        ignore_index=True,
    )
    df_low.to_csv(OUT_DIR / "twin_low_noise.csv", index=False)

    # 2. Realistic scRNA-seq noise regime (300 cells/branch, noise + dropout + sparse mid-window)
    t_sc_ery = sample_uneven_times(rng, 300, sparse_middle=True)
    t_sc_mye = sample_uneven_times(rng, 300, sparse_middle=True)
    X_sc_ery = simulate_grn(x0_ery, t_sc_ery, params)
    X_sc_mye = simulate_grn(x0_mye, t_sc_mye, params)
    Y_sc_ery = corrupt_observations(X_sc_ery, rng, noise_std=0.25, dropout_prob=0.30)
    Y_sc_mye = corrupt_observations(X_sc_mye, rng, noise_std=0.25, dropout_prob=0.30)
    df_sc = pd.concat(
        [
            make_obs_df("erythroid", t_sc_ery, Y_sc_ery, X_sc_ery, rng),
            make_obs_df("myeloid", t_sc_mye, Y_sc_mye, X_sc_mye, rng),
        ],
        ignore_index=True,
    )
    df_sc.to_csv(OUT_DIR / "twin_sc_noise.csv", index=False)

    # Save exact ground-truth parameters and dense nature runs
    np.savez(
        OUT_DIR / "twin_ground_truth.npz",
        genes=np.array(GENES),
        alpha=params.alpha,
        W=params.W,
        gamma=params.gamma,
        activation=params.activation,
        slope=params.slope,
        midpoint=params.midpoint,
        x0_erythroid=x0_ery,
        x0_myeloid=x0_mye,
        t_dense=t_dense,
        X_dense_erythroid=X_dense_ery,
        X_dense_myeloid=X_dense_mye,
    )

    # Diagnostic figure
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), dpi=150, sharex=True)
    axes = axes.ravel()
    for j, (ax, g) in enumerate(zip(axes, GENES)):
        ax.scatter(t_sc_ery, Y_sc_ery[:, j], s=8, alpha=0.28, color="#d62728", label="Ery obs (sc noise)")
        ax.scatter(t_sc_mye, Y_sc_mye[:, j], s=8, alpha=0.28, color="#1f77b4", label="Mye obs (sc noise)")
        ax.plot(t_dense, X_dense_ery[:, j], color="#a50f15", lw=2.2, label="Ery true ODE")
        ax.plot(t_dense, X_dense_mye[:, j], color="#08519c", lw=2.2, label="Mye true ODE")
        ax.axvspan(0.35, 0.55, color="gray", alpha=0.10)
        ax.set_title(g, fontweight="bold")
        ax.set_ylabel("Expression")
    for ax in axes[-3:]:
        ax.set_xlabel("Pseudotime t")
    axes[0].legend(fontsize=7.5, loc="upper left")
    fig.suptitle("Artificial Twin Experiment: True GRN ODE vs. Corrupted scRNA-seq Observations", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "twin_experiment.png", bbox_inches="tight")
    plt.close(fig)

    print("Twin experiment generated successfully.")
    print(f"  End states (Erythroid): {np.round(X_dense_ery[-1], 2)}")
    print(f"  End states (Myeloid):   {np.round(X_dense_mye[-1], 2)}")
    print(f"  Saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
