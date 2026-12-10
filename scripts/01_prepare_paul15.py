"""Download, clean, run DPT pseudotime on Paul et al. (2015) mouse myeloid progenitors,
and export ready-to-use CSV/NPZ datasets + diagnostic plots for the group.

Usage:
    .venv/bin/python scripts/01_prepare_paul15.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
OUT_DIR = ROOT_DIR / "data" / "processed"
FIG_DIR = ROOT_DIR / "figures"

# 12 curated hematopoietic genes (all verified present in paul15).
# The first 6 form the core toggle-switch + lineage marker subset.
GENE_METADATA = [
    # Core 6 genes
    ("Gata1", True, "erythroid_tf", "Erythroid master TF; mutually represses Sfpi1 (PU.1)"),
    ("Sfpi1", True, "myeloid_tf", "Myeloid master TF (PU.1 / Spi1); mutually represses Gata1"),
    ("Klf1", True, "erythroid_tf", "Erythroid TF activated by Gata1; drives RBC maturation"),
    ("Cebpa", True, "myeloid_tf", "Myeloid/GMP TF; cooperates with Sfpi1"),
    ("Car2", True, "erythroid_marker", "Carbonic anhydrase 2; high-signal erythroid effector"),
    ("Mpo", True, "myeloid_marker", "Myeloperoxidase; high-signal myeloid effector"),
    # Extended 6 genes (total 12)
    ("Gata2", False, "progenitor_tf", "Early progenitor TF; repressed by Gata1 (GATA switch)"),
    ("Cd34", False, "progenitor_marker", "Classic HSPC marker; high in progenitors, decays on commitment"),
    ("Zfpm1", False, "erythroid_cofactor", "FOG1 cofactor of Gata1 in erythroid differentiation"),
    ("Epor", False, "erythroid_marker", "Erythropoietin receptor; erythroid maturation marker"),
    ("Irf8", False, "monocyte_tf", "Monocyte/DC lineage TF activated by Sfpi1"),
    ("Elane", False, "neutrophil_marker", "Neutrophil elastase; neutrophil/granulocyte effector"),
]

CURATED_GENES = [g[0] for g in GENE_METADATA]
CORE_6_GENES = [g[0] for g in GENE_METADATA if g[1]]

# Paul et al. (2015) cluster groupings
PROGENITOR_CLUSTERS = {"7MEP"}
ERYTHROID_CLUSTERS = {"6Ery", "5Ery", "4Ery", "3Ery", "2Ery", "1Ery"}
GMP_CLUSTERS = {"9GMP", "10GMP"}
MONOCYTE_CLUSTERS = {"14Mo", "15Mo"}
NEUTROPHIL_CLUSTERS = {"16Neu", "17Neu"}


def assign_lineage(cluster: str) -> str:
    if cluster in PROGENITOR_CLUSTERS:
        return "progenitor"
    if cluster in ERYTHROID_CLUSTERS:
        return "erythroid"
    if cluster in GMP_CLUSTERS:
        return "gmp"
    if cluster in MONOCYTE_CLUSTERS:
        return "monocyte"
    if cluster in NEUTROPHIL_CLUSTERS:
        return "neutrophil"
    return "other"


def make_branch_df(
    cells_df: pd.DataFrame,
    included_clusters: set[str],
    branch_name: str,
    seed: int = 42,
) -> pd.DataFrame:
    """Extract a single developmental branch, normalize pseudotime to [0, 1],
    and attach reproducible train/holdout splits."""
    sub = cells_df[cells_df["cluster"].isin(included_clusters)].copy()
    sub = sub.sort_values("dpt_pseudotime").reset_index(drop=True)

    # Min-max rescale branch pseudotime to [0, 1] for clean ODE time domain
    t_raw = sub["dpt_pseudotime"].to_numpy()
    t_min, t_max = np.percentile(t_raw, 0.5), np.percentile(t_raw, 99.5)
    t_norm = np.clip((t_raw - t_min) / max(t_max - t_min, 1e-8), 0.0, 1.0)
    sub["branch"] = branch_name
    sub["pseudotime"] = t_norm

    # Reproducible 80/20 random holdout split + mid-differentiation gap flag
    rng = np.random.default_rng(seed)
    is_holdout_random = rng.random(len(sub)) < 0.20
    is_holdout_window = (t_norm >= 0.40) & (t_norm <= 0.55)
    sub["is_holdout_random"] = is_holdout_random
    sub["is_holdout_window"] = is_holdout_window
    return sub


def make_binned_df(branch_df: pd.DataFrame, n_bins: int = 40) -> pd.DataFrame:
    """Compute equal-width pseudotime bin means and stds for visualization/reference."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_idx = np.clip(np.digitize(branch_df["pseudotime"].to_numpy(), edges) - 1, 0, n_bins - 1)

    rows = []
    for b in range(n_bins):
        mask = bin_idx == b
        if mask.sum() == 0:
            continue
        row = {"pseudotime": centers[b], "n_cells": int(mask.sum())}
        for g in CURATED_GENES:
            vals = branch_df.loc[mask, g].to_numpy()
            row[g] = float(vals.mean())
            row[f"{g}_std"] = float(vals.std())
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    sc.settings.datasetdir = str(RAW_DIR)
    sc.settings.verbosity = 1

    print("1. Loading Paul et al. (2015) dataset...")
    adata = sc.datasets.paul15()
    adata.X = adata.X.astype(np.float64)

    missing = [g for g in CURATED_GENES if g not in adata.var_names]
    if missing:
        raise ValueError(f"Curated genes missing from dataset: {missing}")

    print("2. Filtering, normalizing, and log-transforming...")
    # Keep all curated genes even if we filter very low-count background genes
    gene_counts = np.asarray((adata.X > 0).sum(axis=0)).ravel()
    keep_genes = (gene_counts >= 10) | adata.var_names.isin(CURATED_GENES)
    adata = adata[:, keep_genes].copy()

    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    # Save log-normalized expression of curated genes before HVG subsetting / scaling
    curated_expr = pd.DataFrame(
        adata[:, CURATED_GENES].X.toarray()
        if hasattr(adata[:, CURATED_GENES].X, "toarray")
        else np.asarray(adata[:, CURATED_GENES].X),
        index=adata.obs_names,
        columns=CURATED_GENES,
    )

    print("3. Computing PCA, neighbors, UMAP, PAGA, and Diffusion Pseudotime (DPT)...")
    adata_embed = adata.copy()
    sc.pp.highly_variable_genes(adata_embed, n_top_genes=1000)
    # Always include our curated panel in the embedding space
    adata_embed.var.loc[CURATED_GENES, "highly_variable"] = True
    adata_embed = adata_embed[:, adata_embed.var["highly_variable"]].copy()

    sc.pp.scale(adata_embed, max_value=10)
    sc.tl.pca(adata_embed, n_comps=20, random_state=42)
    sc.pp.neighbors(adata_embed, n_neighbors=15, n_pcs=20, random_state=42)
    sc.tl.diffmap(adata_embed, n_comps=15)
    sc.tl.umap(adata_embed, random_state=42)
    sc.tl.paga(adata_embed, groups="paul15_clusters")

    # Root selection: choose the progenitor cell in 7MEP with highest combined Cd34 + Gata2
    # expression (biologically grounded stem/progenitor root)
    mep_mask = adata_embed.obs["paul15_clusters"].to_numpy() == "7MEP"
    prog_score = curated_expr["Cd34"].to_numpy() + curated_expr["Gata2"].to_numpy()
    mep_indices = np.flatnonzero(mep_mask)
    root_idx = int(mep_indices[np.argmax(prog_score[mep_indices])])
    adata_embed.uns["iroot"] = root_idx
    print(f"   Selected root cell index={root_idx} (cluster=7MEP, Cd34+Gata2={prog_score[root_idx]:.2f})")

    sc.tl.dpt(adata_embed, n_dcs=10)

    # Assemble clean cell-level DataFrame
    cells_df = pd.DataFrame(
        {
            "cell_id": adata_embed.obs_names,
            "cluster": adata_embed.obs["paul15_clusters"].astype(str).to_numpy(),
            "dpt_pseudotime": adata_embed.obs["dpt_pseudotime"].to_numpy(),
            "umap_1": adata_embed.obsm["X_umap"][:, 0],
            "umap_2": adata_embed.obsm["X_umap"][:, 1],
        }
    )
    cells_df["lineage"] = cells_df["cluster"].map(assign_lineage)
    cells_df = pd.concat([cells_df.reset_index(drop=True), curated_expr.reset_index(drop=True)], axis=1)

    # Extract two main developmental branches
    erythroid_df = make_branch_df(
        cells_df,
        PROGENITOR_CLUSTERS | ERYTHROID_CLUSTERS,
        branch_name="erythroid",
        seed=42,
    )
    myeloid_df = make_branch_df(
        cells_df,
        PROGENITOR_CLUSTERS | GMP_CLUSTERS | MONOCYTE_CLUSTERS | NEUTROPHIL_CLUSTERS,
        branch_name="myeloid",
        seed=43,
    )

    ery_binned = make_binned_df(erythroid_df, n_bins=40)
    mye_binned = make_binned_df(myeloid_df, n_bins=40)

    # Save CSVs & gene metadata
    meta_df = pd.DataFrame(
        GENE_METADATA,
        columns=["gene", "core_6", "category", "biological_role"],
    )
    meta_df.to_csv(OUT_DIR / "gene_metadata.csv", index=False)
    cells_df.to_csv(OUT_DIR / "paul15_cells.csv", index=False)
    erythroid_df.to_csv(OUT_DIR / "branch_erythroid.csv", index=False)
    myeloid_df.to_csv(OUT_DIR / "branch_myeloid.csv", index=False)
    ery_binned.to_csv(OUT_DIR / "branch_erythroid_binned.csv", index=False)
    mye_binned.to_csv(OUT_DIR / "branch_myeloid_binned.csv", index=False)

    # Also save compact NPZ bundle for quick NumPy loading
    np.savez(
        OUT_DIR / "paul15_branches.npz",
        genes=np.array(CURATED_GENES),
        core_6_genes=np.array(CORE_6_GENES),
        t_erythroid=erythroid_df["pseudotime"].to_numpy(),
        X_erythroid=erythroid_df[CURATED_GENES].to_numpy(),
        holdout_random_erythroid=erythroid_df["is_holdout_random"].to_numpy(),
        holdout_window_erythroid=erythroid_df["is_holdout_window"].to_numpy(),
        t_myeloid=myeloid_df["pseudotime"].to_numpy(),
        X_myeloid=myeloid_df[CURATED_GENES].to_numpy(),
        holdout_random_myeloid=myeloid_df["is_holdout_random"].to_numpy(),
        holdout_window_myeloid=myeloid_df["is_holdout_window"].to_numpy(),
    )

    print("4. Generating diagnostic plots...")
    plot_overview(cells_df, root_idx)
    plot_branch_trajectories(erythroid_df, myeloid_df, ery_binned, mye_binned)

    # Print summary stats
    print("\n--- Summary ---")
    print(f"Total cells:      {len(cells_df)}")
    print(f"Erythroid branch: {len(erythroid_df)} cells (median DPT: 7MEP={erythroid_df.loc[erythroid_df['cluster']=='7MEP', 'pseudotime'].median():.2f} -> 1Ery={erythroid_df.loc[erythroid_df['cluster']=='1Ery', 'pseudotime'].median():.2f})")
    print(f"Myeloid branch:   {len(myeloid_df)} cells (median DPT: 7MEP={myeloid_df.loc[myeloid_df['cluster']=='7MEP', 'pseudotime'].median():.2f} -> 15Mo={myeloid_df.loc[myeloid_df['cluster']=='15Mo', 'pseudotime'].median():.2f}, 16Neu={myeloid_df.loc[myeloid_df['cluster']=='16Neu', 'pseudotime'].median():.2f})")
    print(f"Saved outputs to: {OUT_DIR}")


def plot_overview(cells_df: pd.DataFrame, root_idx: int) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150)

    # Panel 1: Lineage
    palette = {
        "progenitor": "#2ca02c",
        "erythroid": "#d62728",
        "gmp": "#ff7f0e",
        "monocyte": "#1f77b4",
        "neutrophil": "#9467bd",
        "other": "#cccccc",
    }
    for lin, color in palette.items():
        sub = cells_df[cells_df["lineage"] == lin]
        axes[0].scatter(sub["umap_1"], sub["umap_2"], s=8, alpha=0.75, label=lin, c=color)
    axes[0].scatter(
        cells_df.loc[root_idx, "umap_1"],
        cells_df.loc[root_idx, "umap_2"],
        s=90,
        c="black",
        marker="*",
        label="root (7MEP)",
        zorder=5,
    )
    axes[0].set_title("Paul15 Lineages (UMAP)")
    axes[0].legend(fontsize=8, frameon=True, loc="best")
    axes[0].set_xlabel("UMAP 1")
    axes[0].set_ylabel("UMAP 2")

    # Panel 2: DPT pseudotime
    sc_plot = axes[1].scatter(
        cells_df["umap_1"],
        cells_df["umap_2"],
        c=cells_df["dpt_pseudotime"],
        cmap="viridis",
        s=8,
        alpha=0.8,
    )
    plt.colorbar(sc_plot, ax=axes[1], label="DPT Pseudotime")
    axes[1].set_title("Diffusion Pseudotime (DPT)")
    axes[1].set_xlabel("UMAP 1")
    axes[1].set_ylabel("UMAP 2")

    # Panel 3: Gata1 - Sfpi1 (PU.1) axis
    axis_val = cells_df["Gata1"] - cells_df["Sfpi1"]
    sc2 = axes[2].scatter(
        cells_df["umap_1"],
        cells_df["umap_2"],
        c=axis_val,
        cmap="coolwarm",
        vmin=-2.5,
        vmax=2.5,
        s=8,
        alpha=0.8,
    )
    plt.colorbar(sc2, ax=axes[2], label="Gata1 - Sfpi1 (PU.1)")
    axes[2].set_title("Erythroid (Gata1) vs. Myeloid (Sfpi1)")
    axes[2].set_xlabel("UMAP 1")
    axes[2].set_ylabel("UMAP 2")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "paul15_overview.png", bbox_inches="tight")
    plt.close(fig)


def plot_branch_trajectories(
    erythroid_df: pd.DataFrame,
    myeloid_df: pd.DataFrame,
    ery_binned: pd.DataFrame,
    mye_binned: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(3, 4, figsize=(15, 9), dpi=150, sharex=True)
    axes = axes.ravel()

    for ax, gene in zip(axes, CURATED_GENES):
        ax.scatter(
            erythroid_df["pseudotime"],
            erythroid_df[gene],
            s=4,
            alpha=0.12,
            color="#d62728",
        )
        ax.scatter(
            myeloid_df["pseudotime"],
            myeloid_df[gene],
            s=4,
            alpha=0.12,
            color="#1f77b4",
        )
        ax.plot(
            ery_binned["pseudotime"],
            ery_binned[gene],
            color="#a50f15",
            lw=2.2,
            label="Erythroid",
        )
        ax.plot(
            mye_binned["pseudotime"],
            mye_binned[gene],
            color="#08519c",
            lw=2.2,
            label="Myeloid",
        )
        tag = " [core]" if gene in CORE_6_GENES else ""
        ax.set_title(f"{gene}{tag}", fontsize=10, fontweight="bold")
        ax.set_ylabel("log1p expr")

    for ax in axes[-4:]:
        ax.set_xlabel("Normalized Pseudotime")
    axes[0].legend(fontsize=8, loc="upper left")

    fig.suptitle("Paul15 Curated 12-Gene Panel Along Erythroid vs. Myeloid Pseudotime", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "paul15_trajectories.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
