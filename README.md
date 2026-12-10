# Math 513 Final Project: Data Assimilation for Hematopoietic Differentiation

**Team:** Calvin Boyce, Ethan Smith, Eric Thomas  
**Dataset:** Paul et al. (2015) Mouse Bone Marrow Myeloid Progenitors (`paul15`, 2,730 single cells)  
**Goal:** Learn gene regulatory network (GRN) dynamics and denoise single-cell differentiation trajectories along pseudotime using three complementary approaches:
1. **Adjoint-based Parameter Estimation** (least-squares ODE-constrained optimization via the adjoint ODE)
2. **Augmented Ensemble Kalman Filter (EnKF)** (joint state denoising + online parameter estimation + uncertainty quantification)
3. **Weak SINDy (WSINDy)** (integral-form sparse system identification without differentiating noisy single-cell data)

---

## Quick Start

```bash
# 1. Install dependencies into .venv using uv
uv sync

# 2. (Optional) Re-run data preparation and twin-experiment generation
uv run python scripts/01_prepare_paul15.py
uv run python scripts/02_generate_twin_data.py
```

All processed datasets are exported as plain `.csv` and `.npz` files — **no Scanpy or bioinformatics libraries are required** to build and test the assimilation / system-ID methods.

---

## Repository Structure

```text
.
├── pyproject.toml                  # uv environment & dependencies
├── src/hematopoiesis_da/
│   ├── ode_model.py                # Shared GRN ODE, activation fn, Jacobian, and RK45 simulator
│   └── eval_utils.py               # Shared data loaders, holdout metrics, biology check, & plots
├── notebooks/
│   ├── 01_adjoint_parameter_estimation.ipynb  # Adjoint ODE gradient + L-BFGS-B parameter estimation
│   ├── 02_augmented_enkf.ipynb                # Augmented EnKF (joint state + parameter estimation)
│   └── 03_weak_sindy.ipynb                    # Weak SINDy (integral-form sparse GRN discovery)
├── scripts/
│   ├── 01_prepare_paul15.py        # Downloads paul15, runs QC + DPT pseudotime, exports branches
│   └── 02_generate_twin_data.py    # Generates synthetic identical-twin benchmark datasets
├── data/
│   ├── processed/                  # Ready-to-use real biological data (CSV + NPZ)
│   │   ├── branch_erythroid.csv        # 1,262 cells: 7MEP -> 1Ery, sorted by pseudotime in [0, 1]
│   │   ├── branch_myeloid.csv          # 1,128 cells: 7MEP -> GMP -> Monocytes/Neutrophils
│   │   ├── branch_erythroid_binned.csv # 40-bin mean/std reference curve (for plotting)
│   │   ├── branch_myeloid_binned.csv   # 40-bin mean/std reference curve (for plotting)
│   │   ├── paul15_branches.npz         # NumPy bundle of both branches + holdout masks
│   │   ├── paul15_cells.csv            # All 2,730 cells with UMAP, cluster, lineage, DPT
│   │   └── gene_metadata.csv           # 12 curated genes + biological roles
│   └── twin/                       # Artificial (identical) twin experiment datasets
│       ├── twin_ground_truth.npz       # Exact alpha*, W*, gamma*, x0, and dense nature runs
│       ├── twin_low_noise.csv          # Easy benchmark: 150 cells/branch, sigma=0.08, no dropout
│       └── twin_sc_noise.csv           # Realistic scRNA-seq: 300 cells/branch, noise + dropout + sparse gap
└── figures/
    ├── paul15_overview.png         # UMAP colored by lineage, DPT pseudotime, and Gata1 - Sfpi1
    ├── paul15_trajectories.png     # 12 curated genes along erythroid vs. myeloid pseudotime
    └── twin_experiment.png         # Ground-truth ODE vs. corrupted twin observations
```

---

## Shared Dynamical Model (`src/hematopoiesis_da/ode_model.py`)

For $n$ genes with expression vector $x(t) \in \mathbb{R}^n$ over normalized pseudotime $t \in [0, 1]$:

$$\frac{dx_i}{dt} = \alpha_i + \sum_{j=1}^{n} W_{ij}\,\sigma(x_j) - \gamma_i x_i$$

- $\alpha_i$: basal transcription rate of gene $i$
- $W_{ij}$: regulatory weight from gene $j \to i$ ($>0$ activation, $<0$ repression)
- $\sigma(x) = \frac{1}{1 + \exp(-s(x - c))}$: smooth saturating activation function (logistic sigmoid by default; Hill function also available)
- $\gamma_i > 0$: mRNA degradation rate of gene $i$

`ode_model.py` provides `GRNParams`, `grn_rhs`, `grn_jacobian_x`, `activation_fn`, `activation_deriv`, and `simulate_grn`.

---

## Loading Data in Python

### 1. Twin Experiment (Start Here!)

```python
import numpy as np
import pandas as pd

# Ground-truth parameters and dense nature runs
gt = np.load("data/twin/twin_ground_truth.npz", allow_pickle=True)
genes = list(gt["genes"])     # ['Gata1', 'Sfpi1', 'Klf1', 'Cebpa', 'Car2', 'Mpo']
W_true = gt["W"]              # shape (6, 6)
alpha_true = gt["alpha"]      # shape (6,)
gamma_true = gt["gamma"]      # shape (6,)

# Corrupted observations (switch to twin_low_noise.csv for initial debugging)
df = pd.read_csv("data/twin/twin_sc_noise.csv")
ery = df[df["branch"] == "erythroid"]
t_obs = ery["pseudotime"].to_numpy()
Y_obs = ery[genes].to_numpy()  # shape (N, 6)
```

### 2. Real Bone Marrow Data (`paul15`)

```python
import numpy as np

data = np.load("data/processed/paul15_branches.npz", allow_pickle=True)
genes_12 = list(data["genes"])         # full 12-gene panel
genes_6  = list(data["core_6_genes"])  # core 6-gene toggle-switch subset

# Erythroid branch (use :6 for the 6-gene core, or all 12 columns)
t_ery = data["t_erythroid"]
X_ery = data["X_erythroid"][:, :6]
holdout_rand = data["holdout_random_erythroid"]   # 20% random cell holdout
holdout_win  = data["holdout_window_erythroid"]   # mid-differentiation gap [0.40, 0.55]
```

---

## Biological Cheat Sheet (What the Learned $W$ Should Match)

In mouse hematopoiesis (`paul15`), multipotent progenitors (`7MEP`) bifurcate into **Erythroid** (red blood cell) and **Myeloid** (monocyte / neutrophil) lineages. Note that `Sfpi1` is the mouse gene symbol for **PU.1 / Spi1**.

| Gene | Core 6? | Lineage / Role | Known Regulatory Relationships |
| :--- | :---: | :--- | :--- |
| `Gata1` | Yes | Erythroid master TF | Mutually represses `Sfpi1`; activates `Klf1`, `Car2`, `Zfpm1`, `Epor`; represses `Gata2` |
| `Sfpi1` | Yes | Myeloid master TF (PU.1) | Mutually represses `Gata1`; activates `Cebpa`, `Irf8`, `Mpo`, `Elane` |
| `Klf1` | Yes | Erythroid TF | Activated by `Gata1`; drives erythroid maturation |
| `Cebpa` | Yes | Myeloid / GMP TF | Cooperates with `Sfpi1`; drives granulocyte/monocyte fate |
| `Car2` | Yes | Erythroid effector | Strongly upregulated along erythroid branch |
| `Mpo` | Yes | Myeloid effector | Strongly upregulated along myeloid branch |
| `Gata2` | No | Progenitor TF | High at $t=0$, repressed by `Gata1` as cells commit (the GATA switch) |
| `Cd34` | No | Progenitor marker | High in early progenitors/GMPs, turns off in mature cells |
| `Zfpm1` | No | Erythroid cofactor (FOG1) | Partner of `Gata1`; rises on erythroid branch |
| `Epor` | No | Erythroid receptor | Erythropoietin receptor; rises on erythroid branch |
| `Irf8` | No | Monocyte/DC TF | Activated by `Sfpi1`; peaks in monocyte differentiation |
| `Elane` | No | Neutrophil effector | Surges late in neutrophil differentiation |
