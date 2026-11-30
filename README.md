# Exoplanet Characterization Using NASA Exoplanet Archive Data

**Comparative Performance Analysis of Supervised and Unsupervised Machine Learning Algorithms**

An end-to-end machine learning study comparing classification, regression, regularization, and unsupervised clustering algorithms on **5,250 confirmed exoplanets** from the NASA Exoplanet Archive (`1992–2023`).

---

## Table of Contents
- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Problem Statements](#problem-statements)
- [Preprocessing & Leakage Prevention](#preprocessing--leakage-prevention)
- [Key Results](#key-results)
- [Repository Structure](#repository-structure)
- [How to Run](#how-to-run)
- [Limitations](#limitations)
- [References](#references)

---

## Project Overview

In observational astronomy, planetary mass and radius are often expensive or unavailable to measure directly, whereas orbital parameters and host-star brightness are recorded routinely by transit and radial-velocity surveys. This project evaluates how well machine learning models can characterize exoplanets across three complementary tasks:

1. **Multi-Class Classification:** Predict `planet_type` (`Gas Giant`, `Neptune-like`, `Super Earth`, `Terrestrial`) strictly from observational and orbital features—without mass or radius leakage.
2. **Regression & Ablation Study:** Predict `log10(radius_earth)` (and back-transformed Earth radii) using observational/orbital features alone (**Feature Set A**) versus adding `log10(mass_earth)` (**Feature Set B**), alongside an L1 (Lasso) vs. L2 (Ridge) regularization study.
3. **Unsupervised Clustering:** Apply **K-Means** (`K = 2..10`) on four standardized physical properties to discover natural exoplanet populations without labels, then evaluate alignment post-hoc against `planet_type` using the Adjusted Rand Index (ARI).

---

## Dataset

- **File:** `exoplanets_data.csv` (`5,250` rows × `13` columns, `0` duplicate rows)
- **Kaggle Mirror:** [NASA Exoplanets Dataset](https://www.kaggle.com/datasets/adityamishraml/nasaexoplanets) (compiled by Aditya Mishra)
- **Original Archive:** [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu) (Akeson et al., 2013)

### Key Data Characteristics
- **Mixed Units:** `mass_multiplier` and `radius_multiplier` are reported relative to either Earth or Jupiter (`mass_wrt`, `radius_wrt`). All values are standardized to Earth units (`1 Jupiter mass = 317.8 Earth masses`, `1 Jupiter radius = 11.209 Earth radii`).
- **Orbital Period Unit:** Median `orbital_period` is `0.0345`, corresponding to `12.60` days if expressed in **years** (consistent with transit-discovered hot Jupiters).
- **Missing Values:** `orbital_radius` (`289`, `5.50%`), `stellar_magnitude` (`161`, `3.07%`), `mass_multiplier`/`mass_wrt` (`23`, `0.44%`), `distance` (`17`, `0.32%`), and `radius_multiplier`/`radius_wrt` (`17`, `0.32%`).
- **Class Imbalance:** `Neptune-like` (`1,825`), `Gas Giant` (`1,630`), `Super Earth` (`1,595`), `Terrestrial` (`195`, `3.7%`), and `Unknown` (`5`, dropped).
- **Invalid Values & Skew:** `3` rows have negative `eccentricity` (`-0.08`, `-0.13`, `-0.52`), which are clipped to `0.0`. Mass, radius, orbital radius, and orbital period span 5+ orders of magnitude and are `log10`-transformed.

---

## Problem Statements

| Task | Target | Input Features | Excluded (Leakage Prevention) | Split & CV |
| :--- | :--- | :--- | :--- | :--- |
| **Classification** | `planet_type` (4 classes) | `distance`, `stellar_magnitude`, `discovery_year`, `log_orbital_radius`, `log_orbital_period`, `eccentricity`, `detection_method` (one-hot) | `mass_earth`, `radius_earth`, `name` | 80/20 Stratified (`4,196` train / `1,049` test), 5-fold `StratifiedKFold` (`f1_macro`) |
| **Regression (Set A)** | `log_radius_earth` (back-transformed to R⊕) | Same 7 observational/orbital features as classification | `planet_type`, `name`, `mass_earth` | 80/20 (`4,186` train / `1,047` test), 5-fold `KFold` (`r2`) |
| **Regression (Set B)** | `log_radius_earth` | Set A + `log_mass_earth` | `planet_type`, `name` | Same 80/20 split, 5-fold `KFold` (`r2`) |
| **Clustering** | Unsupervised (`K = 2..10`) | `log_mass_earth`, `log_radius_earth`, `log_orbital_radius`, `log_orbital_period` | `planet_type` (post-hoc ARI only) | Full cleaned dataset (`5,245` rows) |

---

## Preprocessing & Leakage Prevention

1. **Deterministic Cleaning (Pre-Split):** Convert mass/radius to Earth units, drop `5` `Unknown` `planet_type` rows (`5,245` remaining), clip `3` negative eccentricities to `0.0`, group `7` rare `detection_method` categories (`<= 24` rows each) into `Other`, and apply `log10` transforms.
2. **Pipeline Encapsulation:** All `SimpleImputer` (median for numeric, most-frequent for categorical), `StandardScaler`, and `OneHotEncoder` steps are fit **strictly on training folds** inside `scikit-learn` `ColumnTransformer` + `Pipeline` objects.
3. **Model-Specific Scaling:** `StandardScaler` is applied for Logistic Regression, KNN, Linear/RBF SVM, Linear/Ridge/Lasso Regression, and K-Means, while Decision Trees and Random Forests use unscaled imputed features.
4. **Reproducibility:** `random_state=42` is pinned across all splits, CV folds, and estimators.

---

## Key Results

### 1. Classification (`planet_type`, Test Set `n = 1,049`)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | ROC-AUC (OvR) | Terrestrial Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **0.6492** | **0.5702** | 0.5972 | **0.5776** | **0.8447** | 0.4103 |
| **SVM (RBF)** | 0.6101 | 0.5528 | **0.6239** | 0.5612 | 0.8424 | **0.6667** |
| **K-Nearest Neighbours** | 0.6425 | 0.5520 | 0.5228 | 0.5303 | 0.7856 | 0.1026 |
| **Decision Tree (CART)** | 0.5834 | 0.5006 | 0.5173 | 0.5053 | 0.7034 | 0.2821 |
| **SVM (Linear)** | 0.4852 | 0.4937 | 0.5293 | 0.4451 | 0.7779 | 0.6923 |
| **Logistic Regression** | 0.4814 | 0.4821 | 0.5032 | 0.4368 | 0.7518 | 0.5897 |

- **Takeaway:** Non-linear models outperform linear baselines by >13 Macro F1 points. Random Forest achieves the best overall Macro F1 (`0.5776`), while `class_weight='balanced'` in SVM (RBF) achieves strong minority-class `Terrestrial` recall (`0.6667`).

### 2. Regression (`log10(radius_earth)`, Test Set `n = 1,047`)

| Model | Set A R² (log10) | Set A MAE (R⊕) | Set B R² (log10) | Set B MAE (R⊕) |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest Regressor** | **0.6830** | **1.71** | **0.9447** | **0.54** |
| **Decision Tree Regressor** | 0.6098 | 1.85 | 0.9275 | 0.68 |
| **Linear Regression (OLS)** | 0.3700 | 3.00 | 0.8563 | 1.90 |
| **Lasso (L1)** | 0.3695 | 3.00 | 0.8562 | 1.90 |
| **Ridge (L2)** | 0.3686 | 3.00 | 0.8561 | 1.90 |

- **Regularization Study:** On Set A, Ridge and Lasso match OLS (`R² ≈ 0.3700`) without improvement because the 11-feature linear model suffers from non-linear underfitting rather than high-variance overfitting.
- **Mass–Radius Ablation:** Adding `log_mass_earth` in Set B boosts Random Forest `R²` from `0.6830` to `0.9447` and reduces Earth-scale MAE from `1.71` to `0.54 R⊕`.

### 3. K-Means Clustering (`K = 2..10`, `n = 5,245`)

- **Optimal `K = 3` (Elbow + Silhouette Balance):** Inertia drops `41.2%` from `K=2` (`10,123.83`) to `K=3` (`5,948.11`) while Silhouette stays high (`0.5472` vs. `0.5672` at `K=2`), and post-hoc ARI rises from `0.1352` to `0.3540`.
- **Three Discovered Regimes:**
  - **Cluster 0 (`n = 833`):** Hot Jupiters (`mean 246.16 M⊕, 11.99 R⊕, 0.062 AU`, `764/833` Gas Giants).
  - **Cluster 1 (`n = 904`):** Cold / Wide-Orbit Gas Giants (`mean 649.06 M⊕, 11.75 R⊕, 2.516 AU`, `840/904` Gas Giants).
  - **Cluster 2 (`n = 3,508`):** Close-in Compact / Sub-Neptune & Rocky Planets (`mean 4.91 M⊕, 2.03 R⊕, 0.093 AU`, absorbing `Neptune-like`, `Super Earth`, and `Terrestrial` worlds).

---

## Repository Structure

```text
ML_project/
├── exoplanets_data.csv                 # Raw dataset (5,250 rows x 13 columns)
├── SerialNumber_RollNumber.ipynb       # Complete, reproducible Jupyter notebook
├── README.md                           # Project documentation
├── figures/                            # 27 publication-ready PNGs (300 DPI)
│   ├── fig01_missing_values.png
│   ├── ...
│   └── fig27_cluster_vs_planettype.png
├── tables/                             # 13 exported CSV result tables
│   ├── table01_dataset_summary.csv
│   ├── ...
│   └── table11_final_summary.csv
└── report/
    ├── SerialNumber_RollNumber.pdf     # Full 24-page comparative analysis report
    ├── Dataset_Description.md          # Standalone Section 4 (Markdown)
    └── Dataset_Description.pdf         # Standalone Section 4 (PDF)
```

---

## How to Run

1. **Clone the repository** and navigate into the project folder:
   ```bash
   git clone <your-repo-url>
   cd ML_project
   ```
2. **Install dependencies** (Python 3.9+):
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn fpdf2 jupyter
   ```
3. **Run the notebook** top-to-bottom in JupyterLab, VS Code, or Google Colab:
   - Open `SerialNumber_RollNumber.ipynb` and run all cells sequentially.

---

## Limitations

- **2023 Static Snapshot:** Reflects confirmed exoplanets up to 2023.
- **Observational Detection Bias:** Transit surveys (`75.1%` of records) favor large, close-in planets around bright stars, under-sampling distant Terrestrial worlds.
- **Feature Scope:** The 13-column mirror lacks stellar effective temperature, luminosity, and insolation flux, so a physically valid habitable-zone label cannot be constructed.
- **Class Imbalance:** `Terrestrial` planets make up only `3.7%` (`195` rows) of the dataset.

---

## References

1. Akeson, R. L., Chen, X., Ciardi, D., et al. (2013). *The NASA Exoplanet Archive: Data and Tools for Exoplanet Research*. PASP, 125(930), 989–999. https://exoplanetarchive.ipac.caltech.edu
2. Mishra, A. *NASA Exoplanets Dataset* (Kaggle Mirror). https://www.kaggle.com/datasets/adityamishraml/nasaexoplanets
3. Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR, 12, 2825–2830.
