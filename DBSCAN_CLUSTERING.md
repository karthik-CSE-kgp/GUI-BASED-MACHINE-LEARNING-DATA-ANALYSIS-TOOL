# DBSCAN (Implementation Notes)

This project adds **DBSCAN** as a density‑based clustering option in the GUI. DBSCAN groups points that lie in dense regions of the feature space and labels sparse points as noise. Unlike K‑Means or Agglomerative, **DBSCAN does not require a pre‑set number of clusters**.

## Where It Lives
- Core logic: `src/utils/ml_analyzer.py`
- UI integration: `src/gui/widgets.py`

## How The Algorithm Is Used Here
The app runs DBSCAN on **numeric features** only. It performs the following steps:
1. Selects numeric columns (or a user‑specified feature list).
2. Fills missing numeric values with the column mean.
3. Standardizes features (zero mean, unit variance) to make the distance scale consistent.
4. Runs DBSCAN and returns cluster labels.
5. Computes cluster sizes, noise/core/boundary counts, and (when valid) a silhouette score.
6. Generates a 2D visualization using PCA if the data has more than two features.

## Parameters Exposed In The UI
These map directly to scikit‑learn’s `DBSCAN` arguments.

- `eps`
  - **What it does:** Maximum distance between two points for them to be considered neighbors.
  - **Effect:** Small `eps` -> more noise / smaller clusters. Large `eps` -> fewer clusters or one big cluster.

- `min_samples`
  - **What it does:** Minimum number of neighbors within `eps` for a point to be a **core** point.
  - **Effect:** Higher values mark more points as noise and enforce larger cluster sizes.

- `metric`
  - **Options:** `euclidean`, `manhattan`, `cosine`
  - **What it does:** Distance metric used to decide neighborhood membership.

## Output Produced By The App
- Cluster labels for each data point (`-1` indicates noise)
- Cluster sizes (excluding noise)
- Counts of core, boundary, and noise points
- Silhouette score (computed on non‑noise points only, and only when ≥ 2 clusters exist)
- 2D visualization of clusters
  - Core points are shown larger
  - Boundary points are smaller
  - Noise points are shown as gray X markers

## Notes / Limitations
- DBSCAN does **not** support predicting labels for new points (`fit_predict` only).
- DBSCAN is sensitive to feature scaling; this implementation **always standardizes** features.
- If `eps` is too small, all points may become noise; if too large, everything can merge into one cluster.

