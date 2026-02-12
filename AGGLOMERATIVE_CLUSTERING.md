# Agglomerative Clustering (Implementation Notes)

This project adds **Agglomerative Clustering** as an additional clustering algorithm in the GUI. The implementation follows the standard hierarchical (bottom‑up) approach: each data point starts as its own cluster, and the algorithm repeatedly merges the two most similar clusters until the requested number of clusters remains.

## Where It Lives
- Core logic: `src/utils/ml_analyzer.py`
- UI integration: `src/gui/widgets.py`

## How The Algorithm Is Used Here
The app runs Agglomerative Clustering on the **numeric features** of the dataset. It performs the following steps:
1. Selects numeric columns (or a user‑specified feature list).
2. Fills missing numeric values with the column mean.
3. Standardizes features (zero mean, unit variance) to make distance‑based clustering stable.
4. Runs Agglomerative Clustering using scikit‑learn and returns cluster labels.
5. Computes cluster sizes and (when possible) a silhouette score.
6. Generates a 2D visualization using PCA if the data has more than two features.

## Parameters Exposed In The UI
These match scikit‑learn’s `AgglomerativeClustering` arguments (with small safety rules).

- `n_clusters`
  - **What it does:** Number of final clusters to form.
  - **Why it matters:** The algorithm keeps merging until this number remains.

- `linkage`
  - **Options:** `ward`, `average`, `complete`
  - **What it does:** Determines how the distance between two clusters is computed.
    - `ward`: merges clusters that lead to the smallest increase in within‑cluster variance (works best with roughly equal‑sized clusters).
    - `average`: merges clusters with the smallest average distance between points.
    - `complete`: merges clusters with the smallest maximum distance between points.

- `metric`
  - **Options:** `euclidean`, `manhattan`, `cosine`
  - **What it does:** Distance metric used by the linkage strategy.
  - **Rule in app:** If `linkage = ward`, the metric is forced to `euclidean` (as required by scikit‑learn).

## Output Produced By The App
- Cluster labels for each data point
- Cluster sizes (count per cluster)
- Silhouette score (only when valid)
- 2D visualization of clusters
  - If the data has more than 2 features, PCA is used to reduce it to 2D
  - Cluster “centers” in the plot are the mean of points in each cluster (useful for visualization, even though agglomerative clustering doesn’t define centroids natively)

## Notes / Limitations
- Agglomerative clustering does **not** support predictions for new points (`fit_predict` only).
- It is most suitable for smaller datasets (hierarchical methods scale worse than K‑Means).
- Non‑numeric columns are not used for clustering.

