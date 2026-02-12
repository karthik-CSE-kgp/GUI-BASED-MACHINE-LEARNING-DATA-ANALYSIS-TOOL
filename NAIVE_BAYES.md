# Naive Bayes Classifiers (Implementation Notes)

This project adds **Naive Bayes** as a supervised classification option in the GUI. Naive Bayes models learn per‑class statistics for each feature independently, which makes them very fast to train and predict. The trade‑off is that their accuracy can be slightly worse than linear classifiers on some datasets.

## Where It Lives
- Core logic: `src/utils/ml_analyzer.py`
- UI integration: `src/gui/widgets.py`

## How The Algorithm Is Used Here
The app runs Naive Bayes on the **numeric features** of the dataset with a train/test split:
1. Selects numeric columns (or a user‑specified feature list).
2. Fills missing values (mean for numeric features).
3. Encodes categorical values if present (LabelEncoder).
4. Splits into train/test sets.
5. Trains the chosen Naive Bayes variant.
6. Reports accuracy on the test set.

## Variants Exposed In The UI
These map directly to scikit‑learn’s Naive Bayes implementations.

- **GaussianNB**
  - **Use when:** Features are continuous.
  - **Parameter:** No `alpha` smoothing used.

- **BernoulliNB**
  - **Use when:** Features are binary (0/1) or can be binarized.
  - **Parameter:** `alpha` smoothing (Laplace). The UI sets `binarize=0.0`.

- **MultinomialNB**
  - **Use when:** Features are non‑negative counts (e.g., text term frequencies).
  - **Parameter:** `alpha` smoothing (Laplace).
  - **Validation:** The implementation rejects negative feature values.

## Parameters Exposed In The UI
- `variant`
  - **Options:** Gaussian, Bernoulli, Multinomial
  - **Effect:** Chooses the statistical model used for each feature.

- `alpha` (smoothing)
  - **Used by:** BernoulliNB and MultinomialNB
  - **Effect:** Adds virtual samples to reduce overfitting. Higher `alpha` => more smoothing.

## Output Produced By The App
- Algorithm name and variant
- Accuracy on the test split
- Number of classes and samples

## Notes / Limitations
- Naive Bayes models assume feature independence, which is rarely true but often works well in practice.
- BernoulliNB and MultinomialNB are most appropriate for sparse count data (e.g., text). If features are not truly binary or counts, results may degrade.
- The UI disables `alpha` when Gaussian is selected, since GaussianNB does not use smoothing.

