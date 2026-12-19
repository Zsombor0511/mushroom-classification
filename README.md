# Mushroom Classification – edible or poisonous?

University Big Data course project (ELTE, data science assignment): predicting whether a mushroom is edible or poisonous from its physical attributes, using scikit-learn.

> The notebook is written in Hungarian (course assignment), this README is in English.

## Task

Binary classification on a table of collected mushrooms. Each row describes one mushroom:

| Attribute | Meaning |
|-----------|---------|
| `cap-diameter`, `stem-height`, `stem-width` | numeric measurements |
| `cap-shape`, `cap-color`, `has-ring`, `ring-type` | categorical properties |
| `date` | when the record was loaded into the database (not a property of the mushroom, so it is dropped) |
| `class` | target: `e` (edible) or `p` (poisonous) |

- `data/input.csv`: 39,084 labelled records used for training and evaluation
- `data/validation.csv`: 9,771 unlabelled records to predict (the course's automatic grader scored these predictions, the labels are not available)

## Approach

1. **Data checks:** types, descriptive statistics, duplicates (none) and missing values.
2. **Preprocessing** in a scikit-learn `ColumnTransformer`:
   - numeric columns: median imputation and standardization
   - categorical columns: constant imputation (`ismeretlen`, "unknown") and one-hot encoding
   - the preprocessing runs inside a `Pipeline` with each model, so imputation and scaling learn only from training data
3. **Model comparison** on a stratified 75/25 train-test split.
4. **Cross-validation** (5-fold, stratified) for the two best models, then hyperparameter tuning of KNN (`n_neighbors`).
5. **Final model:** Random Forest (300 trees) trained on all labelled data, predictions saved to `pred.txt`.

## Results

Accuracy on the 25% hold-out set:

| Model | Accuracy |
|-------|----------|
| Random Forest | 0.953 |
| K-Nearest Neighbors (k=5) | 0.951 |
| Logistic Regression | 0.678 |
| AdaBoost | 0.658 |
| Decision Tree (max depth 4) | 0.651 |
| Gaussian Naive Bayes | 0.632 |

5-fold cross-validation on the training set: Random Forest 0.954, KNN (k=5) 0.953.

Score of the final Random Forest on the course's automatic grader (unlabelled validation set): **0.951**, which earned the top grade (5).

Tree ensembles and KNN clearly beat the linear and shallow models, which suggests that the relationship between the attributes and edibility is strongly non-linear.

## How to run

```
pip install -r requirements.txt
jupyter notebook mushroom_classification.ipynb
```

The notebook reads `data/input.csv` and `data/validation.csv` and writes the predictions to `pred.txt`.

## Tech

Python, pandas, NumPy, scikit-learn, Jupyter
