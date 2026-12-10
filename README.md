# Bank Marketing: Predicting Term-Deposit Subscriptions

**Binary classification on an imbalanced real-world dataset:** predicting which bank clients will subscribe to a product after a marketing campaign. The project compares **13 classifiers** (Naive Bayes, Logistic Regression, Decision Tree, Random Forest, SVM) and shows why **accuracy is the wrong metric** when only 12% of clients say yes.

📓 [Notebook](bank_marketing_classification.ipynb) · 📄 [Report (PDF)](docs/report.pdf)

<p align="center"><img src="figures/accuracy_vs_f1.png" width="860" alt="Validation accuracy vs F1 for 13 models"></p>

## Key findings

- **Accuracy is misleading on imbalanced data.** Only ~12% of clients subscribe, so a model that always answers "no" is already 88% accurate. Plain Logistic Regression reaches **88.3% accuracy but finds only 0.4% of the subscribers** (F1 = 0.01).
- **Class balancing is what makes the models useful.** With balanced class weights, Random Forest recall rises from 17% to **55%**, and its F1 from 0.25 to **0.37**.
- **Best model: balanced, regularized Random Forest**, with validation **F1 = 0.373** and **ROC AUC = 0.727**. Its train/validation gap is only 0.015.
- **Overfitting is diagnosed and fixed.** The unconstrained Decision Tree and Random Forest reach F1 ≈ 1.0 on the training set but 0.25–0.27 on validation, a gap above 0.7. Regularization closes the gap.
- **Leakage avoided by design.** The number of calls in the current campaign is excluded, because it is only known after the campaign ends.

## Dataset

[`mstz/bank`](https://huggingface.co/datasets/mstz/bank) (subscription task, from the UCI Bank Marketing data), loaded with Hugging Face `datasets`: about 45,000 clients with demographic, financial and campaign-history features.

| Type | Features |
|---|---|
| Client | age, job, marital status, education level |
| Financial | account balance, default, housing loan, personal loan |
| Campaign history | month of last contact, days since previous campaign, calls before this campaign |
| **Target** | `successful_subscription` (yes / no) |

## Pipeline

```mermaid
flowchart LR
    A[Load mstz/bank] --> B["Cleaning<br/>drop 'unknown' rows<br/>drop leaking feature"]
    B --> C["Encoding<br/>months in chronological order"]
    C --> D["Stratified split<br/>60 / 20 / 20"]
    D --> E["StandardScaler<br/>fit on train only"]
    E --> F["13 models<br/>with and without<br/>class balancing"]
    F --> G["Model selection<br/>on validation"]
    G --> H[Final test evaluation]
```

## Results (validation set)

| Model | Accuracy | Precision | Recall | F1 | ROC AUC | Train time |
|---|---:|---:|---:|---:|---:|---:|
| **Random Forest, balanced & regularized** | 0.785 | 0.283 | 0.545 | **0.373** | **0.727** | 1.1 s |
| Decision Tree, balanced & regularized | 0.806 | 0.294 | 0.470 | 0.362 | 0.696 | 0.05 s |
| SVM (RBF), balanced | 0.764 | 0.254 | 0.526 | 0.343 | 0.709 | 271 s |
| Logistic Regression, balanced | 0.597 | 0.174 | 0.652 | 0.275 | 0.671 | 0.05 s |
| Decision Tree | 0.826 | 0.262 | 0.270 | 0.266 | 0.584 | 0.2 s |
| Naive Bayes with priors | 0.820 | 0.252 | 0.277 | 0.264 | 0.659 | 0.02 s |
| SVM (linear), balanced | 0.585 | 0.164 | 0.619 | 0.259 | 0.650 | 205 s |
| Random Forest | 0.880 | 0.469 | 0.172 | 0.252 | 0.725 | 3.8 s |
| Naive Bayes | 0.852 | 0.283 | 0.175 | 0.216 | 0.659 | 0.02 s |
| SVM, forced convergence | 0.279 | 0.121 | 0.820 | 0.210 | 0.545 | 15 s |
| Decision Tree, strongly regularized | 0.883 | 0.479 | 0.043 | 0.079 | 0.702 | 0.04 s |
| SVM (RBF) | 0.883 | 0.529 | 0.026 | 0.049 | 0.632 | 221 s |
| Logistic Regression | 0.883 | 0.364 | 0.004 | 0.008 | 0.668 | 0.07 s |

For every model the notebook produces a full diagnostic panel: train vs. validation metrics, confusion matrix, ROC and precision-recall curves, learning curve, decision boundary in 2D PCA space, feature importance and calibration curve. This is the panel of the best model:

<p align="center"><img src="figures/best_model_balanced_random_forest.png" width="760" alt="Diagnostic panel of the balanced Random Forest"></p>

<details>
<summary>More figures: model comparison and overfitting example</summary>

**Comparison of training time, memory, F1 gap, accuracy, precision and recall:**

<img src="figures/model_comparison.png" width="760">

**Unconstrained Random Forest:** perfect on the training set, F1 0.25 on validation.

<img src="figures/random_forest_overfitting.png" width="760">
</details>

## Run it

```bash
pip install -r requirements.txt
jupyter notebook bank_marketing_classification.ipynb
```

The notebook also runs on Google Colab as is. Training all SVM variants takes about 12 minutes.

> **Note:** the metrics above come from the original run. The notebook has since been updated to fit the scaler on the training set only and to evaluate the selected model on the held-out test set. Re-running it gives the final test score; validation values may differ slightly.

## Tech stack

Python · pandas · NumPy · scikit-learn · Matplotlib · seaborn · Hugging Face `datasets` · Jupyter

## Skills demonstrated

`Binary classification` · `Imbalanced data` · `Class weighting` · `Model selection` · `Overfitting diagnosis` · `Regularization` · `Data leakage prevention` · `Evaluation metrics (F1, ROC AUC, precision-recall)` · `scikit-learn` · `Data visualization`

## Authors

**Andrei Rares Grigore** · **Michele Leigheb**
