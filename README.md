# ROGII Wellbore Geology Prediction - Introduction to AI Project

This project upgrades a Kaggle TVT regression baseline into an integrated AI system for the Introduction to AI major assignment.

## AI components covered

1. **Problem formulation and search**: A* steering-path search over smooth TVT corrections and drilling actions.
2. **Heuristic / CSP-style constraints**: Target-zone penalties, steering smoothness, offset limits, and uncertainty penalties.
3. **Knowledge representation**: IF-THEN geological rules for log quality, GR anomaly, and steering alerts.
4. **Bayes / uncertainty**: Gaussian Naive Bayes risk classifier plus rule-based uncertainty score.
5. **Machine learning**: Decision Tree baseline and stronger regressors for TVT prediction.

## Folder structure

```text
notebooks/   Colab notebook front-end
modules/     Python helper modules imported by the notebook
features/    Generated .npy/.csv feature artifacts
reports/     Report outline/checklist
```

## How to run

Open `notebooks/ROGII_Wellbore_Geology_Prediction_AI_Project.ipynb` in Google Colab and choose **Runtime > Run all**.

The notebook first tries to use `dataset/train` and `dataset/test`. If the dataset is missing, it tries to download from Kaggle using the competition slug `rogii-wellbore-geology-prediction`. Kaggle credentials are required if you want the real dataset. If credentials are unavailable, the notebook creates a tiny synthetic dataset so the pipeline can still be tested end-to-end. Do not report synthetic metrics as final results.

Cite:
@misc{rogii-wellbore-geology-prediction,
    author = {Igor Kuvaev and Rafael Aguilar and John Granmayeh and Ryan Holbrook and María Cruz and Ashley Oldacre},
    title = {ROGII - Wellbore Geology Prediction},
    year = {2026},
    howpublished = {\url{https://kaggle.com/competitions/rogii-wellbore-geology-prediction}},
    note = {Kaggle}
}

