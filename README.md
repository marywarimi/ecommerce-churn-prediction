 # E-Commerce Customer Churn Prediction

## Project Overview
This project predicts whether an e-commerce customer is likely to churn, using behavioral and account data. The full workflow covers data cleaning, exploratory data analysis, feature engineering, model training and comparison, hyperparameter tuning, and deployment as an interactive web app.

**Live app:** [https://ecommerce-churn-prediction-ykbzfpyktkvu9ilvggzb2u.streamlit.app](https://ecommerce-churn-prediction-ykbzfpyktkvu9ilvggzb2u.streamlit.app)

## Problem Statement
Customer churn — when a customer stops purchasing — is costly for e-commerce businesses. This project builds a classification model to flag at-risk customers early, so retention efforts (offers, outreach) can be targeted where they matter most.

## Dataset
The dataset includes ~5,600 customers with 27 features after preprocessing, covering account tenure, order behavior (order count, cashback, coupon usage), login/payment preferences, and satisfaction indicators. Roughly 16% of customers in the dataset churned, making this a moderately imbalanced classification problem.

## Project Workflow

1. **Data Exploration & Cleaning** (`01_data_exploration.ipynb`) — initial inspection, handling typos and inconsistent categories
2. **Preprocessing** (`02_data_preprocessing.ipynb`) — one-hot encoding categorical features, feature scaling
3. **Model Building** (`03_model_building.ipynb`) — trained 5 classifiers: Logistic Regression, KNN, Decision Tree, Random Forest, SVM
4. **Model Evaluation** (`04_model_evaluation.ipynb`) — compared all 5 models on Accuracy, Precision, Recall, F1, ROC-AUC, and PR-AUC; visualized ROC/PR curves and feature importance
5. **Pipeline & Tuning** (`05_pipeline_and_tuning.ipynb`) — wrapped preprocessing + final model into a single `sklearn.Pipeline`, tuned via `GridSearchCV`, exported as a deployment-ready artifact
6. **Deployment** (`app.py`) — Streamlit web app for live prediction.

## Results

The five classification models were evaluated using Accuracy, Precision, Recall, F1 Score, and ROC-AUC.

| Model               |  Accuracy | Precision |    Recall |  F1 Score |   ROC-AUC |
| ------------------- | --------: | --------: | --------: | --------: | --------: |
| **Random Forest**   | **0.975** | **0.994** |     0.854 | **0.919** | **0.990** |
| Decision Tree       |     0.968 |     0.907 | **0.897** |     0.902 |     0.940 |
| SVM                 |     0.923 |     0.902 |     0.595 |     0.717 |         — |
| Logistic Regression |     0.917 |     0.870 |     0.578 |     0.695 |     0.899 |
| KNN                 |     0.899 |     0.814 |     0.497 |     0.617 |     0.932 |

**Random Forest** was selected as the final model because it achieved the highest overall performance, including the highest Accuracy, Precision, F1 Score, and ROC-AUC. Although the Decision Tree achieved slightly higher Recall, Random Forest provided a stronger overall balance between identifying churned customers and avoiding false positives.

Because churn detection is the main objective, **Recall and F1 Score were considered alongside Accuracy rather than relying on Accuracy alone**. The full evaluation and model-selection reasoning are documented in `04_model_evaluation.ipynb`.

Hyperparameter tuning using `GridSearchCV` with 36 parameter combinations and 5-fold cross-validation confirmed that the original Random Forest configuration was already close to optimal, with tuned performance on the held-out test set remaining very similar to the baseline model.

**Top predictive features:** Tenure, CashbackAmount, WarehouseToHome, and Complain were among the strongest predictors of churn, with feature importance patterns observed across the tree-based models.


## Tech Stack
- Python, Pandas, NumPy
- Scikit-learn (modeling, pipelines, GridSearchCV)
- Matplotlib, Seaborn (visualization)
- Streamlit (deployment)
- Git & GitHub (version control)

## Project Structure
## Future Improvements

- Test advanced models such as LightGBM, CatBoost, or neural networks.
- Add explainability with SHAP values.
- Deploy FastAPI application.
- Retrain the model periodically using newly collected customer data.
- Monitor model drift and performance after deployment.
-Expand the streamlit app with batch predictions via CSV upload

## Limitations

- The model depends on the quality and representativeness of the available dataset.
- Customer behavior may change over time, which can reduce performance.
- Predictions should support business decisions rather than replace human judgment.

## Author

**Mary Warimi**

Data Science student passionate about Machine Learning and AI Engineering.

* GitHub: [marywarimi](https://github.com/marywarimi)

