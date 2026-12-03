# Heart Disease Prediction Using Support Vector Machine (SVM)

## Overview

This project focuses on developing a Machine Learning classification model to predict the presence of heart disease using health-related and lifestyle indicators.

The project uses the **Personal Key Indicators of Heart Disease (2020)** dataset, based on the CDC Behavioral Risk Factor Surveillance System (BRFSS) survey.

A **Linear Support Vector Machine (LinearSVC)** is implemented to classify individuals into two categories:

- **Heart Disease (Yes)**
- **No Heart Disease (No)**

A major focus of this project is addressing class imbalance. Instead of relying solely on accuracy, different class-weight configurations are evaluated to improve the model's ability to identify individuals belonging to the minority Heart Disease class.

The final model is selected through systematic hyperparameter tuning and evaluated using multiple classification metrics.

## Project Objectives

- Explore and understand health-related survey data.
- Perform data cleaning and preprocessing.
- Identify and handle class imbalance.
- Develop a baseline Linear SVM classification model.
- Compare different preprocessing and class-weight configurations.
- Optimize model hyperparameters using GridSearchCV.
- Evaluate model performance using multiple classification metrics.
- Interpret important feature coefficients.
- Demonstrate predictions using a new patient record.

## Dataset

**Dataset Name:** Personal Key Indicators of Heart Disease (2020)

**Source:** CDC Behavioral Risk Factor Surveillance System (BRFSS).

**File Required:** `heart_2020_cleaned.csv`

The dataset contains information about individuals' health conditions, physical activity, lifestyle habits, and demographic characteristics.

### Dataset Information

| Attribute | Value |
|---|---|
| Original records | 319,795 |
| Features | 17 |
| Target variable | HeartDisease |
| Target classes | Yes / No |
| Missing values | 0 |
| Duplicate records removed | 18,078 |
| Records after cleaning | 301,717 |

### Features Used

The model uses 17 input features:

| Feature | Description |
|---|---|
| BMI | Body Mass Index |
| Smoking | Smoking history |
| AlcoholDrinking | Heavy alcohol consumption indicator |
| Stroke | History of stroke |
| PhysicalHealth | Number of days with poor physical health |
| MentalHealth | Number of days with poor mental health |
| DiffWalking | Difficulty walking or climbing stairs |
| Sex | Sex category |
| AgeCategory | Age group |
| Race | Race category |
| Diabetic | Diabetes status |
| PhysicalActivity | Physical activity indicator |
| GenHealth | General health assessment |
| SleepTime | Average sleep duration |
| Asthma | Asthma status |
| KidneyDisease | Kidney disease status |
| SkinCancer | Skin cancer status |

**Target Variable:** `HeartDisease`

- `0` = No Heart Disease
- `1` = Heart Disease

## Technologies and Libraries

- **Python** – Main programming language.
- **Pandas** – Data manipulation and analysis.
- **NumPy** – Numerical operations.
- **Matplotlib** – Data visualization.
- **Seaborn** – Statistical visualization.
- **Scikit-learn** – Machine Learning, preprocessing, model training, cross-validation, and evaluation.
- **Joblib** – Saving the trained model.

## Machine Learning Workflow

### 1. Data Loading and Exploration

- Load the dataset using Pandas.
- Examine dataset dimensions and feature columns.
- Check for missing values.
- Analyze the distribution of the target variable.
- Understand the class imbalance problem.

### 2. Data Cleaning

- Identify exact duplicate records.
- Remove 18,078 duplicate rows.
- Reset the dataset index.
- Verify the cleaned dataset.

After removing duplicates, the dataset contains 301,717 records.

### 3. Exploratory Data Analysis

Analyze the distribution of the target variable and visualize the imbalance between the two classes.

The cleaned dataset has the following class distribution:

| Class | Percentage |
|---|---:|
| No Heart Disease | 90.96% |
| Heart Disease | 9.04% |

This imbalance makes accuracy alone an unreliable indicator of model performance.

### 4. Data Preprocessing

Different preprocessing techniques are applied depending on the feature type.

**Numerical Features:**
- StandardScaler is used to standardize numerical variables.
- Numerical features are transformed to have a comparable scale.

**Categorical Features:**
- OneHotEncoder converts categorical variables into numerical representations.
- `handle_unknown="ignore"` allows the model to handle previously unseen categories.

A ColumnTransformer combines both preprocessing operations.

### 5. Train-Test Split

The cleaned dataset is divided into:

- 80% Training Data
- 20% Testing Data

Stratified splitting is used to preserve the target class distribution.

The held-out test dataset remains separate during model development and hyperparameter tuning.

### 6. Baseline Model Development

A baseline Linear Support Vector Machine is developed using:

- LinearSVC
- C = 1.0
- Default class weighting

A DummyClassifier is also evaluated to establish a reference point.

This demonstrates why a model that predicts only the majority class can achieve high accuracy while failing to detect heart disease cases.

### 7. Handling Class Imbalance

To improve the detection of the minority class, different class-weight configurations are evaluated.

The following approaches are compared:

- No class weighting.
- Manually assigned class weights.
- Balanced class weighting.

Increasing the weight assigned to the Heart Disease class encourages the classifier to identify more positive cases.

The effect of class weighting is analyzed using accuracy, precision, recall, and F1 score.

### 8. Cross-Validation

Stratified 5-Fold Cross-Validation is used to evaluate model configurations.

This ensures that each fold maintains a similar proportion of the two target classes.

The following metrics are tracked:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

### 9. Hyperparameter Tuning

GridSearchCV is used to identify a suitable Linear SVM configuration.

The following hyperparameters are optimized:

**C:**
- 0.01
- 0.05
- 0.1
- 0.5
- 1.0

**Class Weight:**

Different weights are assigned to the minority Heart Disease class, ranging from 2.0 to 6.0, while the majority class weight remains 1.0.

A total of 40 parameter combinations are evaluated using 5-fold cross-validation, resulting in 200 model fits.

**Model Selection Strategy:**

1. Consider configurations achieving at least 85% cross-validation accuracy.
2. Among eligible configurations, select the one with the highest F1 score.
3. Retrain the selected configuration using the complete training dataset.

### 10. Final Model Evaluation

The selected model is evaluated using the previously untouched test dataset.

Evaluation techniques include:

- Classification Report
- Confusion Matrix
- ROC Curve
- ROC-AUC Score
- Training vs Testing Performance
- Baseline vs Tuned Model Comparison

### 11. Feature Importance Analysis

The coefficients of the trained Linear SVM are examined to understand how individual encoded features influence the classification decision.

Positive coefficients move predictions towards Heart Disease, while negative coefficients move predictions towards No Heart Disease.

These coefficients indicate associations within the dataset, not causal relationships.

### 12. New Patient Prediction

A sample patient record is created to demonstrate how the trained pipeline predicts a new observation.

The model returns a binary classification and a decision score.

This demonstration is intended for educational purposes only.

## Model Performance

### Final Tuned SVM Results

The final selected model achieved the following results on the held-out test dataset:

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 85.84% |
| Precision | 32.01% |
| Recall | 50.46% |
| F1 Score | 39.17% |
| ROC-AUC | 0.8322 |

### Baseline vs Final Tuned Model

| Metric | Baseline SVM | Tuned SVM |
|---|---:|---:|
| Accuracy | 91.11% | 85.84% |
| Precision | 61.52% | 32.01% |
| Recall | 4.16% | 50.46% |
| F1 Score | 7.80% | 39.17% |
| ROC-AUC | 0.8306 | 0.8322 |

### Performance Interpretation

The baseline SVM achieved higher overall accuracy but had very low recall for the Heart Disease class.

This indicates that it failed to identify most actual positive cases.

After applying class weighting and hyperparameter tuning, the final model improved recall from 4.16% to 50.46%.

The F1 score also increased from 7.80% to 39.17%.

Although the tuned model has lower accuracy and precision, it provides a substantially better balance between identifying positive cases and overall classification performance.

**Selected Hyperparameters:**

- `C = 0.05`
- `class_weight = {0: 1, 1: 4.5}`
- `max_iter = 10000`
- `random_state = 42`

## Key Challenges

1. **Class Imbalance:** Only approximately 9% of the cleaned dataset belongs to the Heart Disease class.

2. **Accuracy vs Recall Trade-off:** Improving minority-class detection resulted in lower overall accuracy and precision.

3. **Large Dataset:** The dataset contains more than 300,000 original records, making computational efficiency important when selecting an SVM implementation.

4. **Mixed Feature Types:** Numerical and categorical variables require different preprocessing techniques.

5. **Hyperparameter Optimization:** Multiple combinations of regularization strength and class weights needed to be evaluated.

6. **Duplicate Records:** Duplicate observations needed to be removed before splitting the dataset to reduce the risk of overly optimistic evaluation.

## Project Limitations

- The model is trained on survey-based data and may not represent every population.
- Precision is relatively low, meaning a considerable number of positive predictions are false positives.
- The linear decision boundary may not capture complex non-linear relationships.
- The model's predictions are not a substitute for clinical examination or professional medical diagnosis.
- Further validation is required before any real-world healthcare application.

## Future Improvements

Potential improvements include:

- Experimenting with different classification algorithms such as Random Forest, Gradient Boosting, and XGBoost.
- Exploring non-linear relationships between health indicators.
- Performing additional feature engineering.
- Optimizing the classification decision threshold using training data and cross-validation.
- Evaluating model performance across different demographic subgroups.
- Developing an interactive web application for demonstration purposes.

## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/akeshiidesilva/heart-disease-prediction-svm.git
```

### 2. Navigate to the Project Directory

```bash
cd heart-disease-prediction-svm
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the Dataset

Obtain the `heart_2020_cleaned.csv` dataset and place it in the working directory used by the notebook.

The dataset is not included in this repository.

### 5. Run the Notebook

Open the Jupyter Notebook:

```bash
jupyter notebook
```

Alternatively, open the notebook using Google Colab or VS Code.

Execute the notebook cells sequentially to reproduce the preprocessing, training, hyperparameter tuning, and evaluation workflow.

## Generated Outputs

After successfully executing the notebook, the following files are generated:

| File | Description |
|---|---|
| `svm_variant_comparison.csv` | Cross-validation results for different SVM variants |
| `svm_gridsearch_results.csv` | Hyperparameter tuning results |
| `svm_final_comparison.csv` | Baseline and final model comparison |
| `heart_2020_final_svm.joblib` | Saved final trained SVM pipeline |


## Disclaimer

This project is developed for educational and research purposes as a Machine Learning classification exercise.

The model is not a clinically validated diagnostic tool and must not be used to make medical decisions.
