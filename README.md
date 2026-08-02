# Diabetes Prediction using Support Vector Machine

A machine learning project that predicts diabetes using an SVM classifier trained on the Pima Indians Diabetes Dataset. The model analyzes medical diagnostic features to identify patients at risk of diabetes.

## Overview

Diabetes is a chronic disease affecting millions worldwide. Early detection through machine learning can help identify at-risk individuals before complications arise. This project implements a Support Vector Machine (SVM) classifier with an RBF kernel to predict diabetes based on 8 medical features.

## Dataset

**Source:** [Diabetes Dataset](https://www.kaggle.com/datasets/sandeepgauti/diabetes-prediction) from Kaggle

**Samples:** 768 female patients  
**Features:** 8 medical diagnostic measurements  
**Target:** Binary classification (0 = non-diabetic, 1 = diabetic)  
**Class Distribution:** ~65% non-diabetic, ~35% diabetic (approximately 2:1 ratio)

### Features

| Feature | Description | Range |
|---------|-------------|-------|
| Pregnancies | Number of times pregnant | 0-17 |
| Glucose | Plasma glucose concentration (mg/dL) | 0-199 |
| BloodPressure | Diastolic blood pressure (mm Hg) | 0-122 |
| SkinThickness | Triceps skinfold thickness (mm) | 0-99 |
| Insulin | 2-Hour serum insulin (mu U/ml) | 0-846 |
| BMI | Body mass index (kg/m²) | 0-67.1 |
| DiabetesPedigreeFunction | Genetic predisposition score | 0.078-2.42 |
| Age | Age in years | 21-81 |

## Methodology

### Why SVM?

- **Effective for binary classification** with clear margin separation
- **Handles high-dimensional data** and correlated features well
- **RBF kernel** captures non-linear relationships between medical features
- **Robust to outliers** with proper regularization

### Key Implementation Details

1. **Feature Scaling (StandardScaler)**
   - SVM is distance-based; features must be standardized (mean=0, std=1)
   - Prevents features with larger scales (Glucose: 0-200) from dominating smaller ones (BMI: 0-50)
   - Fit only on training data to prevent data leakage

2. **RBF Kernel**
   - Maps data to higher dimensions for non-linear decision boundaries
   - Captures complex relationships (e.g., high glucose + low BMI patterns)

3. **Handling Class Imbalance**
   - Stratified train-test split maintains class ratio
   - `class_weight='balanced'` penalizes misclassification of minority class more
   - F1-score optimization balances precision and recall

4. **Hyperparameter Tuning (GridSearchCV)**
   - **C (Regularization)**: Controls overfitting vs. smooth boundaries
   - **gamma**: Controls influence radius of training samples
   - **class_weight**: Addresses class imbalance
   - **5-fold cross-validation** ensures model robustness

5. **Pipeline Architecture**
   - Combines StandardScaler and SVC into single object
   - Prevents data leakage during cross-validation
   - Simplifies model deployment

## Results

### Initial Model (Default Parameters)

- **Accuracy:** ~73%
- **Precision (macro avg):** ~71%
- **Recall for diabetic class:** ~44% (missing 56% of diabetic patients)

### Optimized Model (GridSearchCV with F1 scoring)

- **Best Parameters:** Automatically selected via grid search
- **Improved recall** for diabetic class identification
- **Better balance** between precision and recall through F1 optimization

### Confusion Matrix Analysis

The notebook includes a heatmap visualization of the confusion matrix using Seaborn, showing:

**Layout:**
```
                    Predicted
              Non-Diabetic  Diabetic
Actual  Non-Diabetic  [TN]       [FP]
        Diabetic      [FN]       [TP]
```

**Key Metrics:**
- **True Negatives (TN):** Non-diabetic patients correctly identified
- **True Positives (TP):** Diabetic patients correctly identified
- **False Negatives (FN):** Diabetic patients missed (critical in medical context)
- **False Positives (FP):** Non-diabetic patients misclassified as diabetic

**Medical Context:**
- **False negatives are more critical** than false positives for diabetes screening
- Missing a diabetic patient (FN) can delay treatment and lead to complications
- False positives (FP) result in further testing, which is less harmful
- The model prioritizes recall for the diabetic class through F1-score optimization

## Installation

### Prerequisites

- Python 3.8+
- Jupyter Notebook or JupyterLab

### Setup

1. **Clone or download** this repository

2. **Install required packages:**

```bash
pip install pandas numpy matplotlib seaborn scikit-learn kagglehub
```

3. **Verify installation:**

```bash
python -c "import pandas, numpy, matplotlib, sklearn; print('All packages installed successfully')"
```

## Usage

1. **Open the Jupyter notebook:**

```bash
jupyter notebook diabetes_prediction.ipynb
```

2. **Run cells sequentially** - The notebook will:
   - Download the dataset automatically
   - Display dataset exploration and class distribution
   - Train initial SVM model
   - Optimize hyperparameters via GridSearchCV
   - Compare performance with visualizations

3. **Expected output:**
   - Classification reports (precision, recall, F1-score)
   - Confusion matrices
   - Bar chart comparing baseline vs. optimized model performance

## Project Structure

```
Diabetes Prediction (SVM)/
├── diabetes_prediction.ipynb    # Main Jupyter notebook with full pipeline
├── datasets/                    # Downloaded dataset (auto-created)
├── README.md                   # This file
└── .gitignore                  # Git ignore rules
```

## Key Learnings

1. **Feature scaling is critical** for distance-based algorithms like SVM
2. **Class imbalance** requires special handling (stratification, class weights, F1 metric)
3. **Hyperparameter tuning** significantly impacts model performance
4. **Pipeline architecture** prevents data leakage in cross-validation
5. **Medical datasets** require careful metric selection (recall often more important than accuracy)

## Future Improvements

- **Feature engineering:** Create interaction features (Glucose × BMI, Age × Insulin)
- **Alternative models:** Compare with Random Forest, XGBoost, Logistic Regression
- **Ensemble methods:** Combine multiple classifiers for better performance
- **Handling missing values:** Investigate and impute zero values (common in this dataset)
- **ROC-AUC analysis:** Add receiver operating characteristic curves
- **Model deployment:** Create a web API or Streamlit app for predictions

## References

- [Pima Indians Diabetes Dataset - UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/diabetes)
- [scikit-learn SVM Documentation](https://scikit-learn.org/stable/modules/svm.html)

## License

This project is for educational purposes and uses publicly available datasets.

---

*Note: This is a learning project. For medical diagnosis, always consult healthcare professionals.*
