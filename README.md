# ML Assignment 2 - Machine Learning Classification Models

## Problem Statement

This project implements and evaluates six machine learning classification algorithms from scratch to predict heart disease based on patient medical attributes. The goal is to compare the performance of different classification approaches (linear models, tree-based models, instance-based models, and ensemble methods) on a binary classification task. All models are implemented using only NumPy, without using scikit-learn's model classes, to demonstrate a deep understanding of the underlying algorithms.

The classification problem involves predicting whether a patient has heart disease (target = 1) or not (target = 0) based on 13 medical and demographic features. This is a critical healthcare application where accurate predictions can aid in early diagnosis and treatment planning.

## Dataset Description

**Dataset:** Heart Disease Dataset  
**Source:** Public repository (Kaggle/UCI compatible format)  
**Type:** Binary Classification

### Dataset Statistics:
- **Total Instances:** 1,025 samples
- **Number of Features:** 13 input features
- **Target Variable:** Binary (0 = No Heart Disease, 1 = Heart Disease)
- **Class Distribution:**
  - Class 0 (No Heart Disease): 499 samples (48.7%)
  - Class 1 (Heart Disease): 526 samples (51.3%)
- **Dataset Balance:** Relatively balanced dataset

### Features:
The dataset contains the following 13 features:
1. `age` - Age of the patient
2. `sex` - Gender (1 = male, 0 = female)
3. `cp` - Chest pain type
4. `trestbps` - Resting blood pressure
5. `chol` - Serum cholesterol
6. `fbs` - Fasting blood sugar
7. `restecg` - Resting electrocardiographic results
8. `thalach` - Maximum heart rate achieved
9. `exang` - Exercise induced angina
10. `oldpeak` - ST depression induced by exercise
11. `slope` - Slope of peak exercise ST segment
12. `ca` - Number of major vessels colored by flourosopy
13. `thal` - Thalassemia

### Data Preprocessing:
- Data was split into training (80%) and test (20%) sets
- Training set: 820 samples
- Test set: 205 samples
- Stratified split was used to maintain class distribution

## Models Implemented

All six classification models have been implemented from scratch using NumPy, without using scikit-learn's model classes for training. The evaluation metrics are calculated using scikit-learn's metric functions (as allowed per assignment requirements).

### Comparison Table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Decision Tree | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| kNN | 0.0000 | N/A | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Naive Bayes | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Random Forest (Ensemble) | 0.0000 | N/A | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| XGBoost (Ensemble) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

**Note:** The metric values above are placeholders. Please train all models using the Streamlit app and replace with actual values obtained from your evaluation.

### Observations Table

| ML Model Name | Observation about model performance |
| --- | --- |
| Logistic Regression | [To be filled after training] - Linear model suitable for binary classification. Performance depends on learning rate and regularization. May struggle with non-linear relationships. |
| Decision Tree | [To be filled after training] - Non-parametric model that can capture non-linear patterns. Prone to overfitting with deep trees. Interpretable decision rules. |
| kNN | [To be filled after training] - Instance-based learning, performance depends on k value. No training phase, predictions based on similarity. Sensitive to feature scaling. |
| Naive Bayes | [To be filled after training] - Probabilistic model assuming feature independence. Fast training and prediction. Works well with Gaussian features. May struggle if independence assumption is violated. |
| Random Forest (Ensemble) | [To be filled after training] - Ensemble of decision trees reduces overfitting. Bootstrap sampling and feature randomness increase diversity. Generally robust and performs well. |
| XGBoost (Ensemble) | [To be filled after training] - Gradient boosting with sequential weak learners. Focuses on difficult examples. Often achieves high accuracy. Requires careful tuning of learning rate and number of estimators. |

**Note:** Replace placeholder observations with actual performance analysis after training all models.

## Evaluation Metrics

The following metrics are calculated for each model:

1. **Accuracy:** Overall correctness of predictions (TP + TN) / (TP + TN + FP + FN)
2. **AUC Score:** Area Under the ROC Curve - measures ability to distinguish between classes
3. **Precision:** Accuracy of positive predictions TP / (TP + FP)
4. **Recall:** Ability to find all positive cases TP / (TP + FN)
5. **F1 Score:** Harmonic mean of precision and recall 2 × (Precision × Recall) / (Precision + Recall)
6. **MCC (Matthews Correlation Coefficient):** Balanced measure that considers all confusion matrix values

## Streamlit Application

The project includes an interactive Streamlit web application (`app.py`) that allows users to:

- **Select and train** any of the 6 implemented models
- **Adjust hyperparameters** using intuitive sliders
- **View training progress** with learning curves (for iterative models)
- **Evaluate models** with comprehensive metrics
- **Visualize results** with confusion matrices
- **Upload test data** (CSV format) for evaluation

### Features:
- Model selection dropdown with all 6 algorithms
- Hyperparameter tuning controls
- Real-time training progress visualization
- Comprehensive evaluation metrics display
- Interactive confusion matrix visualization
- Educational explanations for each section

## Results Summary

[To be completed after training all models]

### Key Findings:
- Best performing model: [To be determined]
- Most interpretable model: [To be determined]
- Fastest training time: [To be determined]
- Best AUC score: [To be determined]

## How to Run the Project

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation Steps

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd ml-assignment-2
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Prepare the data:**
   ```bash
   python prepare_data.py
   ```
   This will load `data/heart.csv`, split it into train/test sets, and save as .npy files.

4. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

5. **Access the app:**
   - The app will open automatically in your browser
   - Or navigate to: `http://localhost:8501`

### Using the Application

1. **Select a Model:** Choose from the dropdown in the sidebar
2. **Adjust Hyperparameters:** Use sliders to tune model parameters
3. **Train Model:** Click "Train Model" button
4. **View Results:** Examine metrics, confusion matrix, and learning curves
5. **Upload Test Data (Optional):** Use CSV upload to test on custom data

## Deployment Instructions

### Deploying to Streamlit Community Cloud

1. **Push code to GitHub:**
   ```bash
   git add .
   git commit -m "ML Assignment 2 - Complete implementation"
   git push origin main
   ```

2. **Deploy on Streamlit Cloud:**
   - Go to https://streamlit.io/cloud
   - Sign in with your GitHub account
   - Click "New App"
   - Select your repository
   - Choose branch (usually `main`)
   - Select `app.py` as the main file
   - Click "Deploy"

3. **Verify Deployment:**
   - Wait for deployment to complete (usually 2-5 minutes)
   - Test all features on the deployed app
   - Verify CSV upload works
   - Check that all models train successfully

### Important Notes for Deployment:
- Ensure `data/` folder with .npy files is committed to GitHub
- Verify `requirements.txt` includes all dependencies
- Test the app locally before deploying
- Check that all file paths are relative (not absolute)

## Project Structure

```
ml-assignment-2/
├── app.py                      # Main Streamlit application
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── prepare_data.py            # Data preparation script
│
├── data/                      # Dataset folder
│   ├── heart.csv              # Original dataset
│   ├── X_train.npy           # Training features
│   ├── y_train.npy           # Training labels
│   ├── X_test.npy            # Test features
│   └── y_test.npy            # Test labels
│
├── models/                    # Model implementations
│   ├── __init__.py
│   ├── logistic_regression.py
│   ├── decision_tree.py
│   ├── knn.py
│   ├── naive_bayes.py
│   ├── random_forest.py
│   └── xgboost.py
│
├── utils/                     # Utility functions
│   ├── __init__.py
│   ├── metrics.py            # Evaluation metrics
│   └── data_utils.py        # Data loading utilities
│
└── notebooks/                # Jupyter notebooks (optional)
    ├── 01_data_validation_cleaning.ipynb
    ├── 02_logistic_regression_scratch.ipynb
    ├── 03_knn_scratch.ipynb
    ├── 04_naive_bayes_scratch.ipynb
    ├── 05_decision_tree_scratch.ipynb
    ├── 06_random_forest_scratch.ipynb
    └── 07_xgboost_scratch.ipynb
```

## Technical Implementation Details

### Model Implementation Approach
- **All models implemented from scratch** using NumPy
- **No scikit-learn model classes** used for training
- **Scikit-learn metrics** used for evaluation (as per assignment requirements)
- **Clean, documented code** with proper class structures

### Key Algorithms:
1. **Logistic Regression:** Gradient descent with L2 regularization
2. **Decision Tree:** Gini impurity-based recursive splitting
3. **KNN:** Euclidean distance with majority voting
4. **Naive Bayes:** Gaussian probability density functions
5. **Random Forest:** Bootstrap aggregation with feature subsampling
6. **XGBoost:** Gradient boosting with decision stumps

## Author

[Your Name]  
BITS Pilani - M.Tech (AIML/DSE)  
Machine Learning Course

## License

This project is for academic purposes only.

---

**Note:** Remember to replace placeholder metric values in the comparison table with actual results obtained after training all models through the Streamlit application.
