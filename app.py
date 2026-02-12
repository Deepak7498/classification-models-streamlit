"""Streamlit app for training and evaluating 6 ML models on heart disease data."""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pandas as pd
import json
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from models.logistic_regression import LogisticRegressionScratch
from models.knn import KNNScratch
from models.naive_bayes import GaussianNaiveBayesScratch
from models.xgboost import XGBoostScratch

try:
    from models.decision_tree import DecisionTreeScratch
except ImportError:
    DecisionTreeScratch = None

try:
    from models.random_forest import RandomForestScratch
except ImportError:
    RandomForestScratch = None

from utils.metrics import calculate_classification_metrics, get_confusion_matrix

st.set_page_config(
    page_title="Heart Disease ML Learning Simulator",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

if 'home_model_trained' not in st.session_state:
    st.session_state['home_model_trained'] = False
if 'custom_model_trained' not in st.session_state:
    st.session_state['custom_model_trained'] = False
if 'home_results' not in st.session_state:
    st.session_state['home_results'] = None
if 'custom_results' not in st.session_state:
    st.session_state['custom_results'] = None

st.markdown("""
<style>
    [data-testid="stMetric"] {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #e9ecef;
    }
    .info-panel {
        background: linear-gradient(135deg, #f0f4f8 0%, #e8eef4 100%);
        padding: 1.25rem 1.5rem;
        border-radius: 0.5rem;
        border: 1px solid #d0dae4;
        margin: 0.5rem 0 1rem 0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }
    .info-panel-title {
        font-weight: 600;
        color: #2c3e50;
        margin-bottom: 0.75rem;
        font-size: 1rem;
    }
    .info-panel ul {
        margin: 0.5rem 0 0 0;
        padding-left: 1.25rem;
    }
    .info-panel li {
        margin: 0.35rem 0;
    }
</style>
""", unsafe_allow_html=True)

st.title("Heart Disease ML Learning Simulator")
st.caption("Train and evaluate 6 ML models from scratch on the Heart Disease dataset.")
st.markdown("")

@st.cache_data
def load_default_data():
    """Load train/test from .npy files (cached)."""
    try:
        data_dir = "data"
        X_train = np.load(os.path.join(data_dir, "X_train.npy"))
        y_train = np.load(os.path.join(data_dir, "y_train.npy"))
        X_test = np.load(os.path.join(data_dir, "X_test.npy"))
        y_test = np.load(os.path.join(data_dir, "y_test.npy"))
        
        return X_train, y_train, X_test, y_test
    except FileNotFoundError as e:
        raise FileNotFoundError(f"Data file not found: {e}")
    except Exception as e:
        raise Exception(f"Error loading data: {e}")


def validate_uploaded_csv(df, expected_n_features):
    """Check CSV has target, no NaNs, correct feature count, numeric target."""
    if 'target' not in df.columns:
        return False, "CSV file must contain a 'target' column."
    if df.isnull().any().any():
        missing_cols = df.columns[df.isnull().any()].tolist()
        return False, f"CSV contains missing values in columns: {', '.join(missing_cols)}"
    n_features_uploaded = len(df.columns) - 1
    if n_features_uploaded != expected_n_features:
        return False, f"Column count mismatch. Expected {expected_n_features} feature columns, found {n_features_uploaded}."
    if not pd.api.types.is_numeric_dtype(df['target']):
        return False, "Target column must contain numeric values."
    
    return True, ""


def parse_uploaded_csv(uploaded_file, expected_n_features):
    """Parse and validate CSV; return (X_test, y_test) or (None, None)."""
    try:
        df = pd.read_csv(uploaded_file)
        is_valid, error_message = validate_uploaded_csv(df, expected_n_features)
        if not is_valid:
            st.error(f"❌ CSV Validation Error: {error_message}")
            return None, None
        X_test = df.drop('target', axis=1).values
        y_test = df['target'].values
        
        return X_test, y_test
        
    except Exception as e:
        st.error(f"❌ Error parsing CSV file: {str(e)}")
        return None, None


try:
    X_train_default, y_train_default, X_test_default, y_test_default = load_default_data()
    default_data_loaded = True
except Exception as e:
    st.error(f"❌ Error loading default data: {e}")
    st.stop()
    default_data_loaded = False

st.session_state['X_train'] = X_train_default
st.session_state['y_train'] = y_train_default
st.session_state['X_test'] = X_test_default
st.session_state['y_test'] = y_test_default

MODEL_REGISTRY = {
    "Logistic Regression": LogisticRegressionScratch,
    "K-Nearest Neighbors (KNN)": KNNScratch,
    "Gaussian Naive Bayes": GaussianNaiveBayesScratch,
    "Decision Tree": DecisionTreeScratch,
    "Random Forest": RandomForestScratch,
    "XGBoost": XGBoostScratch
}
ITERATIVE_MODELS = ["Logistic Regression", "XGBoost"]


def create_model(model_key, model_class, hyperparameters):
    """Build model from key + hyperparameters."""
    try:
        if model_key == "logistic_regression":
            return model_class(learning_rate=hyperparameters["learning_rate"], epochs=hyperparameters["epochs"], lambda_reg=hyperparameters["lambda_reg"])
        elif model_key == "knn":
            return model_class(k=hyperparameters["k"])
        elif model_key == "naive_bayes":
            return model_class()
        elif model_key == "decision_tree":
            return model_class(max_depth=hyperparameters["max_depth"])
        elif model_key == "random_forest":
            return model_class(n_trees=hyperparameters["n_trees"], max_depth=hyperparameters["max_depth"])
        elif model_key == "xgboost":
            return model_class(n_estimators=hyperparameters["n_estimators"], learning_rate=hyperparameters["learning_rate"])
        else:
            raise ValueError(f"Unknown model key: {model_key}")
    except Exception as e:
        raise Exception(f"Error creating model: {str(e)}")

st.sidebar.markdown("## ⚙️ Model Configuration")
st.sidebar.caption("Select model and adjust hyperparameters.")
model_names = list(MODEL_REGISTRY.keys())
selected_model_name = st.sidebar.selectbox("Select Model", options=model_names, index=0, help="Choose a machine learning algorithm")
selected_model_class = MODEL_REGISTRY[selected_model_name]

if selected_model_name == "Logistic Regression":
    selected_model_key = "logistic_regression"
elif selected_model_name == "K-Nearest Neighbors (KNN)":
    selected_model_key = "knn"
elif selected_model_name == "Gaussian Naive Bayes":
    selected_model_key = "naive_bayes"
elif selected_model_name == "Decision Tree":
    selected_model_key = "decision_tree"
elif selected_model_name == "Random Forest":
    selected_model_key = "random_forest"
elif selected_model_name == "XGBoost":
    selected_model_key = "xgboost"
else:
    selected_model_key = "unknown"

st.sidebar.markdown("### Hyperparameters")
hyperparameters = {}
if selected_model_key == "logistic_regression":
    hyperparameters["learning_rate"] = st.sidebar.slider("Learning Rate", 0.001, 0.1, 0.01, 0.001, format="%.3f")
    hyperparameters["epochs"] = st.sidebar.slider("Epochs", 100, 5000, 1000, 100)
    hyperparameters["lambda_reg"] = st.sidebar.slider("L2 Regularization", 0.0, 1.0, 0.0, 0.01)
elif selected_model_key == "knn":
    hyperparameters["k"] = st.sidebar.slider("Number of Neighbors (k)", 1, 20, 5, 1)
elif selected_model_key == "naive_bayes":
    st.sidebar.info("ℹ️ Gaussian Naive Bayes has no hyperparameters.")
elif selected_model_key == "decision_tree":
    hyperparameters["max_depth"] = st.sidebar.slider("Max Depth", 2, 20, 5, 1)
elif selected_model_key == "random_forest":
    hyperparameters["n_trees"] = st.sidebar.slider("Number of Trees", 5, 50, 15, 1)
    hyperparameters["max_depth"] = st.sidebar.slider("Max Depth", 2, 20, 5, 1)
elif selected_model_key == "xgboost":
    hyperparameters["n_estimators"] = st.sidebar.slider("Number of Estimators", 10, 100, 20, 5)
    hyperparameters["learning_rate"] = st.sidebar.slider("Learning Rate", 0.01, 0.5, 0.1, 0.01, format="%.2f")

def train_logistic_regression_with_tracking(model, X_train, y_train, X_test, y_test, epochs, track_interval=50):
    """Train LR with loss/accuracy tracking for plots."""
    X_train = np.array(X_train)
    y_train = np.array(y_train).reshape(-1, 1)
    X_test = np.array(X_test)
    y_test = np.array(y_test)
    n_samples, n_features = X_train.shape
    model.weights = np.zeros((n_features, 1))
    model.bias = 0.0
    losses, accuracies, iterations = [], [], []
    for epoch in range(epochs):
        z = np.dot(X_train, model.weights) + model.bias
        predictions = model._sigmoid(z)
        epsilon = 1e-15
        predictions_clipped = np.clip(predictions, epsilon, 1 - epsilon)
        loss = -np.mean(y_train * np.log(predictions_clipped) + (1 - y_train) * np.log(1 - predictions_clipped))
        if model.lambda_reg > 0:
            loss += (model.lambda_reg / (2 * n_samples)) * np.sum(model.weights ** 2)
        dw = (1 / n_samples) * np.dot(X_train.T, (predictions - y_train))
        db = (1 / n_samples) * np.sum(predictions - y_train)
        if model.lambda_reg > 0:
            dw += (model.lambda_reg / n_samples) * model.weights
        model.weights -= model.learning_rate * dw
        model.bias -= model.learning_rate * db
        if epoch % track_interval == 0 or epoch == epochs - 1:
            z_test = np.dot(X_test, model.weights) + model.bias
            pred_proba = model._sigmoid(z_test)
            y_pred_test = (pred_proba >= 0.5).astype(int).flatten()
            acc = accuracy_score(y_test, y_pred_test)
            losses.append(loss)
            accuracies.append(acc)
            iterations.append(epoch)
    return losses, accuracies, iterations

def train_xgboost_with_tracking(model, X_train, y_train, X_test, y_test, track_interval=2):
    """Train XGBoost with accuracy tracking for plots."""
    X_train = np.array(X_train)
    y_train = np.array(y_train)
    X_test = np.array(X_test)
    y_test = np.array(y_test)
    mean_label = np.mean(y_train)
    if mean_label == 0: mean_label = 1e-10
    elif mean_label == 1: mean_label = 1 - 1e-10
    model.initial_prediction = np.log(mean_label / (1 - mean_label))
    predictions = np.full(y_train.shape, model.initial_prediction)
    losses, accuracies, iterations = [], [], []
    model.stumps = []
    for i in range(model.n_estimators):
        residuals = model._compute_residuals(y_train, predictions)
        stump = model._train_stump(X_train, residuals)
        model.stumps.append(stump)
        stump_predictions = model._stump_predict(X_train, stump['feature'], stump['threshold'], stump['left_value'], stump['right_value'])
        predictions += model.learning_rate * stump_predictions
        if i % track_interval == 0 or i == model.n_estimators - 1:
            test_predictions = np.full(y_test.shape, model.initial_prediction)
            for j in range(i + 1):
                stump_preds = model._stump_predict(X_test, model.stumps[j]['feature'], model.stumps[j]['threshold'], model.stumps[j]['left_value'], model.stumps[j]['right_value'])
                test_predictions += model.learning_rate * stump_preds
            test_probs = 1 / (1 + np.exp(-np.clip(test_predictions, -500, 500)))
            y_pred_test = (test_probs >= 0.5).astype(int)
            acc = accuracy_score(y_test, y_pred_test)
            losses.append(0)  # placeholder
            accuracies.append(acc)
            iterations.append(i)
    return losses, accuracies, iterations

tab1, tab2 = st.tabs(["🏠 Home", "📤 Custom Data (Train using CSV)"])

with tab1:
    st.markdown("## 📊 Dataset Overview")
    st.caption("Using default heart disease dataset.")
    st.markdown("")
    st.markdown("""
    <div class="info-panel">
        <div class="info-panel-title">📋 Dataset Information</div>
        <table style="width:100%; border-collapse: collapse;">
            <tr><td style="padding:0.25rem 0.5rem 0.25rem 0;"><strong>Dataset name:</strong></td><td style="padding:0.25rem 0;">Heart Disease</td></tr>
            <tr><td style="padding:0.25rem 0.5rem 0.25rem 0;"><strong>Features:</strong></td><td style="padding:0.25rem 0;">13</td></tr>
            <tr><td style="padding:0.25rem 0.5rem 0.25rem 0;"><strong>Target:</strong></td><td style="padding:0.25rem 0;">Binary (0/1)</td></tr>
            <tr><td style="padding:0.25rem 0.5rem 0.25rem 0;"><strong>Task type:</strong></td><td style="padding:0.25rem 0;">Classification</td></tr>
        </table>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Training Samples", X_train_default.shape[0])
    with col2:
        st.metric("Test Samples", X_test_default.shape[0])
    with col3:
        st.metric("Features", X_train_default.shape[1])
    with col4:
        st.metric("Classes", len(np.unique(y_train_default)))
    st.markdown("")
    st.divider()
    st.markdown("## 📊 Automatic Model Comparison")
    st.caption("Train & compare all 6 models on the same dataset for a fair comparison.")
    evaluate_all_button = st.button("🚀 Compare All Models", type="primary", key="compare_all_home")
    st.markdown("")

    if evaluate_all_button:
        X_train = X_train_default
        y_train = y_train_default
        X_test = X_test_default
        y_test = y_test_default
        default_hyperparameters = {
            "logistic_regression": {
                "learning_rate": 0.01,
                "epochs": 1000,
                "lambda_reg": 0.0
            },
            "knn": {
                "k": 5
            },
            "naive_bayes": {},
            "decision_tree": {
                "max_depth": 5
            },
            "random_forest": {
                "n_trees": 15,
                "max_depth": 5
            },
            "xgboost": {
                "n_estimators": 20,
                "learning_rate": 0.1
            }
        }
        model_key_mapping = {
            "Logistic Regression": "logistic_regression",
            "K-Nearest Neighbors (KNN)": "knn",
            "Gaussian Naive Bayes": "naive_bayes",
            "Decision Tree": "decision_tree",
            "Random Forest": "random_forest",
            "XGBoost": "xgboost"
        }
        
        results = {}
        best_custom_accuracy = -1.0
        best_custom_y_pred = None
        best_custom_model_name = None
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Train and evaluate each model
        model_names_list = list(MODEL_REGISTRY.keys())
        total_models = len(model_names_list)
        for idx, model_name in enumerate(model_names_list):
            model_class = MODEL_REGISTRY[model_name]
            model_key = model_key_mapping[model_name]
            if model_class is None:
                status_text.text(f"⏭️ Skipping {model_name} (not implemented)")
                results[model_name] = {
                    "accuracy": None,
                    "auc": None,
                    "precision": None,
                    "recall": None,
                    "f1": None,
                    "mcc": None,
                    "status": "Not Implemented"
                }
                progress_bar.progress((idx + 1) / total_models)
                continue
            
            try:
                status_text.text(f"🔄 Training {model_name}... ({idx + 1}/{total_models})")
                progress_bar.progress((idx + 0.3) / total_models)
                hyperparams = default_hyperparameters.get(model_key, {})
                model = create_model(model_key, model_class, hyperparams)
                if model_name in ITERATIVE_MODELS:
                    model.fit(X_train, y_train)
                else:
                    model.fit(X_train, y_train)
                
                progress_bar.progress((idx + 0.6) / total_models)
                
                # Make predictions
                y_pred = model.predict(X_test)
                
                y_prob = None
                if hasattr(model, 'predict_proba'):
                    try:
                        y_prob = model.predict_proba(X_test)
                        if y_prob.ndim > 1:
                            if y_prob.shape[1] == 1:
                                y_prob = y_prob.flatten()
                            elif y_prob.shape[1] == 2:
                                y_prob = y_prob[:, 1]
                    except Exception as e:
                        y_prob = None
                
                progress_bar.progress((idx + 0.8) / total_models)
                metrics = calculate_classification_metrics(y_test, y_pred, y_prob)
                results[model_name] = {
                    "accuracy": round(metrics['accuracy'], 4),
                    "auc": round(metrics['auc'], 4) if metrics['auc'] is not None else None,
                    "precision": round(metrics['precision'], 4),
                    "recall": round(metrics['recall'], 4),
                    "f1": round(metrics['f1_score'], 4),
                    "mcc": round(metrics['matthews_corrcoef'], 4),
                    "status": "Success"
                }
                
                _use_custom = st.session_state.get('use_custom_test', False)
                if _use_custom and metrics['accuracy'] is not None and metrics['accuracy'] > best_custom_accuracy:
                    best_custom_accuracy = metrics['accuracy']
                    best_custom_y_pred = y_pred.copy()
                    best_custom_model_name = model_name
                
                progress_bar.progress((idx + 1) / total_models)
                
            except Exception as e:
                status_text.text(f"❌ Error training {model_name}: {str(e)}")
                results[model_name] = {
                    "accuracy": None,
                    "auc": None,
                    "precision": None,
                    "recall": None,
                    "f1": None,
                    "mcc": None,
                    "status": f"Error: {str(e)[:50]}"
                }
                progress_bar.progress((idx + 1) / total_models)
        
        st.session_state['all_results'] = results
        st.session_state['home_compare_results'] = results
        
        if st.session_state.get('use_custom_test') and best_custom_y_pred is not None:
            st.session_state['custom_eval_y_pred'] = best_custom_y_pred
            st.session_state['custom_eval_y_test'] = y_test.copy()
            st.session_state['custom_eval_model_name'] = best_custom_model_name
        
        status_text.text("✅ All models evaluated successfully!")
        progress_bar.progress(1.0)
        st.success("🎉 All models have been trained and evaluated!")

    if st.session_state.get('home_compare_results'):
        results = st.session_state['home_compare_results']
        st.markdown("")
        st.markdown("### 📈 Model Comparison Table")
        st.caption("All models trained and evaluated on the same dataset.")
        
        comparison_data = {
            "ML Model Name": [],
            "Accuracy": [],
            "AUC": [],
            "Precision": [],
            "Recall": [],
            "F1": [],
            "MCC": []
        }
        
        for model_name, metrics in results.items():
            comparison_data["ML Model Name"].append(model_name)
            comparison_data["Accuracy"].append(
                f"{metrics['accuracy']:.4f}" if metrics['accuracy'] is not None else "N/A"
            )
            comparison_data["AUC"].append(
                f"{metrics['auc']:.4f}" if metrics['auc'] is not None else "N/A"
            )
            comparison_data["Precision"].append(
                f"{metrics['precision']:.4f}" if metrics['precision'] is not None else "N/A"
            )
            comparison_data["Recall"].append(
                f"{metrics['recall']:.4f}" if metrics['recall'] is not None else "N/A"
            )
            comparison_data["F1"].append(
                f"{metrics['f1']:.4f}" if metrics['f1'] is not None else "N/A"
            )
            comparison_data["MCC"].append(
                f"{metrics['mcc']:.4f}" if metrics['mcc'] is not None else "N/A"
            )
        
        df_comparison = pd.DataFrame(comparison_data)
        st.dataframe(df_comparison, use_container_width=True, hide_index=True)
        
        st.subheader("📋 Export Metrics for README")
        st.markdown("**Copy the metrics below** and paste them into your README.md comparison table.")
        
        st.markdown("### Markdown Table Format:")
        st.code(
            "| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |\n"
            "| --- | --- | --- | --- | --- | --- | --- |",
            language="markdown"
        )
        
        markdown_rows = []
        for model_name, metrics in results.items():
            acc = f"{metrics['accuracy']:.4f}" if metrics['accuracy'] is not None else "N/A"
            auc = f"{metrics['auc']:.4f}" if metrics['auc'] is not None else "N/A"
            prec = f"{metrics['precision']:.4f}" if metrics['precision'] is not None else "N/A"
            rec = f"{metrics['recall']:.4f}" if metrics['recall'] is not None else "N/A"
            f1 = f"{metrics['f1']:.4f}" if metrics['f1'] is not None else "N/A"
            mcc = f"{metrics['mcc']:.4f}" if metrics['mcc'] is not None else "N/A"
            markdown_rows.append(f"| {model_name} | {acc} | {auc} | {prec} | {rec} | {f1} | {mcc} |")
        
        markdown_table = "| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |\n"
        markdown_table += "| --- | --- | --- | --- | --- | --- | --- |\n"
        markdown_table += "\n".join(markdown_rows)
        st.code(markdown_table, language="markdown")
        
        st.markdown("### Python Dictionary Format:")
        st.code(str(results), language="python")
        
        results_json = json.dumps(results, indent=2)
        st.download_button(
            label="📥 Download Results as JSON",
            data=results_json,
            file_name="model_comparison_results.json",
            mime="application/json",
            key="download_home_results"
        )

    # ========== Home tab: Single-model training ==========
    st.divider()
    st.markdown("## 🚀 Model Training")
    st.caption("Select model and hyperparameters in the sidebar. Train on the default dataset.")
    st.markdown("")

    train_button = st.button("🎯 Train Model", type="primary", key="train_home")

    if train_button:
        st.session_state['home_model_trained'] = True
        st.markdown("### 🚀 Training in Progress")
        st.markdown("")
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            status_text.text("Initializing model...")
            progress_bar.progress(10)
            
            if selected_model_class is None:
                raise ImportError(f"{selected_model_name} is not implemented.")
            
            model = create_model(selected_model_key, selected_model_class, hyperparameters)
            is_iterative = selected_model_name in ITERATIVE_MODELS
            
            X_train = X_train_default
            y_train = y_train_default
            X_test = X_test_default
            y_test = y_test_default
            
            if is_iterative:
                status_text.text("Training model... improving predictions step by step")
                progress_bar.progress(20)
                if selected_model_key == "logistic_regression":
                    track_interval = max(1, hyperparameters["epochs"] // 50)
                    losses, accuracies, iterations = train_logistic_regression_with_tracking(
                        model, X_train, y_train, X_test, y_test,
                        hyperparameters["epochs"], track_interval
                    )
                elif selected_model_key == "xgboost":
                    track_interval = max(1, hyperparameters["n_estimators"] // 20)
                    losses, accuracies, iterations = train_xgboost_with_tracking(
                        model, X_train, y_train, X_test, y_test, track_interval
                    )
                progress_bar.progress(70)
            else:
                status_text.text("Training model... This model learns instantly from data")
                progress_bar.progress(30)
                model.fit(X_train, y_train)
                losses, accuracies, iterations = None, None, None
            
            status_text.text("Making predictions...")
            progress_bar.progress(80)
            y_pred = model.predict(X_test)
            
            y_prob = None
            if hasattr(model, 'predict_proba'):
                try:
                    y_prob = model.predict_proba(X_test)
                    if y_prob.ndim > 1:
                        if y_prob.shape[1] == 1:
                            y_prob = y_prob.flatten()
                        elif y_prob.shape[1] == 2:
                            y_prob = y_prob[:, 1]
                except Exception as e:
                    y_prob = None
            
            progress_bar.progress(90)
            metrics = calculate_classification_metrics(y_test, y_pred, y_prob)
            cm = get_confusion_matrix(y_test, y_pred)
            progress_bar.progress(100)
            status_text.text("✅ Training complete!")
            
            st.session_state['home_results'] = {
                'model': model,
                'metrics': metrics,
                'confusion_matrix': cm,
                'y_test': y_test,
                'y_pred': y_pred,
                'model_name': selected_model_name,
                'hyperparameters': hyperparameters,
                'is_iterative': is_iterative,
                'losses': losses,
                'accuracies': accuracies,
                'iterations': iterations
            }
            
        except Exception as e:
            st.error(f"❌ Error during training: {str(e)}")
            st.exception(e)
            progress_bar.empty()
            status_text.empty()

    if st.session_state.get('home_results'):
        hr = st.session_state['home_results']
        st.markdown("---")
        st.header("📊 Final Evaluation Results")
        st.success("✅ Model evaluated successfully on test dataset")
        st.markdown("")
        
        st.markdown("### 📈 Model Performance")
        m = hr['metrics']
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Accuracy", f"{m['accuracy']:.2%}")
        with m2:
            st.metric("Precision", f"{m['precision']:.2%}")
        with m3:
            st.metric("Recall", f"{m['recall']:.2%}")
        with m4:
            st.metric("F1 Score", f"{m['f1_score']:.2%}")
        st.markdown("")
        st.progress(float(m['accuracy']), text=f"Overall accuracy: {m['accuracy']:.1%}")
        if m['accuracy'] > 0.85:
            st.markdown(":green[**Excellent** — Model accuracy exceeds 85%]")
        st.markdown("")
        
        with st.expander("More metrics (MCC, AUC)", expanded=False):
            c1, c2 = st.columns(2)
            with c1:
                st.metric("MCC", f"{m['matthews_corrcoef']:.4f}")
            with c2:
                auc_val = f"{m['auc']:.4f}" if m['auc'] is not None else "N/A"
                st.metric("AUC", auc_val)
        st.markdown("")
        st.markdown("---")
        
        st.markdown("### 📉 Confusion Matrix")
        y_test_r = hr['y_test']
        y_pred_r = hr['y_pred']
        cm_r = hr['confusion_matrix']
        try:
            classes = np.unique(np.concatenate([y_test_r, y_pred_r]))
            if len(classes) == 2:
                tn, fp, fn, tp = cm_r.ravel()
                cm_annot = np.array([[f"TN\n{tn}", f"FP\n{fp}"], [f"FN\n{fn}", f"TP\n{tp}"]])
                st.caption("**TN** = True Negative  |  **FP** = False Positive  |  **FN** = False Negative  |  **TP** = True Positive")
            else:
                cm_annot = None
            fig, ax = plt.subplots(figsize=(7, 5))
            x_labels = [f"Predicted {c}" for c in classes]
            y_labels = [f"Actual {c}" for c in classes]
            sns.heatmap(cm_r, annot=cm_annot if cm_annot is not None else True, fmt='' if cm_annot is not None else 'd',
                cmap='Blues', ax=ax, cbar_kws={'label': 'Count'}, xticklabels=x_labels, yticklabels=y_labels,
                linewidths=0.5, linecolor='white')
            ax.set_xlabel('')
            ax.set_ylabel('')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        except Exception as e:
            st.error(f"❌ Error displaying confusion matrix: {str(e)}")
        st.markdown("")
        st.markdown("---")
        
        st.markdown("### 🔍 Predictions Preview")
        n_show = min(15, len(y_test_r))
        df_preview = pd.DataFrame({
            "Actual": y_test_r[:n_show],
            "Predicted": y_pred_r[:n_show],
            "Correct": ["✅" if a == p else "❌" for a, p in zip(y_test_r[:n_show], y_pred_r[:n_show])]
        })
        st.dataframe(df_preview, use_container_width=True, hide_index=True)
        st.caption("Showing first 15 predictions")
        st.markdown("")
        with st.expander("ℹ️ Model Details", expanded=False):
            st.markdown(f"**Model:** {hr.get('model_name', selected_model_name)}")
            st.markdown("**Hyperparameters:**")
            for key, value in hr.get('hyperparameters', hyperparameters).items():
                st.text(f"  • {key}: {value}")

HEART_DISEASE_COLUMNS = "age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, target"

with tab2:
    st.markdown("## 📤 Upload Custom CSV Dataset")
    st.markdown("")
    
    # Info panel: Heart Disease structured CSV only
    st.markdown("""
    <div class="info-panel">
        <div class="info-panel-title">ℹ️ Only Heart Disease–structured CSV is allowed</div>
        <p style="margin:0 0 0.75rem 0; color:#34495e;">Your CSV must match the Heart Disease dataset format. Upload requirements:</p>
        <ul>
            <li><strong>13 feature columns</strong> (same as training data)</li>
            <li>One column named <strong><code>target</code></strong></li>
            <li><strong>No missing values</strong> in any cell</li>
            <li><strong>Numeric target</strong> with values 0 or 1</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("**Expected column names:**")
    st.code(HEART_DISEASE_COLUMNS, language=None)
    st.markdown("")
    
    uploaded_file_custom = st.file_uploader(
        "Choose a CSV file",
        type=['csv'],
        key="custom_csv_upload"
    )
    
    X_custom = st.session_state.get('X_custom', None)
    y_custom = st.session_state.get('y_custom', None)
    
    if uploaded_file_custom is not None:
        expected_n_features = X_train_default.shape[1]
        X_parsed, y_parsed = parse_uploaded_csv(uploaded_file_custom, expected_n_features)
        if X_parsed is not None and y_parsed is not None:
            X_custom = X_parsed
            y_custom = y_parsed
            st.session_state['X_custom'] = X_custom
            st.session_state['y_custom'] = y_custom
            st.session_state.pop('custom_results', None)
            st.session_state.pop('custom_model_trained', None)  # Clear old results on new upload
            st.success("✅ Custom dataset loaded successfully")
    
    if X_custom is not None and y_custom is not None:
        st.markdown("")
        st.markdown("### 🚀 Train on Uploaded Data")
        st.caption("Model trains on default training data, then predicts on your uploaded dataset.")
        train_custom_button = st.button("🚀 Train on Uploaded Data & Show Results", type="primary", key="train_custom")
        
        if train_custom_button:
            progress_bar = st.progress(0)
            status_text = st.empty()
            try:
                status_text.text("Training model...")
                progress_bar.progress(20)
                if selected_model_class is None:
                    raise ImportError(f"{selected_model_name} is not implemented.")
                model = create_model(selected_model_key, selected_model_class, hyperparameters)
                is_iterative = selected_model_name in ITERATIVE_MODELS
                
                if is_iterative:
                    if selected_model_key == "logistic_regression":
                        track_interval = max(1, hyperparameters["epochs"] // 50)
                        train_logistic_regression_with_tracking(model, X_train_default, y_train_default, X_custom, y_custom, hyperparameters["epochs"], track_interval)
                    elif selected_model_key == "xgboost":
                        track_interval = max(1, hyperparameters["n_estimators"] // 20)
                        train_xgboost_with_tracking(model, X_train_default, y_train_default, X_custom, y_custom, track_interval)
                    progress_bar.progress(70)
                else:
                    model.fit(X_train_default, y_train_default)
                
                progress_bar.progress(90)
                y_pred_custom = model.predict(X_custom)
                progress_bar.progress(100)
                status_text.text("✅ Done!")
                
                results_df = pd.DataFrame({"Actual": y_custom, "Predicted": y_pred_custom})
                results_df["Correct"] = results_df["Actual"] == results_df["Predicted"]
                st.session_state['custom_model_trained'] = True
                st.session_state['custom_results'] = {
                    'results_df': results_df,
                    'y_pred': y_pred_custom,
                }
                
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
                progress_bar.empty()
                status_text.empty()
        
        if st.session_state.get('custom_results'):
            cr = st.session_state['custom_results']
            results_df = cr['results_df']
            st.markdown("---")
            st.markdown("## 🔍 Prediction Results on Uploaded Data")
            st.markdown("")
            total_correct = (results_df["Actual"] == results_df["Predicted"]).sum()
            total_incorrect = len(results_df) - total_correct
            accuracy = total_correct / len(results_df) if len(results_df) > 0 else 0
            m1, m2, m3 = st.columns(3)
            with m1:
                st.metric("Accuracy", f"{accuracy * 100:.2f}%")
            with m2:
                st.metric("Total Correct", total_correct)
            with m3:
                st.metric("Total Incorrect", total_incorrect)
            st.markdown("")
            results_df_display = results_df.copy()
            results_df_display["Correct"] = results_df_display["Correct"].map({True: "✅", False: "❌"})
            st.dataframe(results_df_display.head(20), use_container_width=True, hide_index=True)
            st.caption("Showing first 20 rows")

