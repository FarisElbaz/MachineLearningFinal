import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
import os
from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix
import xgboost as xgb
import optuna
from optuna import samplers
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
import tensorflow as tf
import keras_tuner as kt
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.utils.class_weight import compute_class_weight
from datetime import datetime

# =========================================================================
# CONFIGURATION & REPRODUCIBILITY
# =========================================================================
SEED_VALUE = 42
np.random.seed(SEED_VALUE)
tf.random.set_seed(SEED_VALUE)
os.environ['PYTHONHASHSEED'] = str(SEED_VALUE)
os.environ['TF_DETERMINISTIC_OPS'] = '1'
os.environ['TF_CUDNN_DETERMINISTIC'] = '1'

# --- ARTIFACTS DIRECTORY ---
ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(exist_ok=True)

# --- GLOBAL FLAGS ---
# Set USE_SMOTE to True to enable SMOTE, False to disable it.
# This flag controls the entire pipeline behavior regarding oversampling.
USE_SMOTE = True  # <--- TOGGLE THIS TO COMPARE RESULTS

# MODEL_REUSE_MODE: "auto" (load if exists, else tune), "load" (force load), "tune" (force tune)
MODEL_REUSE_MODE = "auto"

# Define suffix for artifacts based on SMOTE usage
SUFFIX = '_smote' if USE_SMOTE else '_no_smote'

# --- PREPROCESSOR PATH (Critical for production inference) ---
PREPROCESSOR_PATH = ARTIFACTS_DIR / f'preprocessor{SUFFIX}.pkl'

print(f"--- Configuration ---")
print(f"USE_SMOTE: {USE_SMOTE}")
print(f"Artifact Suffix: {SUFFIX}")
print(f"Model Reuse Mode: {MODEL_REUSE_MODE}")
print(f"Artifacts Directory: {ARTIFACTS_DIR}")
print(f"---------------------")

# =========================================================================
# 1. DATA LOADING & PREPROCESSING
# =========================================================================

# Load Dataset
try:
    df = pd.read_csv('online_shoppers_intention.csv')
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: 'online_shoppers_intention.csv' not found. Please ensure the file is in the working directory.")
    exit(1)

# Handle Missing Values (if any - though dataset is usually clean)
df.fillna(method='ffill', inplace=True)

# Encode Target Variable
df['Revenue'] = df['Revenue'].astype(int)

# Feature Selection (Dropping non-predictive or redundant columns)
# 'Month' is kept but encoded. 'VisitorType' is kept.
# Dropping 'OperatingSystems', 'Browser', 'Region', 'TrafficType' as they are often less predictive
# and can add noise, but for a full pipeline we might keep them. Let's stick to the notebook logic if possible,
# or a robust standard set. The notebook dropped nothing explicitly in the viewed snippets,
# so we will use all features but ensure correct encoding.
# Actually, let's drop 'OperatingSystems', 'Browser', 'Region', 'TrafficType' to simplify if desired,
# but to be safe and match the notebook's likely intent of using all data, we keep them.

# Define Features and Target
X = df.drop('Revenue', axis=1)
y = df['Revenue']

# Identify Categorical and Numerical Columns
categorical_cols = ['Month', 'VisitorType', 'Weekend']
numerical_cols = [col for col in X.columns if col not in categorical_cols]

# Split Data (Stratified Split to maintain class balance in test set)
# 80% Train, 20% Test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED_VALUE, stratify=y
)

print(f"Training samples: {X_train.shape[0]}")
print(f"Testing samples: {X_test.shape[0]}")

# Define Preprocessing Pipeline
# Numerical: Standard Scaling
# Categorical: One-Hot Encoding
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
    ]
)

# Fit Preprocessor on Training Data ONLY
# This ensures no leakage of test data statistics into the scaler
print("Fitting preprocessor on X_train...")
preprocessor.fit(X_train)

# Save the fitted preprocessor for production use
joblib.dump(preprocessor, PREPROCESSOR_PATH)
print(f"✅ Preprocessor saved to {PREPROCESSOR_PATH}")

# Preprocess X_test for final evaluation (standard procedure)
# Note: For models using pipelines, this might be redundant if the pipeline includes the preprocessor,
# but we need it for the FNN and for manual evaluation steps.
X_test_processed = preprocessor.transform(X_test)

# =========================================================================
# 2. SMOTE VISUALIZATION (NO LEAKAGE)
# =========================================================================
# We only visualize SMOTE effect here. We DO NOT overwrite X_train with SMOTEd data globally.
# SMOTE will be applied inside cross-validation loops or specifically for FNN training split.

if USE_SMOTE:
    print("\n[Visualizing SMOTE Effect - No Data Leakage]")
    # Create a temporary SMOTEd dataset just for checking class distribution
    X_train_temp = preprocessor.transform(X_train)
    smote_viz = SMOTE(random_state=SEED_VALUE)
    X_resampled_viz, y_resampled_viz = smote_viz.fit_resample(X_train_temp, y_train)
    
    print("Original Class Distribution:")
    print(y_train.value_counts(normalize=True))
    print("Resampled Class Distribution (Visualization Only):")
    print(pd.Series(y_resampled_viz).value_counts(normalize=True))
    print("SMOTE will be applied within model pipelines/training splits to prevent leakage.\n")

# =========================================================================
# 3. MODEL 1: LOGISTIC REGRESSION
# =========================================================================
print("\n--- Model 1: Logistic Regression ---")

best_logreg_path = ARTIFACTS_DIR / f'best_logreg{SUFFIX}.pkl'

# Define Pipeline
# If USE_SMOTE is True, we use ImbPipeline which handles SMOTE during cross-validation (fit on train, transform on val)
# If USE_SMOTE is False, we use standard sklearn Pipeline
if USE_SMOTE:
    logreg_pipeline = ImbPipeline([
        ('preprocessor', preprocessor),
        ('smote', SMOTE(random_state=SEED_VALUE)),
        ('classifier', LogisticRegression(max_iter=1000, random_state=SEED_VALUE))
    ])
else:
    logreg_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(max_iter=1000, random_state=SEED_VALUE))
    ])

# Hyperparameter Grid
param_grid_logreg = {
    'classifier__C': [0.01, 0.1, 1, 10],
    'classifier__penalty': ['l2']
}

# Check for existing model
if MODEL_REUSE_MODE != "tune" and best_logreg_path.exists():
    print(f"Loading existing Logistic Regression model from {best_logreg_path}")
    best_logreg = joblib.load(best_logreg_path)
else:
    print("Tuning Logistic Regression...")
    grid_search_logreg = GridSearchCV(
        logreg_pipeline,
        param_grid_logreg,
        cv=5,
        scoring='roc_auc',
        n_jobs=-1
    )
    grid_search_logreg.fit(X_train, y_train)
    best_logreg = grid_search_logreg.best_estimator_
    print(f"Best Params: {grid_search_logreg.best_params_}")
    joblib.dump(best_logreg, best_logreg_path)
    print(f"Saved Logistic Regression model to {best_logreg_path}")

# =========================================================================
# 4. MODEL 2: RANDOM FOREST (OPTUNA)
# =========================================================================
print("\n--- Model 2: Random Forest ---")

best_rf_path = ARTIFACTS_DIR / f'best_rf{SUFFIX}.pkl'
best_rf_params_path = ARTIFACTS_DIR / f'best_rf_params{SUFFIX}.pkl'

def rf_objective(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 50, 200),
        'max_depth': trial.suggest_int('max_depth', 5, 20),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 10),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 4),
        'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2'])
    }
    
    clf = RandomForestClassifier(random_state=SEED_VALUE, n_jobs=-1, **params)
    
    if USE_SMOTE:
        pipeline = ImbPipeline([
            ('preprocessor', preprocessor),
            ('smote', SMOTE(random_state=SEED_VALUE)),
            ('classifier', clf)
        ])
    else:
        pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', clf)
        ])
        
    return cross_val_score(pipeline, X_train, y_train, cv=3, scoring='roc_auc', n_jobs=-1).mean()

if MODEL_REUSE_MODE != "tune" and best_rf_path.exists() and best_rf_params_path.exists():
    print(f"Loading existing Random Forest model from {best_rf_path}")
    best_rf = joblib.load(best_rf_path)
    best_rf_params = joblib.load(best_rf_params_path)
else:
    print("Tuning Random Forest with Optuna...")
    study_rf = optuna.create_study(direction='maximize', sampler=samplers.TPESampler(seed=SEED_VALUE))
    study_rf.optimize(rf_objective, n_trials=20) # Reduced trials for speed in this script
    best_rf_params = study_rf.best_params
    
    # Rebuild best model
    clf = RandomForestClassifier(random_state=SEED_VALUE, n_jobs=-1, **best_rf_params)
    if USE_SMOTE:
        best_rf = ImbPipeline([
            ('preprocessor', preprocessor),
            ('smote', SMOTE(random_state=SEED_VALUE)),
            ('classifier', clf)
        ])
    else:
        best_rf = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', clf)
        ])
    
    best_rf.fit(X_train, y_train)
    joblib.dump(best_rf, best_rf_path)
    joblib.dump(best_rf_params, best_rf_params_path)
    print(f"Saved Random Forest model to {best_rf_path}")

# =========================================================================
# 5. MODEL 3: SVM (OPTUNA)
# =========================================================================
print("\n--- Model 3: SVM ---")

best_svm_path = ARTIFACTS_DIR / f'best_svm{SUFFIX}.pkl'
best_svm_params_path = ARTIFACTS_DIR / f'best_svm_params{SUFFIX}.pkl'

def svm_objective(trial):
    params = {
        'C': trial.suggest_float('C', 0.1, 10, log=True),
        'kernel': trial.suggest_categorical('kernel', ['linear', 'rbf'])
    }
    
    clf = SVC(probability=True, random_state=SEED_VALUE, **params)
    
    if USE_SMOTE:
        pipeline = ImbPipeline([
            ('preprocessor', preprocessor),
            ('smote', SMOTE(random_state=SEED_VALUE)),
            ('classifier', clf)
        ])
    else:
        pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', clf)
        ])
        
    # Using smaller subset for SVM tuning speed if needed, but here using full X_train with low cv
    return cross_val_score(pipeline, X_train, y_train, cv=3, scoring='roc_auc', n_jobs=-1).mean()

if MODEL_REUSE_MODE != "tune" and best_svm_path.exists() and best_svm_params_path.exists():
    print(f"Loading existing SVM model from {best_svm_path}")
    best_svm = joblib.load(best_svm_path)
    best_svm_params = joblib.load(best_svm_params_path)
else:
    print("Tuning SVM with Optuna...")
    study_svm = optuna.create_study(direction='maximize', sampler=samplers.TPESampler(seed=SEED_VALUE))
    study_svm.optimize(svm_objective, n_trials=10) # Reduced trials
    best_svm_params = study_svm.best_params
    
    clf = SVC(probability=True, random_state=SEED_VALUE, **best_svm_params)
    if USE_SMOTE:
        best_svm = ImbPipeline([
            ('preprocessor', preprocessor),
            ('smote', SMOTE(random_state=SEED_VALUE)),
            ('classifier', clf)
        ])
    else:
        best_svm = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', clf)
        ])
        
    best_svm.fit(X_train, y_train)
    joblib.dump(best_svm, best_svm_path)
    joblib.dump(best_svm_params, best_svm_params_path)
    print(f"Saved SVM model to {best_svm_path}")

# =========================================================================
# 6. MODEL 4: XGBOOST (OPTUNA)
# =========================================================================
print("\n--- Model 4: XGBoost ---")

best_xgb_path = ARTIFACTS_DIR / f'best_xgb{SUFFIX}.pkl'
best_xgb_params_path = ARTIFACTS_DIR / f'best_xgb_params{SUFFIX}.pkl'

def xgb_objective(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 50, 200),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'use_label_encoder': False,
        'eval_metric': 'logloss',
        'random_state': SEED_VALUE
    }
    
    clf = xgb.XGBClassifier(**params)
    
    if USE_SMOTE:
        pipeline = ImbPipeline([
            ('preprocessor', preprocessor),
            ('smote', SMOTE(random_state=SEED_VALUE)),
            ('classifier', clf)
        ])
    else:
        pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', clf)
        ])
        
    return cross_val_score(pipeline, X_train, y_train, cv=3, scoring='roc_auc', n_jobs=-1).mean()

if MODEL_REUSE_MODE != "tune" and best_xgb_path.exists() and best_xgb_params_path.exists():
    print(f"Loading existing XGBoost model from {best_xgb_path}")
    best_xgb = joblib.load(best_xgb_path)
    best_xgb_params = joblib.load(best_xgb_params_path)
else:
    print("Tuning XGBoost with Optuna...")
    study_xgb = optuna.create_study(direction='maximize', sampler=samplers.TPESampler(seed=SEED_VALUE))
    study_xgb.optimize(xgb_objective, n_trials=15)
    best_xgb_params = study_xgb.best_params
    
    clf = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=SEED_VALUE, **best_xgb_params)
    if USE_SMOTE:
        best_xgb = ImbPipeline([
            ('preprocessor', preprocessor),
            ('smote', SMOTE(random_state=SEED_VALUE)),
            ('classifier', clf)
        ])
    else:
        best_xgb = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', clf)
        ])
        
    best_xgb.fit(X_train, y_train)
    joblib.dump(best_xgb, best_xgb_path)
    joblib.dump(best_xgb_params, best_xgb_params_path)
    print(f"Saved XGBoost model to {best_xgb_path}")

# =========================================================================
# 7. MODEL 5: FNN (KERAS TUNER)
# =========================================================================
print("\n--- Model 5: Feed Forward Neural Network (FNN) ---")

# FNN Data Preparation
# We must split X_train into Tuner Train and Tuner Val
# SMOTE is applied ONLY to Tuner Train, NOT Tuner Val
X_t_train_raw, X_t_val_raw, y_t_train, y_t_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=SEED_VALUE, stratify=y_train
)

# Preprocess splits
X_t_train_processed = preprocessor.transform(X_t_train_raw)
X_t_val_processed = preprocessor.transform(X_t_val_raw)

# Apply SMOTE to training split if enabled
if USE_SMOTE:
    print("[FNN] Applying SMOTE to Tuner Training Data...")
    smote_fnn = SMOTE(random_state=SEED_VALUE)
    X_tuner_train, y_tuner_train = smote_fnn.fit_resample(X_t_train_processed, y_t_train)
else:
    print("[FNN] Using Original Tuner Training Data (No SMOTE)...")
    X_tuner_train, y_tuner_train = X_t_train_processed, y_t_train

X_tuner_val, y_tuner_val = X_t_val_processed, y_t_val
input_dim = X_tuner_train.shape[1]

# Define Hypermodel
def build_hypermodel(hp):
    model = Sequential()
    num_layers = hp.Int('num_layers', 1, 3)
    
    for i in range(num_layers):
        units = hp.Int(f'units_{i}', min_value=32, max_value=256, step=32)
        activation = hp.Choice(f'activation_{i}', values=['relu', 'elu'])
        model.add(Dense(units, input_shape=(input_dim,) if i == 0 else None, activation=activation))
        
        dropout_rate = hp.Float(f'dropout_{i}', min_value=0.1, max_value=0.5, step=0.1)
        model.add(Dropout(dropout_rate))

    model.add(Dense(1, activation='sigmoid'))
    
    learning_rate = hp.Choice('learning_rate', values=[1e-2, 1e-3, 1e-4])
    optimizer = Adam(learning_rate=learning_rate)
    
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['AUC'])
    return model

# Rebuild function (Fixed KeyError bug)
def rebuild_model_from_hyperparams(hyperparams_dict, input_dim):
    model = Sequential()
    # Use .get() with defaults to prevent KeyErrors
    num_layers = hyperparams_dict.get('num_layers', 2)
    
    for i in range(num_layers):
        units = hyperparams_dict.get(f'units_{i}', 64)
        activation = hyperparams_dict.get(f'activation_{i}', 'relu')
        model.add(Dense(units, input_shape=(input_dim,) if i == 0 else None, activation=activation))
        
        dropout_rate = hyperparams_dict.get(f'dropout_{i}', 0.2)
        model.add(Dropout(dropout_rate))

    model.add(Dense(1, activation='sigmoid'))
    
    learning_rate = hyperparams_dict.get('learning_rate', 1e-3)
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['AUC'])
    return model

best_fnn_hyperparams_path = ARTIFACTS_DIR / f'best_fnn_hyperparams{SUFFIX}.pkl'
best_fnn_weights_path = ARTIFACTS_DIR / f'best_fnn_weights{SUFFIX}.h5'

if MODEL_REUSE_MODE != "tune" and best_fnn_hyperparams_path.exists() and best_fnn_weights_path.exists():
    print(f"Loading existing FNN model from artifacts...")
    best_fnn_hyperparams = joblib.load(best_fnn_hyperparams_path)
    best_fnn = rebuild_model_from_hyperparams(best_fnn_hyperparams, input_dim)
    best_fnn.load_weights(str(best_fnn_weights_path))
else:
    print("Tuning FNN with Keras Tuner...")
    tuner = kt.Hyperband(
        hypermodel=build_hypermodel,
        objective='val_loss',
        max_epochs=20,
        factor=3,
        directory='keras_tuner_dir',
        project_name=f'fnn_tuning_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
    )
    
    early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    
    tuner.search(
        X_tuner_train, y_tuner_train,
        epochs=20,
        validation_data=(X_tuner_val, y_tuner_val),
        callbacks=[early_stopping],
        verbose=1
    )
    
    best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
    best_fnn_hyperparams = best_hps.values
    print(f"Best FNN Hyperparams: {best_fnn_hyperparams}")
    
    # Rebuild and Retrain on full tuner train data (or full X_train processed if desired, but sticking to split for safety)
    # Actually, let's retrain on the tuner split to match the search conditions
    best_fnn = rebuild_model_from_hyperparams(best_fnn_hyperparams, input_dim)
    best_fnn.fit(
        X_tuner_train, y_tuner_train,
        epochs=30,
        validation_data=(X_tuner_val, y_tuner_val),
        callbacks=[early_stopping],
        verbose=1
    )
    
    joblib.dump(best_fnn_hyperparams, best_fnn_hyperparams_path)
    best_fnn.save_weights(str(best_fnn_weights_path))
    print("Saved FNN model artifacts.")

# =========================================================================
# 8. EVALUATION & SUMMARY
# =========================================================================
print("\n--- Final Evaluation ---")

def evaluate_model(name, model, X_test, y_test, is_keras=False):
    if is_keras:
        y_prob = model.predict(X_test).flatten()
        y_pred = (y_prob > 0.5).astype(int)
    else:
        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = model.predict(X_test)
        
    auc = roc_auc_score(y_test, y_prob)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print(f"[{name}] AUC: {auc:.4f}, Accuracy: {acc:.4f}, F1: {f1:.4f}")
    return {'auc': auc, 'accuracy': acc, 'f1': f1}

results = {}
results['Logistic Regression'] = evaluate_model('LogReg', best_logreg, X_test, y_test)
results['Random Forest'] = evaluate_model('RandomForest', best_rf, X_test, y_test)
results['SVM'] = evaluate_model('SVM', best_svm, X_test, y_test)
results['XGBoost'] = evaluate_model('XGBoost', best_xgb, X_test, y_test)
results['FNN'] = evaluate_model('FNN', best_fnn, X_test_processed, y_test, is_keras=True)

# Save Summary
summary_path = ARTIFACTS_DIR / f'summary{SUFFIX}.json'
with open(summary_path, 'w') as f:
    json.dump(results, f, indent=4)

print(f"\nSummary saved to {summary_path}")
print("Done.")
