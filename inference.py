import joblib
import pandas as pd
import numpy as np
import os
from pathlib import Path
from xgboost import XGBClassifier

# Constants
ARTIFACTS_DIR = Path('artifacts')
CLUSTERING_COLS = ['Administrative_Duration', 'Informational_Duration', 'ProductRelated_Duration', 'BounceRates', 'ExitRates']

# Global variables for caching
_preprocessor = None
_model = None
_kmeans_scaler = None
_kmeans_model = None

def load_artifacts():
    """
    Loads the preprocessor, model, and clustering artifacts if they are not already loaded.
    """
    global _preprocessor, _model, _kmeans_scaler, _kmeans_model
    
    try:
        # Load Preprocessor
        if _preprocessor is None:
            preprocessor_path = ARTIFACTS_DIR / 'preprocessor_no_smote.pkl'
            if not preprocessor_path.exists():
                 raise FileNotFoundError(f"Preprocessor not found at {preprocessor_path}")
            _preprocessor = joblib.load(preprocessor_path)
        
        # Load Model
        if _model is None:
            model_path = ARTIFACTS_DIR / 'best_xgb_no_smote.pkl'
            if not model_path.exists():
                 raise FileNotFoundError(f"Model not found at {model_path}")
            _model = joblib.load(model_path)

        # Load Clustering Artifacts
        if _kmeans_scaler is None:
            scaler_path = ARTIFACTS_DIR / 'kmeans_scaler.pkl'
            if not scaler_path.exists():
                raise FileNotFoundError(f"KMeans scaler not found at {scaler_path}")
            _kmeans_scaler = joblib.load(scaler_path)

        if _kmeans_model is None:
            kmeans_path = ARTIFACTS_DIR / 'kmeans_clustering_model.pkl'
            if not kmeans_path.exists():
                 raise FileNotFoundError(f"KMeans model not found at {kmeans_path}")
            _kmeans_model = joblib.load(kmeans_path)
            
    except Exception as e:
        print(f"Error loading artifacts: {e}")
        raise e

    return _preprocessor, _model, _kmeans_scaler, _kmeans_model

def predict(data: pd.DataFrame):
    """
    Preprocesses the input data (including feature engineering) and returns predictions.
    
    Args:
        data (pd.DataFrame): The input data for prediction.
        
    Returns:
        tuple: (predictions, probabilities)
    """
    preprocessor, model, kmeans_scaler, kmeans_model = load_artifacts()
    
    try:
        # 1. Feature Engineering: Visitor_Cluster
        # Ensure we work on a copy to avoid side effects
        data = data.copy()
        
        # Extract columns for clustering
        if not all(col in data.columns for col in CLUSTERING_COLS):
             missing = [col for col in CLUSTERING_COLS if col not in data.columns]
             raise ValueError(f"Missing columns for clustering: {missing}")
             
        X_clustering = data[CLUSTERING_COLS]
        
        # Scale and predict cluster
        X_clustering_scaled = kmeans_scaler.transform(X_clustering)
        clusters = kmeans_model.predict(X_clustering_scaled)
        
        # Add Cluster feature
        data['Visitor_Cluster'] = clusters
        
        # 2. Main Preprocessing
        # Fix: The preprocessor returns a sparse matrix or numpy array.
        # XGBoost loaded directly expects DMatrix or might have issues if feature names mismatch from training pipeline
        # But here 'model' is likely the Pipeline object from the pickle!
        # WAIT: The error "ValueError: X has 78 features, but ColumnTransformer is expecting 18 features as input."
        # This implies 'model' is actually the Full Pipeline?
        # Let's check what 'best_xgb_no_smote.pkl' contains. 
        # In the notebook: 
        #   final_xgb_pipeline = Pipeline([ ('preprocessor', preprocessor), ('classifier', xgb_model) ])
        #   joblib.dump(final_xgb_pipeline, best_xgb_path)
        # SO, 'model' IS the pipeline. It contains the preprocessor already!
        
        # If 'model' is the pipeline, we should NOT preprocess manually OR we should access the classifier step.
        # The notebook saved: `best_xgb.pkl` is the entire pipeline.
        
        # Option 1: Use the loaded 'model' (pipeline) to predict directly on raw data (with Visitor_Cluster).
        # We don't need `_preprocessor` if `_model` is the full pipeline.
        
        # Let's inspect the loaded model type or just assume it is the pipeline based on the error.
        # The error says "ColumnTransformer is expecting 18 features".
        # This happens because we are passing 'X_processed' (78 features) to 'model.predict'.
        # If 'model' is the pipeline, it tries to run 'preprocessor.transform' on 'X_processed', which fails.
        
        # Correct approach: Pass the DataFrame (with Visitor_Cluster) directly to the pipeline model.
        
        # Make prediction using the pipeline directly
        predictions = model.predict(data)
        
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(data)[:, 1]
        else:
            probabilities = predictions.astype(float) 
            
        return predictions, probabilities
        
    except Exception as e:
        print(f"Error during prediction: {e}")
        # If the above assumption is wrong and model is just the classifier, we need to know.
        # But the error trace mentions "sklearn\pipeline.py", line 787, in predict: Xt = transform.transform(Xt)
        # This confirms 'model' IS a Pipeline.
        raise e
