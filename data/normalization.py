"""
Feature normalization module.
"""

import pandas as pd
from sklearn.preprocessing import StandardScaler


def normalize_features(df: pd.DataFrame, feature_cols: list, 
                      scaler=None, fit: bool = True):
    """
    Normalize feature columns using StandardScaler.
    
    Args:
        df: DataFrame with features
        feature_cols: List of column names to normalize
        scaler: Pre-fitted scaler (if fit=False)
        fit: Whether to fit the scaler (True) or use existing (False)
    
    Returns:
        Tuple of (normalized DataFrame, fitted scaler)
    """
    if scaler is None:
        scaler = StandardScaler()
    
    df_normalized = df.copy()
    
    if fit:
        df_normalized[feature_cols] = scaler.fit_transform(df[feature_cols])
    else:
        df_normalized[feature_cols] = scaler.transform(df[feature_cols])
    
    return df_normalized, scaler

