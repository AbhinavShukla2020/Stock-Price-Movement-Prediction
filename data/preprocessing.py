"""
Data preprocessing module for creating time-series sequences.
"""

import pandas as pd
import numpy as np
from typing import Tuple, List
from sklearn.model_selection import train_test_split
from .normalization import normalize_features


def create_sequences(data: np.ndarray, targets: np.ndarray, 
                    sequence_length: int = 60) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create time-series sequences from data and targets.
    
    Args:
        data: Array of shape (n_samples, n_features)
        targets: Array of shape (n_samples,)
        sequence_length: Length of each sequence (lookback window)
    
    Returns:
        Tuple of (sequences, targets) where sequences is (n_sequences, sequence_length, n_features)
    """
    X, y = [], []
    
    for i in range(len(data) - sequence_length):
        X.append(data[i:i + sequence_length])
        y.append(targets[i + sequence_length])
    
    return np.array(X), np.array(y)


def prepare_data_for_training(df: pd.DataFrame, feature_cols: List[str],
                              target_col: str = 'Target',
                              sequence_length: int = 60,
                              test_size: float = 0.2,
                              val_size: float = 0.1,
                              random_state: int = 42) -> dict:
    """
    Prepare data for LSTM training with train/val/test splits.
    
    Args:
        df: DataFrame with features and target
        feature_cols: List of feature column names
        target_col: Name of target column
        sequence_length: Length of sequences
        test_size: Proportion of data for testing
        val_size: Proportion of training data for validation
        random_state: Random seed
    
    Returns:
        Dictionary containing:
        - X_train, y_train: Training sequences and targets
        - X_val, y_val: Validation sequences and targets
        - X_test, y_test: Test sequences and targets
        - scaler: Fitted scaler for features
    """
    # Remove rows with missing target
    df = df.dropna(subset=[target_col])
    
    # Extract features and target
    features = df[feature_cols].values
    targets = df[target_col].values
    
    # Normalize features
    features_normalized, scaler = normalize_features(
        pd.DataFrame(features, columns=feature_cols),
        feature_cols,
        fit=True
    )
    features_normalized = features_normalized.values
    
    # Create sequences
    X, y = create_sequences(features_normalized, targets, sequence_length)
    
    # Remove any sequences with NaN targets
    valid_mask = ~np.isnan(y)
    X = X[valid_mask]
    y = y[valid_mask]
    
    # Split into train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, shuffle=False
    )
    
    # Split train into train/val
    val_size_adjusted = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=val_size_adjusted, random_state=random_state, shuffle=False
    )
    
    return {
        'X_train': X_train,
        'y_train': y_train,
        'X_val': X_val,
        'y_val': y_val,
        'X_test': X_test,
        'y_test': y_test,
        'scaler': scaler
    }


def prepare_multi_stock_data(df: pd.DataFrame, feature_cols: List[str],
                             target_col: str = 'Target',
                             sequence_length: int = 60,
                             test_size: float = 0.2,
                             val_size: float = 0.1,
                             random_state: int = 42) -> dict:
    """
    Prepare data from multiple stocks for training.
    Combines sequences from all stocks.
    
    Args:
        df: Multi-index DataFrame (Ticker, Date) with features and target
        feature_cols: List of feature column names
        target_col: Name of target column
        sequence_length: Length of sequences
        test_size: Proportion of data for testing
        val_size: Proportion of training data for validation
        random_state: Random seed
    
    Returns:
        Dictionary with train/val/test splits and scaler
    """
    all_sequences_X = []
    all_sequences_y = []
    
    # First, collect all features to fit the scaler
    all_features_list = []
    ticker_data = {}
    
    for ticker in df.index.get_level_values(0).unique():
        ticker_df = df.loc[ticker].copy()
        
        if len(ticker_df) < sequence_length + 10:  # Need minimum data
            continue
        
        # Remove rows with missing target
        ticker_df = ticker_df.dropna(subset=[target_col])
        
        if len(ticker_df) < sequence_length + 1:
            continue
        
        # Extract features and target
        features = ticker_df[feature_cols].values
        targets = ticker_df[target_col].values
        
        all_features_list.append(features)
        ticker_data[ticker] = {'features': features, 'targets': targets}
    
    if not all_features_list:
        raise ValueError("No valid data found for any stock")
    
    # Fit scaler on all features
    all_features_flat = np.concatenate(all_features_list, axis=0)
    _, scaler = normalize_features(
        pd.DataFrame(all_features_flat, columns=feature_cols),
        feature_cols,
        fit=True
    )
    
    # Now normalize and create sequences for each stock
    for ticker, data in ticker_data.items():
        features = data['features']
        targets = data['targets']
        
        # Normalize features for this stock
        features_normalized, _ = normalize_features(
            pd.DataFrame(features, columns=feature_cols),
            feature_cols,
            scaler=scaler,
            fit=False
        )
        features_normalized = features_normalized.values
        
        # Create sequences for this stock
        X, y = create_sequences(features_normalized, targets, sequence_length)
        
        if len(X) > 0:
            all_sequences_X.append(X)
            all_sequences_y.append(y)
    
    if not all_sequences_X:
        raise ValueError("No valid sequences created from any stock")
    
    # Combine all sequences
    X_all = np.concatenate(all_sequences_X, axis=0)
    y_all = np.concatenate(all_sequences_y, axis=0)
    
    # Remove sequences with NaN targets
    valid_mask = ~np.isnan(y_all)
    X_all = X_all[valid_mask]
    y_all = y_all[valid_mask]
    
    # Split into train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all, test_size=test_size, random_state=random_state, shuffle=True
    )
    
    # Split train into train/val
    val_size_adjusted = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=val_size_adjusted, random_state=random_state, shuffle=True
    )
    
    return {
        'X_train': X_train,
        'y_train': y_train,
        'X_val': X_val,
        'y_val': y_val,
        'X_test': X_test,
        'y_test': y_test,
        'scaler': scaler
    }

