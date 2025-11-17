"""
Target variable creation module.
"""

import pandas as pd


def create_target(df: pd.DataFrame, method: str = 'direction') -> pd.Series:
    """
    Create target variable for prediction.
    
    Args:
        df: DataFrame with Close prices
        method: 'direction' for up/down (0/1), 'return' for actual returns
    
    Returns:
        Series of target values
    """
    if method == 'direction':
        # 1 if price goes up next day, 0 if down
        next_close = df['Close'].shift(-1)
        target = (next_close > df['Close']).astype(int)
    elif method == 'return':
        # Actual percentage return
        target = df['Close'].pct_change().shift(-1)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return target

