"""
Configuration constants for the stock prediction project.
"""

DEFAULT_CONFIG = {
    'max_stocks': 50,        # Number of stocks to use (None for all S&P 500)
    'period': '2y',          # Data period (1y, 2y, 5y, etc.)
    'sequence_length': 60,   # Lookback window for sequences
    'test_size': 0.2,        # Test set proportion
    'val_size': 0.1,         # Validation set proportion
    'epochs': 50,            # Training epochs
    'batch_size': 64,        # Batch size
    'learning_rate': 0.001,  # Learning rate
    'hidden_size': 64,       # LSTM hidden units
    'num_layers': 2,         # Number of LSTM layers
    'dropout': 0.2           # Dropout rate
}

