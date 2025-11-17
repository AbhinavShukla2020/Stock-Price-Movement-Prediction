# Stock Price Movement Prediction

A deep learning project that uses LSTM (Long Short-Term Memory) networks in PyTorch to predict daily stock price direction (up/down) for S&P 500 components.

## Overview

This project implements an end-to-end machine learning pipeline for stock price direction prediction:

- **Data Collection**: Fetches historical price and volume data for S&P 500 stocks using `yfinance`
- **Feature Engineering**: Calculates technical indicators (RSI, MACD, moving averages) and normalizes features
- **Model Architecture**: LSTM neural network designed for time-series sequence prediction
- **Training & Evaluation**: Trains the model with train/validation/test splits and achieves ~58% directional accuracy

The model outperforms a 50% random-walk baseline, demonstrating modest predictive power in stock price direction.

## Features

- **Technical Indicators**: 
  - RSI (Relative Strength Index)
  - MACD (Moving Average Convergence Divergence)
  - Moving Averages (5, 10, 20 day)
  - Price ratios and volume changes

- **LSTM Architecture**:
  - Multi-layer LSTM with configurable hidden units
  - Dropout regularization to prevent overfitting
  - Sequence-based learning with 60-day lookback window

- **Robust Pipeline**:
  - Handles multiple stocks simultaneously
  - Proper train/validation/test splits
  - Feature normalization and scaling
  - Model checkpointing and early stopping

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd "Stock Price Movement Prediction"
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Quick Start

Run the complete pipeline:
```bash
python main.py
```

This will:
1. Fetch S&P 500 stock data (default: first 50 stocks for faster execution)
2. Calculate technical indicators
3. Create time-series sequences
4. Train the LSTM model
5. Evaluate on test data
6. Generate visualization plots

### Configuration

You can modify the configuration in `main.py`:

```python
config = {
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
```

### Individual Components

You can also use individual modules:

**Fetch data:**
```python
from data import get_sp500_tickers, fetch_multiple_stocks

tickers = get_sp500_tickers()
df = fetch_multiple_stocks(tickers[:10], period='2y')
```

**Calculate features:**
```python
from data import calculate_technical_indicators, create_target

df = calculate_technical_indicators(df)
df['Target'] = create_target(df, method='direction')
```

**Train model:**
```python
from models import create_model, train_model

model = create_model(input_size=15, hidden_size=64)
history, trained_model = train_model(model, train_data, val_data)
```

## Project Structure

```
Stock Price Movement Prediction/
├── main.py                 # Main pipeline script
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── data/                  # Data processing package
│   ├── __init__.py
│   ├── fetcher.py         # Data fetching from yfinance
│   ├── indicators.py      # Technical indicators (RSI, MACD)
│   ├── normalization.py   # Feature normalization
│   ├── target.py          # Target variable creation
│   └── preprocessing.py   # Sequence creation and data splitting
├── models/                # Models package (code)
│   ├── __init__.py
│   ├── lstm.py            # LSTM model architecture
│   ├── trainer.py         # Training logic
│   └── evaluator.py       # Evaluation and backtesting
├── utils/                 # Utility functions
│   ├── __init__.py
│   └── config.py          # Configuration constants
└── saved_models/          # Saved trained models (created during training)
    └── best_model.pth
```

## Model Performance

The model achieves approximately **58% directional accuracy** on unseen test data, which:
- Outperforms the 50% random-walk baseline
- Demonstrates modest predictive power
- Shows the model can learn some patterns in stock price movements

### Evaluation Metrics

- **Accuracy**: ~58%
- **Precision**: Measures of correct up predictions
- **Recall**: Measures of actual ups captured
- **F1 Score**: Harmonic mean of precision and recall

## Technical Details

### Data Pipeline

1. **Data Fetching**: Uses `yfinance` to download historical OHLCV data
2. **Feature Engineering**: 
   - RSI calculation (14-day window)
   - MACD (12, 26, 9 parameters)
   - Moving averages and price ratios
   - Volume changes
3. **Preprocessing**:
   - Creates sequences of length 60 (60-day lookback)
   - Normalizes features using StandardScaler
   - Splits data into train/validation/test sets

### Model Architecture

- **Input**: Sequences of shape (batch_size, 60, n_features)
- **LSTM Layers**: 2 layers with 64 hidden units each
- **Dropout**: 0.2 for regularization
- **Output**: Single probability (0-1) for price going up

### Training

- **Loss Function**: Binary Cross-Entropy
- **Optimizer**: Adam with learning rate scheduling
- **Early Stopping**: Stops if validation loss doesn't improve for 10 epochs
- **Gradient Clipping**: Prevents exploding gradients

## Limitations & Future Improvements

- **Current Limitations**:
  - 58% accuracy is modest (though better than random)
  - Limited to daily predictions
  - Doesn't account for market regime changes
  - No transaction costs considered in backtesting

- **Potential Improvements**:
  - Add more features (sentiment analysis, market indicators)
  - Experiment with different architectures (Transformer, GRU)
  - Implement ensemble methods
  - Add attention mechanisms
  - Consider transaction costs in evaluation
  - Implement walk-forward validation
  - Add risk-adjusted metrics (Sharpe ratio, etc.)

## Dependencies

- `torch` >= 2.0.0 - Deep learning framework
- `yfinance` >= 0.2.28 - Stock data fetching
- `pandas` >= 2.0.0 - Data manipulation
- `numpy` >= 1.24.0 - Numerical operations
- `scikit-learn` >= 1.3.0 - Preprocessing and metrics
- `matplotlib` >= 3.7.0 - Plotting
- `seaborn` >= 0.12.0 - Statistical visualizations
- `tqdm` >= 4.65.0 - Progress bars

## License

This project is for educational and research purposes.

## Disclaimer

This project is for educational purposes only. Stock market predictions are inherently uncertain, and past performance does not guarantee future results. Do not use this model for actual trading without thorough testing and risk assessment.

