"""
Main script to run the complete stock price prediction pipeline.
"""

import pandas as pd
import os
from data import (
    get_sp500_tickers, 
    fetch_multiple_stocks,
    calculate_technical_indicators,
    create_target,
    prepare_multi_stock_data
)
from models import (
    create_model,
    train_model,
    plot_training_history,
    evaluate_model,
    print_evaluation_results,
    plot_confusion_matrix,
    plot_prediction_distribution
)
from utils.config import DEFAULT_CONFIG


def main():
    """
    Main pipeline for stock price prediction.
    """
    print("="*60)
    print("Stock Price Movement Prediction Pipeline")
    print("="*60)
    
    # Configuration (can be overridden)
    config = DEFAULT_CONFIG.copy()
    # Override if needed:
    # config['max_stocks'] = 50  # Limit for faster execution (set to None for all S&P 500)
    
    print("\nConfiguration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    
    # Step 1: Fetch data
    print("\n" + "="*60)
    print("Step 1: Fetching S&P 500 stock data...")
    print("="*60)
    tickers = get_sp500_tickers()
    print(f"Found {len(tickers)} S&P 500 tickers")
    
    if config['max_stocks']:
        tickers = tickers[:config['max_stocks']]
        print(f"Using first {len(tickers)} tickers for faster execution")
    
    df = fetch_multiple_stocks(tickers, period=config['period'], 
                               max_stocks=config['max_stocks'])
    print(f"Fetched data for {df.index.get_level_values(0).nunique()} stocks")
    print(f"Total data points: {len(df)}")
    
    # Step 2: Feature engineering
    print("\n" + "="*60)
    print("Step 2: Engineering features (RSI, MACD, etc.)...")
    print("="*60)
    df = calculate_technical_indicators(df)
    print(f"Features calculated. Shape: {df.shape}")
    print(f"Feature columns: {list(df.columns)}")
    
    # Step 3: Create target variable
    print("\n" + "="*60)
    print("Step 3: Creating target variable (price direction)...")
    print("="*60)
    
    # Create target for each stock
    result_dfs = []
    for ticker in df.index.get_level_values(0).unique():
        ticker_df = df.loc[ticker].copy()
        ticker_df['Target'] = create_target(ticker_df, method='direction')
        ticker_df['Ticker'] = ticker
        ticker_df = ticker_df.reset_index()
        ticker_df = ticker_df.set_index(['Ticker', 'Date'])
        result_dfs.append(ticker_df)
    
    df = pd.concat(result_dfs, axis=0)
    df = df.dropna(subset=['Target'])
    print(f"Target created. Remaining data points: {len(df)}")
    
    # Step 4: Prepare data for training
    print("\n" + "="*60)
    print("Step 4: Preparing data for training...")
    print("="*60)
    
    # Define feature columns (exclude non-feature columns)
    exclude_cols = ['Open', 'High', 'Low', 'Close', 'Volume', 'Target', 'Ticker']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    print(f"Using {len(feature_cols)} features: {feature_cols}")
    
    data = prepare_multi_stock_data(
        df,
        feature_cols=feature_cols,
        target_col='Target',
        sequence_length=config['sequence_length'],
        test_size=config['test_size'],
        val_size=config['val_size']
    )
    
    print(f"Training sequences: {data['X_train'].shape[0]}")
    print(f"Validation sequences: {data['X_val'].shape[0]}")
    print(f"Test sequences: {data['X_test'].shape[0]}")
    print(f"Sequence shape: {data['X_train'].shape[1:]} (length, features)")
    
    # Step 5: Create model
    print("\n" + "="*60)
    print("Step 5: Creating LSTM model...")
    print("="*60)
    
    input_size = data['X_train'].shape[2]
    model = create_model(
        input_size=input_size,
        hidden_size=config['hidden_size'],
        num_layers=config['num_layers'],
        dropout=config['dropout']
    )
    
    print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")
    print(f"Input size: {input_size}")
    
    # Step 6: Train model
    print("\n" + "="*60)
    print("Step 6: Training model...")
    print("="*60)
    
    train_data = {'X_train': data['X_train'], 'y_train': data['y_train']}
    val_data = {'X_val': data['X_val'], 'y_val': data['y_val']}
    
    history, trained_model = train_model(
        model,
        train_data,
        val_data,
        epochs=config['epochs'],
        batch_size=config['batch_size'],
        learning_rate=config['learning_rate'],
        save_path='saved_models/best_model.pth'
    )
    
    # Plot training history
    plot_training_history(history, save_path='training_history.png')
    
    # Step 7: Evaluate model
    print("\n" + "="*60)
    print("Step 7: Evaluating model on test data...")
    print("="*60)
    
    test_data = {'X_test': data['X_test'], 'y_test': data['y_test']}
    metrics = evaluate_model(trained_model, test_data)
    
    print_evaluation_results(metrics)
    plot_confusion_matrix(metrics, save_path='confusion_matrix.png')
    plot_prediction_distribution(metrics, save_path='prediction_distribution.png')
    
    print("\n" + "="*60)
    print("Pipeline completed successfully!")
    print("="*60)
    print("\nGenerated files:")
    print("  - saved_models/best_model.pth (trained model)")
    print("  - training_history.png (training curves)")
    print("  - confusion_matrix.png (confusion matrix)")
    print("  - prediction_distribution.png (probability distribution)")
    print("="*60)


if __name__ == '__main__':
    main()

