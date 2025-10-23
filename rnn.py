import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import yfinance as yf
import math
from datetime import datetime, timedelta
import pandas as pd

class ThreeLayerNN(nn.Module):
    def __init__(self, input_size, hidden_size1=256, hidden_size2=256, output_size=1):
        super(ThreeLayerNN, self).__init__()
        
        # Define the three layers
        self.layer1 = nn.Linear(input_size, hidden_size1)
        self.layer2 = nn.Linear(hidden_size1, hidden_size2)
        self.layer3 = nn.Linear(hidden_size2, output_size)
        
        # Activation functions
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, x):
        # First layer: N input nodes -> 256 hidden nodes
        x = self.relu(self.layer1(x))
        x = self.dropout(x)
        
        # Second layer: 256 -> 256 hidden nodes
        x = self.relu(self.layer2(x))
        x = self.dropout(x)
        
        # Third layer: 256 -> M output nodes
        x = self.layer3(x)
        
        return x

def prepare_data(ticker_symbol="TLSA", period="10y", num_features=10, base=2):
    """
    Prepare data for the neural network using exponentially spaced time points
    Args:
        ticker_symbol: Stock ticker symbol
        period: Data period
        num_features: Number of exponentially spaced features
        base: Base for exponential spacing (can be non-integer like 1.5, 2.5, etc.)
    Returns: X (features), y (targets), scaler
    """
    # Get stock data
    ticker = yf.Ticker(ticker_symbol)
    data = ticker.history(period=period)
    
    # Use closing prices and calculate returns
    prices = data["Close"].values
    returns = np.diff(prices) / prices[:-1]  # Daily returns
    
    # Create exponentially spaced indices: [base^0, base^1, base^2, base^3, ...]
    # Round up non-integer days using ceiling
    exponential_indices = [math.ceil(base**i) for i in range(num_features)]
    
    # Remove duplicates while preserving order
    exponential_indices = list(dict.fromkeys(exponential_indices))
    
    max_lookback = max(exponential_indices)
    
    print(f"Using exponentially spaced features with base {base}: {exponential_indices} days ago")
    print(f"Maximum lookback: {max_lookback} days")
    
    # Create features using exponentially spaced time points
    X, y = [], []
    for i in range(max_lookback, len(returns)):
        # Get returns from exponentially spaced days ago
        feature_vector = []
        for days_ago in exponential_indices:
            feature_vector.append(returns[i - days_ago])
        
        X.append(feature_vector)
        y.append(returns[i])  # Predict next day return
    
    X = np.array(X)
    y = np.array(y)
    
    # Normalize the data
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    
    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()
    
    return X_scaled, y_scaled, scaler_X, scaler_y, returns

def train_model(model, X_train, y_train, X_val, y_val, epochs=100, learning_rate=0.001):
    """
    Train the neural network
    """
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    train_losses = []
    val_losses = []
    
    for epoch in range(epochs):
        # Training
        model.train()
        optimizer.zero_grad()
        outputs = model(torch.FloatTensor(X_train))
        loss = criterion(outputs.squeeze(), torch.FloatTensor(y_train))
        loss.backward()
        optimizer.step()
        
        # Validation
        model.eval()
        with torch.no_grad():
            val_outputs = model(torch.FloatTensor(X_val))
            val_loss = criterion(val_outputs.squeeze(), torch.FloatTensor(y_val))
        
        train_losses.append(loss.item())
        val_losses.append(val_loss.item())
        
        if (epoch + 1) % 20 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Train Loss: {loss.item():.6f}, Val Loss: {val_loss.item():.6f}')
    
    return train_losses, val_losses

def plot_results(train_losses, val_losses, actual, predicted, dates):
    """
    Plot training results and predictions
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Training and validation loss
    axes[0, 0].plot(train_losses, label='Training Loss')
    axes[0, 0].plot(val_losses, label='Validation Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Plot 2: Actual vs Predicted returns
    axes[0, 1].plot(actual, label='Actual Returns', alpha=0.7)
    axes[0, 1].plot(predicted, label='Predicted Returns', alpha=0.7)
    axes[0, 1].set_xlabel('Time')
    axes[0, 1].set_ylabel('Returns')
    axes[0, 1].set_title('Actual vs Predicted Returns')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Plot 3: Scatter plot of actual vs predicted
    axes[1, 0].scatter(actual, predicted, alpha=0.5)
    axes[1, 0].plot([actual.min(), actual.max()], [actual.min(), actual.max()], 'r--', lw=2)
    axes[1, 0].set_xlabel('Actual Returns')
    axes[1, 0].set_ylabel('Predicted Returns')
    axes[1, 0].set_title('Actual vs Predicted Scatter')
    axes[1, 0].grid(True)
    
    # Plot 4: Cumulative returns comparison
    actual_cumsum = np.cumsum(actual)
    predicted_cumsum = np.cumsum(predicted)
    axes[1, 1].plot(actual_cumsum, label='Actual Cumulative Returns', linewidth=2)
    axes[1, 1].plot(predicted_cumsum, label='Predicted Cumulative Returns', linewidth=2)
    axes[1, 1].set_xlabel('Time')
    axes[1, 1].set_ylabel('Cumulative Returns')
    axes[1, 1].set_title('Cumulative Returns Comparison')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.show()

def get_latest_data(ticker_symbol="TLSA", days_back=2000):
    """
    Get the latest stock data for recursive prediction
    """
    ticker = yf.Ticker(ticker_symbol)
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days_back)
    
    data = ticker.history(start=start_date, end=end_date)
    prices = data["Close"].values
    returns = np.diff(prices) / prices[:-1]
    
    return returns, data.index[1:], prices

def create_feature_vector(returns, exponential_indices, current_idx):
    """
    Create feature vector for prediction using exponentially spaced returns
    """
    feature_vector = []
    for days_ago in exponential_indices:
        if current_idx - days_ago >= 0:
            feature_vector.append(returns[current_idx - days_ago])
        else:
            # If we don't have enough historical data, use the earliest available
            feature_vector.append(returns[0])
    return np.array(feature_vector)

def recursive_predict(model, scaler_X, scaler_y, initial_returns, exponential_indices, 
                     num_days=90, base_price=100.0):
    """
    Perform recursive prediction for a specified number of days
    """
    predictions = []
    predicted_returns = []
    current_price = base_price
    
    # Start from the end of the initial returns
    current_idx = len(initial_returns) - 1
    
    for day in range(num_days):
        # Create feature vector for current prediction
        feature_vector = create_feature_vector(initial_returns, exponential_indices, current_idx)
        feature_vector_scaled = scaler_X.transform(feature_vector.reshape(1, -1))
        
        # Make prediction
        model.eval()
        with torch.no_grad():
            prediction_scaled = model(torch.FloatTensor(feature_vector_scaled))
            prediction = scaler_y.inverse_transform(prediction_scaled.numpy().reshape(-1, 1))[0, 0]
        
        predicted_returns.append(prediction)
        
        # Update price
        current_price *= (1 + prediction)
        predictions.append(current_price)
        
        # Add the prediction to our returns array for next iteration
        initial_returns = np.append(initial_returns, prediction)
        current_idx += 1
    
    return predictions, predicted_returns

def run_recursive_system(ticker_symbol="TLSA", retrain_interval=30, prediction_days=90, 
                        total_simulation_days=365, base=1.618):
    """
    Run the recursive prediction system:
    - Retrain model every 30 days
    - Make recursive predictions for 90 days after each retraining
    """
    print(f"Starting recursive prediction system...")
    print(f"Retrain interval: {retrain_interval} days")
    print(f"Prediction horizon: {prediction_days} days")
    print(f"Total simulation: {total_simulation_days} days")
    
    # Get initial data with more historical data for better training
    returns, dates, prices = get_latest_data(ticker_symbol, total_simulation_days + 1000)
    
    # Create exponential indices (same as in prepare_data)
    num_features = 10
    exponential_indices = [math.ceil(base**i) for i in range(num_features)]
    exponential_indices = list(dict.fromkeys(exponential_indices))
    max_lookback = max(exponential_indices)
    
    print(f"Using exponentially spaced features: {exponential_indices} days ago")
    
    # Storage for results
    all_predictions = []
    all_actual_prices = []
    all_dates = []
    retrain_dates = []
    
    # Start simulation
    current_day = max_lookback
    last_retrain_day = 0
    
    while current_day < len(returns) - prediction_days:
        # Check if we need to retrain (every 30 days)
        if current_day - last_retrain_day >= retrain_interval:
            print(f"\nRetraining model at day {current_day} (date: {dates[current_day].date()})")
            
            # Use all available data for training (not just up to current day)
            train_returns = returns
            print(f"Using {len(train_returns)} total data points for training")
            
            # Create features and targets
            X, y = [], []
            for i in range(max_lookback, len(train_returns)):
                feature_vector = create_feature_vector(train_returns, exponential_indices, i)
                X.append(feature_vector)
                y.append(train_returns[i])
            
            X = np.array(X)
            y = np.array(y)
            
            # Check if we have enough data
            if len(X) < 10:  # Need at least 10 samples for meaningful training
                print(f"Not enough training data ({len(X)} samples), skipping retraining...")
                current_day += retrain_interval
                continue
            
            # Normalize data
            scaler_X = StandardScaler()
            scaler_y = StandardScaler()
            X_scaled = scaler_X.fit_transform(X)
            y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()
            
            # Split for training (80% train, 20% validation)
            train_size = int(0.8 * len(X_scaled))
            X_train = X_scaled[:train_size]
            y_train = y_scaled[:train_size]
            X_val = X_scaled[train_size:]
            y_val = y_scaled[train_size:]
            
            # Create and train model
            input_size = X_train.shape[1]
            model = ThreeLayerNN(input_size=input_size, output_size=1)
            
            print(f"Training model with {len(X_train)} samples...")
            try:
                train_losses, val_losses = train_model(model, X_train, y_train, X_val, y_val, 
                                                     epochs=100, learning_rate=0.001)
            except Exception as e:
                print(f"Training failed: {e}")
                current_day += retrain_interval
                continue
            
            last_retrain_day = current_day
            retrain_dates.append(dates[current_day])
        
        # Make recursive predictions for next 90 days
        print(f"Making recursive predictions from day {current_day}...")
        
        # Check if we have a valid model
        if 'model' not in locals() or model is None:
            print("No valid model available, skipping predictions...")
            current_day += retrain_interval
            continue
        
        # Get current price (approximate from returns)
        current_price = prices[current_day] if current_day < len(prices) else prices[-1]
        
        # Perform recursive prediction using all available data
        try:
            predicted_prices, predicted_returns = recursive_predict(
                model, scaler_X, scaler_y, returns, 
                exponential_indices, num_days=prediction_days, base_price=current_price
            )
        except Exception as e:
            print(f"Prediction failed: {e}")
            current_day += retrain_interval
            continue
        
        # Store results
        prediction_dates = [dates[current_day] + timedelta(days=i+1) for i in range(prediction_days)]
        all_predictions.extend(predicted_prices)
        all_dates.extend(prediction_dates)
        
        # Get actual prices for comparison (if available)
        actual_prices = []
        for i in range(prediction_days):
            actual_idx = current_day + i + 1
            if actual_idx < len(prices):
                actual_prices.append(prices[actual_idx])
            else:
                actual_prices.append(None)
        
        all_actual_prices.extend(actual_prices)
        
        # Move to next retrain point
        current_day += retrain_interval
    
    return all_predictions, all_actual_prices, all_dates, retrain_dates

def plot_recursive_results(predictions, actual_prices, dates, retrain_dates):
    """
    Plot the results of recursive prediction
    """
    fig, axes = plt.subplots(2, 1, figsize=(15, 10))
    
    # Convert to numpy arrays and handle None values
    predictions = np.ma.array(np.array(predictions))
    for n, i in enumerate(predictions):
        if len(dates) > n+1 and dates[n+1] < dates[n]:
            predictions[n] = np.ma.masked

    actual_prices = np.array([p if p is not None else np.nan for p in actual_prices])
    
    # Plot 1: Price predictions vs actual
    axes[0].plot(dates, predictions, 'b-', label='Predicted Prices', alpha=0.7, linewidth=2)
    axes[0].plot(dates, actual_prices, 'r-', label='Actual Prices', alpha=0.7, linewidth=2)
    
    # Mark retrain dates
    for retrain_date in retrain_dates:
        axes[0].axvline(x=retrain_date, color='g', linestyle='--', alpha=0.5, label='Retrain' if retrain_date == retrain_dates[0] else "")
    
    axes[0].set_xlabel('Date')
    axes[0].set_ylabel('Price')
    axes[0].set_title('Recursive Price Predictions vs Actual')
    axes[0].legend()
    axes[0].grid(True)
    axes[0].tick_params(axis='x', rotation=45)
    
    # Plot 2: Prediction errors
    valid_mask = ~np.isnan(actual_prices)
    if np.any(valid_mask):
        errors = predictions[valid_mask] - actual_prices[valid_mask]
        error_dates = [dates[i] for i in range(len(dates)) if valid_mask[i]]
        
        axes[1].plot(error_dates, errors, 'g-', alpha=0.7, linewidth=2)
        axes[1].axhline(y=0, color='k', linestyle='--', alpha=0.5)
        axes[1].set_xlabel('Date')
        axes[1].set_ylabel('Prediction Error')
        axes[1].set_title('Prediction Errors Over Time')
        axes[1].grid(True)
        axes[1].tick_params(axis='x', rotation=45)
        
        # Calculate and display statistics
        mse = np.mean(errors**2)
        mae = np.mean(np.abs(errors))
        print(f"\nPrediction Statistics:")
        print(f"Mean Squared Error: {mse:.6f}")
        print(f"Mean Absolute Error: {mae:.6f}")
        print(f"RMSE: {np.sqrt(mse):.6f}")
    
    plt.tight_layout()
    plt.show()

def main():
    """
    Main function to run the neural network
    """
    print("Setting up Three-Layer Neural Network...")
    
    # Prepare data
    print("Preparing data...")
    X, y, scaler_X, scaler_y, returns = prepare_data(base=1.618)  # You can change base to non-integer like 1.5, 2.5, etc.
    
    # Split data (60% train, 20% validation, 20% test)
    n_samples = len(X)
    train_size = int(0.6 * n_samples)
    val_size = int(0.2 * n_samples)
    
    X_train = X[:train_size]
    y_train = y[:train_size]
    X_val = X[train_size:train_size + val_size]
    y_val = y[train_size:train_size + val_size]
    X_test = X[train_size + val_size:]
    y_test = y[train_size + val_size:]
    
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Input features (N): {X_train.shape[1]} (exponentially spaced)")
    
    # Create model
    input_size = X_train.shape[1]  # N input nodes
    output_size = 1  # M output nodes (1 for next day return prediction)
    
    model = ThreeLayerNN(input_size=input_size, output_size=output_size)
    print(f"Model created with {input_size} input nodes, 256 hidden nodes, 256 hidden nodes, {output_size} output nodes")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters())}")
    
    # Train model
    print("\nTraining model...")
    train_losses, val_losses = train_model(model, X_train, y_train, X_val, y_val, epochs=1000, learning_rate=0.001)
    
    # Test model
    print("\nTesting model...")
    model.eval()
    with torch.no_grad():
        test_outputs = model(torch.FloatTensor(X_test))
        test_predictions = test_outputs.squeeze().numpy()
    
    # Inverse transform predictions
    test_predictions_original = scaler_y.inverse_transform(test_predictions.reshape(-1, 1)).flatten()
    test_actual_original = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()
    
    # Calculate metrics
    mse = np.mean((test_actual_original - test_predictions_original)**2)
    correlation = np.corrcoef(test_actual_original, test_predictions_original)[0, 1]
    
    print(f"\nTest Results:")
    print(f"MSE: {mse:.6f}")
    print(f"RMSE: {np.sqrt(mse):.6f}")
    print(f"Correlation: {correlation:.4f}")
    
    # Plot results
    plot_results(train_losses, val_losses, test_actual_original, test_predictions_original, 
                range(len(test_actual_original)))
    
    return model, scaler_X, scaler_y

def main_recursive():
    """
    Main function to run the recursive prediction system
    """
    print("Starting Recursive Prediction System...")
    
    # Run the recursive system
    predictions, actual_prices, dates, retrain_dates = run_recursive_system(
        ticker_symbol="TLSA",
        retrain_interval=30,  # Retrain every 30 days
        prediction_days=90,   # Predict 90 days ahead
        total_simulation_days=180,  # Run for 6 months (reduced for testing)
        base=1.618
    )
    
    # Plot results
    plot_recursive_results(predictions, actual_prices, dates, retrain_dates)
    
    return predictions, actual_prices, dates, retrain_dates

if __name__ == "__main__":
    # Choose which system to run
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "recursive":
        # Run only the recursive prediction system
        print("=== RECURSIVE PREDICTION SYSTEM ===")
        predictions, actual_prices, dates, retrain_dates = main_recursive()
    else:
        # Run the original model training
        print("=== ORIGINAL MODEL TRAINING ===")
        model, scaler_X, scaler_y = main()
        
        print("\n" + "="*50)
        print("=== RECURSIVE PREDICTION SYSTEM ===")
        
        # Run the recursive prediction system
        predictions, actual_prices, dates, retrain_dates = main_recursive()
