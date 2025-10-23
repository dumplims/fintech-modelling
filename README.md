# Financial Modelling & Prediction Algorithms

This folder contains various financial prediction algorithms and backtesting frameworks for stock market analysis. The project implements multiple approaches to time series forecasting and trading strategy optimization.

## Overview

The modelling folder contains several sophisticated algorithms for financial prediction:

- **Parabolic SAR (Stop and Reverse)** - Monte Carlo-based parabolic curve fitting
- **Neural Networks** - Deep learning approach with recursive prediction
- **Genetic Algorithms** - Evolutionary optimization for parameter tuning
- **FFT Analysis** - Fourier transform-based frequency domain analysis
- **Backtesting Framework** - Comprehensive trading strategy evaluation

## Files Description

### Core Algorithms

#### `parabolic.py`
**Parabolic SAR with Monte Carlo Optimization**

- **Purpose**: Implements Parabolic Stop and Reverse (SAR) indicator using Monte Carlo simulation
- **Key Features**:
  - Monte Carlo sampling with exponential distribution
  - Lambda parameter optimization using secant method
  - Multi-stock analysis and comparison
  - Confidence interval calculation
  - Comprehensive visualization and metrics

- **Usage**:
  ```python
  # Run single stock analysis
  result = run_single_stock_analysis("AAPL", lambda_val=2000, n=100000, split=30)
  
  # Run optimization across multiple stocks
  optimal_lambda, optimal_results = run_optimization_analysis()
  ```

- **Key Functions**:
  - `parabolic_mc()`: Monte Carlo simulation for coefficient estimation
  - `run_single_stock_analysis()`: Analyze individual stocks
  - `secant_method_optimization()`: Find optimal lambda parameters
  - `plot_multi_stock_results()`: Visualize results across multiple stocks

#### `rnn.py`
**Recursive Neural Network for Stock Prediction**

- **Purpose**: Deep learning approach using 3-layer neural networks with recursive prediction
- **Architecture**: Input → 256 hidden → 256 hidden → Output
- **Key Features**:
  - Exponentially spaced time features (base 1.618 - golden ratio)
  - Recursive prediction system with periodic retraining
  - StandardScaler normalization
  - Dropout regularization (0.2)
  - Adam optimizer with MSE loss

- **Usage**:
  ```python
  # Standard training and testing
  model, scaler_X, scaler_y = main()
  
  # Recursive prediction system
  predictions, actual_prices, dates, retrain_dates = main_recursive()
  ```

- **Key Functions**:
  - `prepare_data()`: Create exponentially spaced features
  - `train_model()`: Train neural network with validation
  - `recursive_predict()`: Make multi-step ahead predictions
  - `run_recursive_system()`: Complete recursive prediction framework

#### `genetic.py`
**Genetic Algorithm Framework**

- **Purpose**: Evolutionary optimization for parameter tuning
- **Key Features**:
  - Population-based optimization
  - Geometric distribution for parent selection
  - Smoothing function for interpolation
  - Mutation and crossover operations
  - Fitness tracking and visualization

- **Usage**:
  ```python
  GA = GeneticAlgorithm(population_size=20, initial_value=5, mutation=0.1, randomness=0.1)
  result = GA.run(generations=100, fitness_function=my_fitness_function)
  ```

#### `genetic-parabolic.py`
**Genetic Algorithm + Parabolic SAR Hybrid**

- **Purpose**: Combines genetic algorithm optimization with parabolic SAR analysis
- **Key Features**:
  - Fast vectorized parabolic fitting
  - Genetic optimization of lambda parameters
  - Multi-stock fitness evaluation
  - Tradeable volume calculation
  - Performance visualization

- **Usage**:
  ```python
  # The genetic algorithm automatically optimizes lambda values
  # for maximum tradeable volume across multiple stocks
  GA = GeneticAlgorithm(population_size=20, initial_value=5, mutation=0.1, randomness=0.1)
  x = GA.run(generations=100, fitness_function=fitness_function)
  ```

#### `parabolic-hyper.py`
**Generalized Hyperbolic Distribution Optimization**

- **Purpose**: Advanced statistical distribution fitting for Monte Carlo sampling
- **Key Features**:
  - 5-parameter generalized hyperbolic distribution
  - Scipy optimization for parameter tuning
  - Multi-stock validation
  - Comprehensive error metrics
  - Advanced visualization

- **Usage**:
  ```python
  # Optimize distribution parameters
  optimal_params, optimal_mse = optimize_distribution_params(stocks, n=50000, split=30)
  
  # Run analysis with optimal parameters
  results = run_analysis_with_optimal_params(stocks, optimal_params)
  ```

#### `main.py`
**FFT-Based Frequency Domain Analysis**

- **Purpose**: Fourier transform analysis for stock price prediction
- **Key Features**:
  - FFT decomposition of price differences
  - Significant frequency component selection (top 20%)
  - Fourier series reconstruction
  - Least squares alignment optimization
  - Training/test period comparison

- **Usage**:
  ```python
  # Analyzes Tesla (TSLA) stock using FFT
  # Automatically splits data into training (60%) and test (40%) periods
  ```

#### `backtest.py`
**Trading Strategy Backtesting Framework**

- **Purpose**: Comprehensive backtesting system for trading strategies
- **Key Features**:
  - Simple backtesting engine
  - Configurable trade thresholds
  - Profit/loss tracking
  - Trade count statistics
  - Model-agnostic design

- **Usage**:
  ```python
  backtest = SimpleBacktest("AAPL", history_length="10y")
  profit, trades, committed = backtest.run(my_model, min_model_length=100, trade_threshold=(1,1))
  ```

## Dependencies

```bash
pip install numpy pandas matplotlib yfinance torch scikit-learn scipy beautifulsoup4 requests cloudscraper
```

## Key Features

### 1. **Multi-Algorithm Approach**
- Combines traditional technical analysis (Parabolic SAR) with modern ML (Neural Networks)
- Genetic algorithms for automated parameter optimization
- Statistical distributions for advanced Monte Carlo sampling

### 2. **Comprehensive Evaluation**
- Multiple error metrics (MSE, MAE, RMSE, Correlation)
- Confidence intervals and uncertainty quantification
- Multi-stock validation and comparison
- Backtesting with realistic trading constraints

### 3. **Advanced Optimization**
- Secant method for parameter optimization
- Genetic algorithms for complex parameter spaces
- Scipy optimization for statistical distributions
- Cross-validation and overfitting prevention

### 4. **Production-Ready Features**
- Recursive prediction systems
- Periodic model retraining
- Real-time data integration (yfinance)
- Comprehensive logging and monitoring

## Usage Examples

### Quick Start - Single Stock Analysis
```python
from parabolic import run_single_stock_analysis

# Analyze Apple stock
result = run_single_stock_analysis("AAPL", lambda_val=2000, n=100000, split=30)
print(f"MSE: {result['mse']:.6f}, Correlation: {result['correlation']:.4f}")
```

### Multi-Stock Optimization
```python
from parabolic import run_optimization_analysis

# Find optimal parameters across 9 major stocks
optimal_lambda, results = run_optimization_analysis()
```

### Neural Network Training
```python
from rnn import main

# Train neural network with recursive prediction
model, scaler_X, scaler_y = main()
```

### Backtesting Strategy
```python
from backtest import SimpleBacktest

def my_model(prices):
    # Your prediction logic here
    prediction = np.mean(prices[-20:])  # Simple moving average
    error = np.std(prices[-20:])        # Standard deviation as error
    return prediction, error

backtest = SimpleBacktest("AAPL")
profit, trades, committed = backtest.run(my_model, min_model_length=100)
```

## Performance Metrics

The algorithms provide comprehensive performance evaluation:

- **MSE (Mean Squared Error)**: Primary optimization target
- **MAE (Mean Absolute Error)**: Robust error measure
- **Correlation**: Directional accuracy
- **RMSE (Root Mean Squared Error)**: Error in original units
- **Tradeable Volume**: Economic significance measure

## Configuration

### Key Parameters

- **Lambda (λ)**: Controls sampling distribution in Parabolic SAR
- **N**: Number of Monte Carlo samples (typically 50,000-100,000)
- **Split**: Test period length (typically 30-120 days)
- **Base**: Exponential spacing for neural network features (1.618 = golden ratio)
- **Population Size**: Genetic algorithm population (typically 20-100)

### Stock Universe
Default analysis includes: AAPL, MSFT, GOOGL, AMZN, TSLA, META, NVDA, NFLX, AMD

## Notes

- All algorithms use 10 years of historical data by default
- Neural networks implement dropout and early stopping to prevent overfitting
- Genetic algorithms use geometric distribution for parent selection
- Monte Carlo methods include confidence interval calculations
- All visualizations are generated using matplotlib with professional styling

## Future Enhancements

- [ ] Real-time data streaming integration
- [ ] Portfolio optimization algorithms
- [ ] Risk management modules
- [ ] Alternative data sources integration
- [ ] Cloud deployment and scaling
- [ ] API endpoints for external access
