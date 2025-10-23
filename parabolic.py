import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
import pandas as pd

def parabolic_mc(y, n, lm):
	rev_y = y[::-1]
	coefficients = []
	c = 0
	while c < n:
		x1, x2, x3 = np.clip(np.round(np.random.exponential(scale=lm, size=3)).astype(int), 0, len(rev_y)-1)
		if x1 != x2 and x1 != x3 and x2 != x3:
			c += 1
		else: 
			continue
		vandermonde = np.array([[1, x1, x1**2], [1, x2, x2**2], [1, x3, x3**2]])
		coefficients.append(np.linalg.solve(vandermonde, rev_y[[x1, x2, x3]]))

	return np.mean(coefficients, axis=0), np.std(coefficients, axis=0), coefficients

def parabolic(x, coefficients):
	a, b, c = coefficients
	return a + b * x + c * x**2

def plot_lambda_comparison(results, y, x_range, split, lambdas_list):
    """Plot comprehensive comparison of different lambda values"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    num_lambdas = len(lambdas_list)
    
    # Plot 1: All predictions overlaid
    axes[0, 0].plot(x_range, y, 'k-', linewidth=2, label='Actual Price', alpha=0.8)
    axes[0, 0].axvline(x_range[-split], color='r', linestyle='--', alpha=0.7, label='Train/Test Split')
    
    colors = plt.cm.viridis(np.linspace(0, 1, num_lambdas))
    for i, (lm, result) in enumerate(results.items()):
        axes[0, 0].plot(x_range, result['predicted_y'][::-1], 
                       color=colors[i], alpha=0.7, linewidth=1, 
                       label=f'λ={lm:.0f}')
    
    axes[0, 0].set_title('Parabolic SAR Predictions for Different Lambda Values')
    axes[0, 0].set_xlabel('Time Index')
    axes[0, 0].set_ylabel('Price')
    axes[0, 0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Test period zoom with confidence intervals
    test_y = y[-split:]
    axes[0, 1].plot(x_range[-split:], test_y.values, 'k-', linewidth=2, label='Actual Price')
    axes[0, 1].axvline(x_range[-split], color='r', linestyle='--', alpha=0.7)
    
    for i, (lm, result) in enumerate(results.items()):
        test_range = x_range[-split:]
        test_pred = result['predicted_y'][-split:]
        test_upper = result['upper_y'][-split:]
        test_lower = result['lower_y'][-split:]
        
        axes[0, 1].plot(test_range, test_pred, color=colors[i], alpha=0.8, linewidth=1.5)
        axes[0, 1].fill_between(test_range, test_lower, test_upper, 
                               color=colors[i], alpha=0.2)
    
    axes[0, 1].set_title('Test Period Predictions with Confidence Intervals')
    axes[0, 1].set_xlabel('Time Index')
    axes[0, 1].set_ylabel('Price')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Performance metrics vs lambda
    mse_values = [results[lm]['mse'] for lm in lambdas_list]
    mae_values = [results[lm]['mae'] for lm in lambdas_list]
    corr_values = [results[lm]['correlation'] for lm in lambdas_list]
    
    axes[1, 0].semilogx(lambdas_list, mse_values, 'bo-', label='MSE', linewidth=2, markersize=6)
    axes[1, 0].semilogx(lambdas_list, mae_values, 'ro-', label='MAE', linewidth=2, markersize=6)
    axes[1, 0].set_xlabel('Lambda (λ)')
    axes[1, 0].set_ylabel('Error')
    axes[1, 0].set_title('Prediction Error vs Lambda')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Correlation vs lambda
    axes[1, 1].semilogx(lambdas_list, corr_values, 'go-', linewidth=2, markersize=6)
    axes[1, 1].set_xlabel('Lambda (λ)')
    axes[1, 1].set_ylabel('Correlation')
    axes[1, 1].set_title('Prediction Correlation vs Lambda')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].axhline(y=0, color='k', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.show()
    
    return mse_values, mae_values, corr_values

def run_single_stock_analysis(ticker_symbol, lambda_val=2000, n=100000, split=30):
    """Run parabolic SAR analysis on a single stock"""
    print(f"\nAnalyzing {ticker_symbol} with λ = {lambda_val}")
    
    # Get data
    y = yf.Ticker(ticker_symbol).history(period="10y")["Close"]
    train_y = y[:-split]
    test_y = y[-split:]
    x_range = np.arange(-len(test_y), len(train_y))
    
    # Run Monte Carlo
    coefficients, std_dev, raw = parabolic_mc(train_y, n, lambda_val)
    mc_std = np.std(raw, axis=0) / np.sqrt(n)
    
    predicted_y = parabolic(x_range, coefficients)
    upper_y = parabolic(x_range, coefficients + mc_std)
    lower_y = parabolic(x_range, coefficients - mc_std)
    
    # Calculate test period metrics
    test_predicted = predicted_y[-split:]
    test_actual = test_y.values
    
    mse = np.mean((test_actual - test_predicted)**2)
    mae = np.mean(np.abs(test_actual - test_predicted))
    correlation = np.corrcoef(test_actual, test_predicted)[0, 1]
    
    print(f"  MSE: {mse:.6f}, MAE: {mae:.6f}, Correlation: {correlation:.4f}")
    
    return {
        'ticker': ticker_symbol,
        'coefficients': coefficients,
        'predicted_y': predicted_y,
        'upper_y': upper_y,
        'lower_y': lower_y,
        'mse': mse,
        'mae': mae,
        'correlation': correlation,
        'y': y,
        'x_range': x_range,
        'split': split
    }

def plot_multi_stock_results(stock_results, lambda_val):
    """Plot results for multiple stocks with the same lambda value"""
    num_stocks = len(stock_results)
    fig, axes = plt.subplots(3, 3, figsize=(20, 15))
    axes = axes.flatten()
    
    colors = plt.cm.tab10(np.linspace(0, 1, num_stocks))
    
    for i, result in enumerate(stock_results):
        ax = axes[i]
        ticker = result['ticker']
        y = result['y']
        x_range = result['x_range']
        split = result['split']
        predicted_y = result['predicted_y']
        upper_y = result['upper_y']
        lower_y = result['lower_y']
        
        # Plot actual price
        ax.plot(x_range, y, 'k-', linewidth=2, label='Actual Price', alpha=0.8)
        ax.axvline(x_range[-split], color='r', linestyle='--', alpha=0.7, label='Train/Test Split')
        
        # Plot prediction with confidence interval
        ax.plot(x_range, predicted_y[::-1], color=colors[i], linewidth=2, label='Prediction')
        ax.fill_between(x_range, upper_y[::-1], lower_y[::-1], 
                       color=colors[i], alpha=0.3, label='Confidence Interval')
        
        ax.set_title(f'{ticker} (λ={lambda_val})\nMSE: {result["mse"]:.2f}, Corr: {result["correlation"]:.3f}')
        ax.set_xlabel('Time Index')
        ax.set_ylabel('Price')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(bottom=0)
    
    # Hide unused subplots
    for i in range(num_stocks, 9):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.show()

def calculate_average_mse(stocks, lambda_val, n=100000, split=30):
    """Calculate average MSE across all stocks for a given lambda value"""
    total_mse = 0
    successful_stocks = 0
    
    for stock in stocks:
        try:
            result = run_single_stock_analysis(stock, lambda_val, n, split)
            total_mse += result['mse']
            successful_stocks += 1
        except Exception as e:
            print(f"Error analyzing {stock} with λ={lambda_val}: {e}")
            continue
    
    if successful_stocks == 0:
        return float('inf')
    
    return total_mse / successful_stocks

def secant_method_optimization(stocks, lambda_min=100, lambda_max=5000, tolerance=1e-6, max_iterations=20, n=100000, split=30):
    """Find optimal lambda using secant method to minimize average MSE across all stocks"""
    print(f"\nFinding optimal lambda using secant method...")
    print(f"Initial range: [{lambda_min}, {lambda_max}]")
    print(f"Tolerance: {tolerance}")
    print("="*60)
    
    # Initial points
    x0 = lambda_min
    x1 = lambda_max
    
    # Calculate initial function values
    f0 = calculate_average_mse(stocks, x0, n, split)
    f1 = calculate_average_mse(stocks, x1, n, split)
    
    print(f"Iteration 0: λ = {x0:.2f}, Avg MSE = {f0:.6f}")
    print(f"Iteration 1: λ = {x1:.2f}, Avg MSE = {f1:.6f}")
    
    for i in range(2, max_iterations + 1):
        # Check for convergence
        if abs(x1 - x0) < tolerance:
            print(f"\nConverged after {i-1} iterations!")
            break
            
        # Secant method formula
        if abs(f1 - f0) < 1e-12:  # Avoid division by zero
            print("Warning: Function values too close, stopping optimization")
            break
            
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        
        # Ensure x2 stays within reasonable bounds
        x2 = max(10, min(10000, x2))
        
        # Calculate function value at new point
        f2 = calculate_average_mse(stocks, x2, n, split)
        
        print(f"Iteration {i}: λ = {x2:.2f}, Avg MSE = {f2:.6f}")
        
        # Update points for next iteration
        x0, f0 = x1, f1
        x1, f1 = x2, f2
    
    optimal_lambda = x1
    optimal_mse = f1
    
    print(f"\nOptimal lambda found: {optimal_lambda:.2f}")
    print(f"Minimum average MSE: {optimal_mse:.6f}")
    
    return optimal_lambda, optimal_mse

def plot_optimization_results(stocks, lambda_range, optimal_lambda, optimal_mse, n=100000, split=30):
    """Plot MSE vs lambda to visualize the optimization process"""
    print(f"\nGenerating MSE vs Lambda plot...")
    
    # Calculate MSE for a range of lambda values
    lambda_values = np.linspace(lambda_range[0], lambda_range[1], 20)
    mse_values = []
    
    for i, lam in enumerate(lambda_values):
        print(f"Calculating MSE for λ = {lam:.1f} ({i+1}/20)")
        avg_mse = calculate_average_mse(stocks, lam, n, split)
        mse_values.append(avg_mse)
    
    # Create plot
    plt.figure(figsize=(12, 8))
    plt.plot(lambda_values, mse_values, 'b-', linewidth=2, label='Average MSE')
    plt.axvline(optimal_lambda, color='r', linestyle='--', linewidth=2, 
                label=f'Optimal λ = {optimal_lambda:.2f}')
    plt.axhline(optimal_mse, color='r', linestyle=':', alpha=0.7, 
                label=f'Min MSE = {optimal_mse:.6f}')
    
    plt.xlabel('Lambda (λ)')
    plt.ylabel('Average MSE across all stocks')
    plt.title('MSE vs Lambda Optimization')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    
    # Add text annotation for optimal point
    plt.annotate(f'Optimal Point\nλ = {optimal_lambda:.2f}\nMSE = {optimal_mse:.6f}',
                xy=(optimal_lambda, optimal_mse), xytext=(optimal_lambda*1.5, optimal_mse*2),
                arrowprops=dict(arrowstyle='->', color='red', alpha=0.7),
                fontsize=10, ha='center')
    
    plt.tight_layout()
    plt.show()

def run_multi_stock_analysis():
    """Run parabolic SAR analysis on 9 different stocks with lambda=1000"""
    # Define 9 different stocks
    stocks = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'NFLX', 'AMD']
    lambda_val = 1000
    n = 100000
    split = 30
    
    print(f"Running Parabolic SAR analysis on {len(stocks)} stocks with λ = {lambda_val}")
    print("="*70)
    
    stock_results = []
    
    for stock in stocks:
        try:
            result = run_single_stock_analysis(stock, lambda_val, n, split)
            stock_results.append(result)
        except Exception as e:
            print(f"Error analyzing {stock}: {e}")
            continue
    
    # Create visualization
    plot_multi_stock_results(stock_results, lambda_val)
    
    # Print summary table
    print("\n" + "="*80)
    print("SUMMARY STATISTICS FOR ALL STOCKS")
    print("="*80)
    print(f"{'Stock':<8} {'MSE':<12} {'MAE':<12} {'Correlation':<12} {'RMSE':<12}")
    print("-"*80)
    
    for result in stock_results:
        ticker = result['ticker']
        mse = result['mse']
        mae = result['mae']
        correlation = result['correlation']
        rmse = np.sqrt(mse)
        
        print(f"{ticker:<8} {mse:<12.6f} {mae:<12.6f} {correlation:<12.4f} {rmse:<12.6f}")
    
    # Find best performing stocks
    if stock_results:
        best_mse_idx = np.argmin([r['mse'] for r in stock_results])
        best_corr_idx = np.argmax([r['correlation'] for r in stock_results])
        
        print(f"\nBest MSE: {stock_results[best_mse_idx]['ticker']} (MSE = {stock_results[best_mse_idx]['mse']:.6f})")
        print(f"Best Correlation: {stock_results[best_corr_idx]['ticker']} (Corr = {stock_results[best_corr_idx]['correlation']:.4f})")
    
    return stock_results

def run_optimization_analysis():
    """Run optimization to find best lambda across all stocks"""
    stocks = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'NFLX', 'AMD']
    
    # Find optimal lambda using secant method
    optimal_lambda, optimal_mse = secant_method_optimization(stocks, lambda_min=100, lambda_max=5000)
    
    # Plot optimization results
    plot_optimization_results(stocks, [100, 5000], optimal_lambda, optimal_mse)
    
    # Run analysis with optimal lambda
    print(f"\nRunning analysis with optimal lambda = {optimal_lambda:.2f}")
    print("="*70)
    
    optimal_results = []
    for stock in stocks:
        try:
            result = run_single_stock_analysis(stock, optimal_lambda, 100000, 30)
            optimal_results.append(result)
        except Exception as e:
            print(f"Error analyzing {stock}: {e}")
            continue
    
    # Create visualization with optimal lambda
    plot_multi_stock_results(optimal_results, optimal_lambda)
    
    # Print summary for optimal lambda
    print("\n" + "="*80)
    print(f"SUMMARY STATISTICS WITH OPTIMAL LAMBDA = {optimal_lambda:.2f}")
    print("="*80)
    print(f"{'Stock':<8} {'MSE':<12} {'MAE':<12} {'Correlation':<12} {'RMSE':<12}")
    print("-"*80)
    
    total_mse = 0
    for result in optimal_results:
        ticker = result['ticker']
        mse = result['mse']
        mae = result['mae']
        correlation = result['correlation']
        rmse = np.sqrt(mse)
        total_mse += mse
        
        print(f"{ticker:<8} {mse:<12.6f} {mae:<12.6f} {correlation:<12.4f} {rmse:<12.6f}")
    
    avg_mse = total_mse / len(optimal_results)
    print(f"\nAverage MSE across all stocks: {avg_mse:.6f}")
    
    return optimal_lambda, optimal_results

# Run the optimization analysis
if __name__ == "__main__":
    # Run optimization to find best lambda
    optimal_lambda, optimal_results = run_optimization_analysis()