import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.stats import genhyperbolic
from scipy.optimize import minimize
import warnings
warnings.filterwarnings('ignore')

def parabolic_mc(y, n, params):
    """Run Monte Carlo simulation with generalized hyperbolic distribution"""
    rev_y = y[::-1]
    coefficients = []
    c = 0
    
    while c < n:
        try:
            # Generate 3 random samples from genhyperbolic distribution
            x1, x2, x3 = np.clip(np.round(genhyperbolic.rvs(*params, size=3)).astype(int), 0, len(rev_y)-1)
            
            if x1 != x2 and x1 != x3 and x2 != x3:
                c += 1
            else: 
                continue
                
            # Solve for parabolic coefficients
            vandermonde = np.array([[1, x1, x1**2], [1, x2, x2**2], [1, x3, x3**2]])
            coefficients.append(np.linalg.solve(vandermonde, rev_y[[x1, x2, x3]]))
        except:
            continue

    return np.mean(coefficients, axis=0), np.std(coefficients, axis=0), coefficients

def fast_parabolic(y, n, params):
    rev_y = y[::-1]
    coefficients = np.zeros(3)
    xs = np.clip(np.round(genhyperbolic.rvs(*params, size=(n, 3))).astype(int), 0, len(rev_y)-1)
    safe_xs = xs[np.logical_and.reduce([xs[:, 0] != xs[:, 1], xs[:, 0] != xs[:, 2], xs[:, 1] != xs[:, 2]])]
    #print("Using", len(safe_xs),"/" ,n, "samples")
    vandermonde = np.stack([np.ones((len(safe_xs), 3)), safe_xs, safe_xs**2], axis=1)
    #print(vandermonde.shape)
    #print(np.array(rev_y.values)[safe_xs].shape)
    coefficients = np.mean(np.linalg.solve(vandermonde, np.reshape(np.array(rev_y.values)[safe_xs], (len(safe_xs), 3,1))), axis=0)
    return coefficients

def parabolic(x, coefficients):
    """Parabolic function"""
    a, b, c = coefficients
    return a + b * x + c * x**2

# Define stocks to analyze
stocks = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'NFLX', 'AMD']

stock_series = {stock: yf.Ticker(stock).history(period="10y")["Close"] for stock in stocks}

def calculate_mse_for_params(params, stocks, n=50000, split=30):
    """Calculate average MSE across all stocks for given distribution parameters"""
    total_mse = 0
    successful_stocks = 0
    
    for stock in stocks:
            # Get stock data
            y = stock_series[stock]
            train_y = y[:-split]
            test_y = y[-split:]
            x_range = np.arange(-len(test_y), 0)
            
            # Run Monte Carlo
            coefficients = fast_parabolic(train_y, n, params)
            print(coefficients)
            predicted_y = parabolic(x_range, coefficients)
            
            # Calculate MSE on test period
            test_predicted = predicted_y
            test_actual = test_y.values
            mse = np.mean((test_actual - test_predicted)**2)
            
            total_mse += mse
            successful_stocks += 1
    
    if successful_stocks == 0:
        return float('inf')
    
    return total_mse / successful_stocks

def optimize_distribution_params(stocks, n=50000, split=30):
    """Optimize all 5 genhyperbolic distribution parameters using scipy.optimize"""
    
    print("Optimizing 5 genhyperbolic distribution parameters...")
    print("Parameters: [p, a, b, loc, scale]")
    print("="*60)
    
    # Initial guess for genhyperbolic parameters
    # p: shape parameter, a: first shape parameter, b: second shape parameter
    # loc: location parameter, scale: scale parameter
    initial_params = [0.5, 1.0, 0.0, 1000.0, 500.0]
    
    # Bounds for each parameter
    bounds = [
        (-2, 2),      # p: shape parameter
        (0.1, 10),    # a: first shape parameter  
        (-5, 5),      # b: second shape parameter
        (10, 5000),   # loc: location parameter
        (10, 2000)    # scale: scale parameter
    ]
    
    # Objective function
    def objective(params):
        # Ensure genhyperbolic parameter constraints are met
        # a > |b| for genhyperbolic
        p, a, b, loc, scale = params
        # Enforce a > |b| + epsilon
        epsilon = 1e-6
        if a <= abs(b) + epsilon:
            # Penalize invalid parameter set
            return float('inf')
        rmse = np.sqrt(calculate_mse_for_params(params, stocks, n, split))
        print(f"Params: [{params[0]}, {params[1]}, {params[2]}, {params[3]}, {params[4]}] -> RMSE: {rmse}")
        return rmse
    
    # [5.0445825e-01 1.0012165e+00 1.6233250e-04 1.0012165e+03 5.0207375e+02]

    # Run optimization
    result = minimize(
        objective,
        initial_params,
        method='Nelder-Mead',
        bounds=bounds,
        options={'maxiter': 500, 'disp': True}
    )
    
    optimal_params = result.x
    optimal_mse = result.fun
    
    print(f"\nOptimization completed!")
    print(f"Optimal parameters: {optimal_params}")
    print(f"Minimum MSE: {optimal_mse:.6f}")
    print(f"Success: {result.success}")
    
    return optimal_params, optimal_mse

def run_analysis_with_optimal_params(stocks, optimal_params, n=100000, split=30):
    """Run analysis with optimal parameters and show results"""
    
    print(f"\nRunning analysis with optimal parameters...")
    print("="*60)
    
    results = []
    
    for stock in stocks:
        try:
            print(f"Analyzing {stock}...")
            
            # Get stock data
            y = yf.Ticker(stock).history(period="10y")["Close"]
            train_y = y[:-split]
            test_y = y[-split:]
            x_range = np.arange(-len(test_y), len(train_y))
            
            # Run Monte Carlo with optimal parameters
            coefficients, std_dev, raw = parabolic_mc(train_y, n, optimal_params)
            mc_std = np.std(raw, axis=0) / np.sqrt(n)
            
            predicted_y = parabolic(x_range, coefficients)
            upper_y = parabolic(x_range, coefficients + mc_std)
            lower_y = parabolic(x_range, coefficients - mc_std)
            
            # Calculate metrics
            test_predicted = predicted_y[-split:]
            test_actual = test_y.values
            
            mse = np.mean((test_actual - test_predicted)**2)
            mae = np.mean(np.abs(test_actual - test_predicted))
            correlation = np.corrcoef(test_actual, test_predicted)[0, 1]
            
            results.append({
                'ticker': stock,
                'mse': mse,
                'mae': mae,
                'correlation': correlation,
                'y': y,
                'x_range': x_range,
                'predicted_y': predicted_y,
                'upper_y': upper_y,
                'lower_y': lower_y,
                'split': split
            })
            
            print(f"  MSE: {mse:.6f}, MAE: {mae:.6f}, Correlation: {correlation:.4f}")
            
        except Exception as e:
            print(f"Error analyzing {stock}: {e}")
            continue
    
    return results

def plot_results(results, optimal_params):
    """Plot results for all stocks"""
    
    num_stocks = len(results)
    fig, axes = plt.subplots(3, 3, figsize=(20, 15))
    axes = axes.flatten()
    
    colors = plt.cm.tab10(np.linspace(0, 1, num_stocks))
    
    for i, result in enumerate(results):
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
        
        ax.set_title(f'{ticker}\nMSE: {result["mse"]:.2f}, Corr: {result["correlation"]:.3f}')
        ax.set_xlabel('Time Index')
        ax.set_ylabel('Price')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(bottom=0)
    
    # Hide unused subplots
    for i in range(num_stocks, 9):
        axes[i].set_visible(False)
    
    plt.suptitle(f'Optimized Genhyperbolic Parameters: {optimal_params}', fontsize=14)
    plt.tight_layout()
    plt.show()

def print_summary(results, optimal_params, optimal_mse):
    """Print summary statistics"""
    
    print("\n" + "="*80)
    print("OPTIMIZATION SUMMARY")
    print("="*80)
    print(f"Optimal Parameters: {optimal_params}")
    print(f"Minimum Average MSE: {optimal_mse:.6f}")
    print("\n" + "="*80)
    print("STOCK RESULTS")
    print("="*80)
    print(f"{'Stock':<8} {'MSE':<12} {'MAE':<12} {'Correlation':<12} {'RMSE':<12}")
    print("-"*80)
    
    total_mse = 0
    for result in results:
        ticker = result['ticker']
        mse = result['mse']
        mae = result['mae']
        correlation = result['correlation']
        rmse = np.sqrt(mse)
        total_mse += mse
        
        print(f"{ticker:<8} {mse:<12.6f} {mae:<12.6f} {correlation:<12.4f} {rmse:<12.6f}")
    
    avg_mse = total_mse / len(results)
    print(f"\nAverage MSE across all stocks: {avg_mse:.6f}")

# Main execution
if __name__ == "__main__":
    
    # Optimize distribution parameters
    optimal_params, optimal_mse = optimize_distribution_params(stocks, n=50000, split=30)
    
    # Run analysis with optimal parameters
    #results = run_analysis_with_optimal_params(stocks, optimal_params, n=100000, split=30)
    
    # Plot results
    #plot_results(results, optimal_params)
    
    # Print summary
    #print_summary(results, optimal_params, optimal_mse)