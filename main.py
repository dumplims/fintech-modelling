import yfinance as yf
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime, timedelta

ticker = yf.Ticker("TLSA")

# Get 10 years of data
data = ticker.history(period="10y")
close_prices = data["Close"]
dates = data.index

# Calculate price differences
diff = close_prices.diff().dropna()

# Split into first 5 years and last 5 years
split_idx = (3*len(dates))//5
mid_date = dates[split_idx]
first_5_years = diff[diff.index < mid_date]
last_5_years = diff[diff.index >= mid_date]

print(f"First 5 years data points: {len(first_5_years)}")
print(f"Last 5 years data points: {len(last_5_years)}")

# Perform FFT on first 5 years
fft_vals = np.fft.fft(first_5_years.values)
fft_freqs = np.fft.fftfreq(len(first_5_years))

# Get Fourier coefficients (amplitudes and phases)
amplitudes = np.abs(fft_vals)
phases = np.angle(fft_vals)

# Keep only significant frequencies (top 20% by amplitude)
sorted_indices = np.argsort(amplitudes)[::-1]
n_significant = max(1, len(amplitudes) // 5)  # Keep top 20%
significant_indices = sorted_indices[:n_significant]

print(f"Using {n_significant} significant frequency components")

# First, let's reconstruct the training data to check our reconstruction
N_train = len(first_5_years)
t_train = np.arange(N_train)

# Reconstruct the training data using Fourier series
reconstructed_train = np.zeros(N_train)
for i in significant_indices:
    freq = fft_freqs[i]
    amplitude = amplitudes[i]
    phase = phases[i]
    reconstructed_train += amplitude * np.cos(2 * np.pi * freq * t_train + phase)

# Normalize the training reconstruction to match the actual training data
reconstructed_train = reconstructed_train * (np.std(first_5_years) / np.std(reconstructed_train))

# Generate time points for the entire dataset
N_total = len(diff)
t_total = np.arange(N_total)

# Reconstruct the signal using Fourier series for the entire dataset
reconstructed_total = np.zeros(N_total)
for i in significant_indices:
    freq = fft_freqs[i]
    amplitude = amplitudes[i]
    phase = phases[i]
    reconstructed_total += amplitude * np.cos(2 * np.pi * freq * t_total + phase)

# Normalize the reconstructed signal to have similar scale to the actual data
reconstructed_total = reconstructed_total * (np.std(diff) / np.std(reconstructed_total))

# Compute the actual cumulative sum of the original data (from diff)
actual_cumsum = np.cumsum(diff.values)
actual_cumsum -= actual_cumsum[split_idx]

cumalative_reconstructed_total = np.cumsum(reconstructed_total) 
cumalative_reconstructed_total -= cumalative_reconstructed_total[split_idx]

# Find k (a coefficient) that minimizes the least squares error between
# cumalative_reconstructed_total * k and the original cumulative sum of the data

# Solve analytically for k that minimizes sum((k * cumalative_reconstructed_total - actual_cumsum)^2)
numerator = np.sum(cumalative_reconstructed_total * actual_cumsum)
denominator = np.sum(cumalative_reconstructed_total ** 2)
if denominator == 0:
    k_opt = 0.0
else:
    k_opt = numerator / denominator

# Apply the optimal k to the reconstructed cumulative signal
cumalative_reconstructed_total_aligned = cumalative_reconstructed_total * k_opt

print(f"Optimal k (coefficient) for least squares alignment: {k_opt:.4f}")


# Plot comparison
plt.figure(figsize=(18, 6))

# Plot 1: FFT spectrum of first 5 years
plt.subplot(1, 3, 1)
pos_mask = fft_freqs > 0
freqs = fft_freqs[pos_mask]
magnitudes = amplitudes[pos_mask]
plt.bar(freqs, magnitudes, width=0.0005)
plt.xlabel('Frequency')
plt.ylabel('Magnitude')
plt.title('FFT Spectrum - First 5 Years')
plt.xlim(0, 0.1)  # Focus on lower frequencies

# Plot 2: Cumulative sum comparison across whole period
plt.subplot(1, 3, 2)
# Find the index where the split occurs

# Calculate cumulative sums starting from the split point
plt.plot(diff.index, actual_cumsum, 'b-', label='Actual Cumulative', alpha=0.7, linewidth=2)
plt.plot(diff.index, cumalative_reconstructed_total_aligned, 'r--', label='Predicted Cumulative', linewidth=2)
plt.axvline(x=mid_date, color='g', linestyle=':', alpha=0.7, label='Training/Test Split')
plt.xlabel('Date')
plt.ylabel('Cumulative Price Change')
plt.title('Cumulative Change from Split Point')
plt.legend()
plt.xticks(rotation=45)

# Plot 3: Prediction error for last 5 years
plt.subplot(1, 3, 3)
# error_last = last_5_years.values - reconstructed_last
# plt.plot(last_5_years.index, error_last, 'g-', alpha=0.7, linewidth=2)
plt.plot(diff.index, actual_cumsum - cumalative_reconstructed_total_aligned)
plt.axhline(y=0, color='k', linestyle='--', alpha=0.5)
plt.xlabel('Date')
plt.ylabel('Prediction Error')
plt.title('Last 5 Years: Prediction Error')
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

# Calculate prediction statistics
mse_cumulative = np.mean((actual_cumsum - cumalative_reconstructed_total_aligned)**2)
correlation_cumulative = np.corrcoef(actual_cumsum, cumalative_reconstructed_total_aligned)[0, 1]

# Calculate statistics for the test period (after split)
test_actual_cumsum = actual_cumsum[split_idx:]
test_predicted_cumsum = cumalative_reconstructed_total_aligned[split_idx:]
mse_test = np.mean((test_actual_cumsum - test_predicted_cumsum)**2)
correlation_test = np.corrcoef(test_actual_cumsum, test_predicted_cumsum)[0, 1]

# Calculate statistics for the training period (before split)
train_actual_cumsum = actual_cumsum[:split_idx]
train_predicted_cumsum = cumalative_reconstructed_total_aligned[:split_idx]
mse_train = np.mean((train_actual_cumsum - train_predicted_cumsum)**2)
correlation_train = np.corrcoef(train_actual_cumsum, train_predicted_cumsum)[0, 1]

print(f"\n=== PREDICTION STATISTICS ===")
print(f"\nOptimal Scaling Coefficient (k): {k_opt:.4f}")
print(f"\nFull Dataset (Cumulative):")
print(f"  Mean Squared Error: {mse_cumulative:.6f}")
print(f"  Correlation Coefficient: {correlation_cumulative:.4f}")
print(f"  RMSE: {np.sqrt(mse_cumulative):.6f}")

print(f"\nTraining Period (First 60%):")
print(f"  Mean Squared Error: {mse_train:.6f}")
print(f"  Correlation Coefficient: {correlation_train:.4f}")
print(f"  RMSE: {np.sqrt(mse_train):.6f}")

print(f"\nTest Period (Last 40%):")
print(f"  Mean Squared Error: {mse_test:.6f}")
print(f"  Correlation Coefficient: {correlation_test:.4f}")
print(f"  RMSE: {np.sqrt(mse_test):.6f}")

print(f"\nData Summary:")
print(f"  Training Data Points: {split_idx}")
print(f"  Test Data Points: {len(diff) - split_idx}")
print(f"  Total Data Points: {len(diff)}")
print(f"  Significant Frequencies Used: {n_significant}")
print(f"  Training Period: {diff.index[0].date()} to {diff.index[split_idx-1].date()}")
print(f"  Test Period: {diff.index[split_idx].date()} to {diff.index[-1].date()}")