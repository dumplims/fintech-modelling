from operator import ne
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
import pandas as pd
from genetic import GeneticAlgorithm
import itertools

def fast_parabolic(y, n, params):
	rev_y = y[::-1]
	coefficients = np.zeros(3)
	xs = np.clip(np.random.geometric(p=np.clip(params, 0, 1), size=(n, 3)).astype(int), 0, len(rev_y)-1)
	safe_xs = xs[np.logical_and.reduce([xs[:, 0] != xs[:, 1], xs[:, 0] != xs[:, 2], xs[:, 1] != xs[:, 2]])]

	# 2. Extract x-indices for clarity
	x1, x2, x3 = safe_xs[:, 0], safe_xs[:, 1], safe_xs[:, 2]

	# 3. Correctly construct the batch Vandermonde matrix (V).
	# The shape must be (N_safe, 3, 3).
	# Each N_safe slice must be [[1, x1, x1**2], [1, x2, x2**2], [1, x3, x3**2]]
	
	# Stack the three rows of each Vandermonde matrix.
	# Row 1: [1, x1, x1**2] (shape: N_safe, 3)
	row1 = np.stack([np.ones(len(safe_xs)), x1, x1**2], axis=1) 
	# Row 2: [1, x2, x2**2] (shape: N_safe, 3)
	row2 = np.stack([np.ones(len(safe_xs)), x2, x2**2], axis=1)
	# Row 3: [1, x3, x3**2] (shape: N_safe, 3)
	row3 = np.stack([np.ones(len(safe_xs)), x3, x3**2], axis=1)
	
	# Final stack along axis 1 to form the (N_safe, 3, 3) batch tensor
	V = np.stack([row1, row2, row3], axis=1) 

	# 4. Correctly construct the right-hand side y-vector (Y).
	# Shape must be (N_safe, 3) or (N_safe, 3, 1). (Numpy's solve handles both)
	Y = np.array(rev_y.values)[safe_xs].reshape(-1, 3, 1) # Shape (N_safe, 3)

	# 5. Vectorized Batch Solve.
	# Returns an array of coefficient vectors (solutions). Shape: (N_safe, 3)
	solutions = np.linalg.solve(V, Y)
	
	# 6. Final Averaging.
	# Take the mean of the N_safe solution vectors.
	return np.mean(solutions, axis=0)

def parabolic_mc(y, n, lm):
	rev_y = y[::-1]
	coefficients = []
	c = 0
	while c < n:
		x1, x2, x3 = np.clip(np.round(np.random.geometric(p=np.clip(lm, 0, 1), size=3)).astype(int), 0, len(rev_y)-1)
		if x1 != x2 and x1 != x3 and x2 != x3:
			c += 1
		else: 
			continue
		vandermonde = np.array([[1, x1, x1**2], [1, x2, x2**2], [1, x3, x3**2]])
		coefficients.append(np.linalg.solve(vandermonde, rev_y[[x1, x2, x3]]))

	return np.mean(coefficients, axis=0)

def parabolic(x, coefficients):
	a, b, c = coefficients
	return a + b * x + c * x**2

def run_multiple_stock_analysis(tickers, lambda_val=2000, n=100000, split=120):
	"""Run parabolic SAR analysis on multiple stocks"""
	return sum(run_single_stock_analysis(ticker, lambda_val, n, split)[0] for ticker in tickers)

ticker_data = {}

# 4.5 - 4.8 is magic number 

def max_tradeable_volume(x):
	sign = 1 if x[0] > 0 else -1
	max_volume = 0
	sections = []
	new_section = [abs(x[0])]
	for i in x[1:]:
		if sign * i > 0:
			new_section.append(abs(i))
		else:
			sections.append(new_section)
			new_section = [abs(i)]
			sign = -sign

	maxes = [max(section) for section in sections]
	return sum([i+j for i, j in itertools.pairwise(maxes)])

def get_yf_data(ticker):
	if ticker in ticker_data:
		return ticker_data[ticker]
	else:
		ticker_data[ticker] = yf.Ticker(ticker).history(period="10y")["Close"]
		return ticker_data[ticker]

def run_single_stock_analysis(ticker_symbol, lambda_val=2000, n=100000, split=120):
	"""Run parabolic SAR analysis on a single stock"""
	
	# Get data
	y = get_yf_data(ticker_symbol)
	train_y = y[:-split]
	test_y = y[-split:]
	x_range = np.arange(-len(test_y), len(train_y))
	
	# Run Monte Carlo
	coefficients = fast_parabolic(train_y, n, lambda_val)
	predicted_y = parabolic(x_range, coefficients)[::-1]

	return max_tradeable_volume(test_y.values - predicted_y[-split:]), coefficients

	# return abs(np.mean(test_y.values - predicted_y[-split:])), coefficients

GA = GeneticAlgorithm(population_size=20, initial_value=5, mutation=0.1, randomness=0.1)

def fitness_function(population):
	mae = []
	for i in population:
		mae.append(run_multiple_stock_analysis(["MSFT", "AAPL", "GOOGL", "AMZN", "TSLA", "META", "NVDA", "NFLX", "AMD"], lambda_val=np.exp(-i[0])))
	return np.array(mae)

x = GA.run(generations=100, fitness_function=fitness_function)
print(x[0])
# 5.86392978

# w = np.linspace(0.1,20, 1000)
# fitness = fitness_function(w.reshape(-1, 1))
# plt.plot(w, fitness)
# plt.yscale('log')
GA.plot()
plt.show()

# tickers = ["MSFT", "AAPL", "GOOGL", "AMZN", "TSLA", "META", "NVDA", "NFLX", "AMD"]
# fig, axes = plt.subplots(3, 3, figsize=(15, 10))
# axes = axes.flatten()
# # axes = [plt]

# split = 120

# lambda_val = np.exp(-6.1)

# for i, ticker in enumerate(tickers):
# 	y = get_yf_data(ticker)
# 	train_y = y[:-split]
# 	test_y = y[-split:]
# 	x_range = np.arange(-len(test_y), len(train_y))

# 	coefficients = fast_parabolic(train_y, 1000000, lambda_val)
# 	print(coefficients)
# 	predicted_y = parabolic(x_range, coefficients)

# 	print(predicted_y)

# 	axes[i].plot(x_range, y)
# 	axes[i].plot(x_range, predicted_y[::-1])

# 	# axes[i].set_title(ticker)
# 	axes[i].axvline(x=len(y) - split*2, color='r', linestyle='--')

# plt.show()

