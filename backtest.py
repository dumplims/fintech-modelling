import yfinance as yf
import numpy as np
from typing import Callable

class SimpleBacktest:
	def __init__(self, ticker, history_length="10y"):
		self.ticker = yf.Ticker(ticker)
		self.history = self.ticker.history(period=history_length)["Close"]

	def run(self, model: Callable[[np.ndarray], tuple[float, float]], min_model_length: int, trade_threshold: tuple[float, float] = (1,1)):
		profit = 0
		committed = 0
		trades = 0
		for i in range(min_model_length, len(self.history)):
			model_input = self.history[:i]
			x, err = model(model_input)
			if committed == 0 and self.history[i] < x - trade_threshold[0]*err:
				committed = self.history[i]
				trades += 1
			elif committed != 0 and self.history[i] > x + trade_threshold[1]*err:
				profit += self.history[i] - committed
				committed = 0
		return profit, trades, committed