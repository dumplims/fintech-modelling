import numpy as np
import matplotlib.pyplot as plt

def smoothing(p):
	return (np.sqrt(p) + np.sqrt(1-p) + 1)/ 2

class GeneticAlgorithm:
	def __init__(self, population_size, initial_value, mutation, randomness):
		self.population_size = population_size
		self.mutation = mutation
		self.randomness = randomness
		self.population = self.mutate(np.tile(initial_value, (population_size, 1)))
		self.points = []

	def mutate(self, population):
		return population + np.random.uniform(-self.mutation, self.mutation, size=population.shape)

	def new_generation(self):
		pairs = np.random.geometric(p=(1-self.randomness), size=(self.population_size, 2))
		parents = self.population[pairs]

		interpolation_factor = np.reshape(smoothing(np.random.uniform(0, 1, size=self.population_size)), (-1, 1))
		children = parents[:,0] * interpolation_factor + parents[:,1] * (1-interpolation_factor)

		return self.mutate(children)

	def run(self, generations, fitness_function):
		for n in range(generations):
			fitness_scores = fitness_function(self.population)
			for i, j in zip(self.population, fitness_scores):
				self.points.append([n, i, j])
			sort_order = np.argsort(fitness_scores)[::-1]
			self.population = self.population[sort_order]
			self.population = self.new_generation()
			print(self.population)

		return self.population

	def plot(self, ax=None):
		if ax is None:
			ax = plt
		x = [i[1][0] for i in self.points]
		y = [i[2] for i in self.points]
		ax.scatter(x, y)
		return x, y