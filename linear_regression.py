import numpy as np

class LinearRegression:
  def __init__(self, epoch=1000, L=1e-4):
    self.epoch = epoch
    self.L = L
    self.weights = None
    self.bias = 0

  # pass ndarray (x, 1) shaped
  def loss(self, predict, y_test):
    return np.mean((y_test - predict) ** 2)

  def rmse(self, predict, y_test):
    mse = np.mean((y_test - predict) ** 2)
    return np.sqrt(mse)

  def train(self, x_train, y_train):
    n = len(y_train)  # number of rows (products)
    _, features = x_train.shape
    self.weights = np.zeros(features)  # initilize features as 0
    self.bias = 0  # bias reset

    for _ in range(self.epoch):
      prediction = np.dot(x_train, self.weights).reshape(-1, 1)  # y_hat
      error = y_train.to_frame() - prediction

      gw = (-(2 / n) * np.dot(x_train.T, error)).reshape(-1)
      gb = -(2 / n) * np.sum(error)

      self.weights -= self.L * gw
      self.bias -= self.L * gb

  def predict(self, x):
    return np.dot(x, self.weights) + self.bias
