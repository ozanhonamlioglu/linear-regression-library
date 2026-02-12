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

    def train(self, X, y):
        n = len(y)  # number of rows (products)
        _, features = X.shape
        self.weights = np.zeros(features)  # initilize features as 0
        self.bias = 0  # bias reset

        for _ in range(self.epoch):
            prediction = np.dot(X, self.weights).reshape(-1, 1)  # y_hat
            error = y.to_frame() - prediction

            gw = (-(2 / n) * np.dot(X.T, error)).reshape(-1)
            gb = -(2 / n) * np.sum(error)

            self.weights -= self.L * gw
            self.bias -= self.L * gb

    def predict(self, x):
        return np.dot(x, self.weights) + self.bias


if __name__ == "__main__":
    ########### TEST ##########
    import pandas as pd

    df = pd.read_csv("houses.csv")  # load csv data
    X = df.drop(["Price_USD"], axis=1)  # extract result column
    y = df["Price_USD"]  # save result column

    lr = LinearRegression(L=1e-7)
    lr.train(X, y)
    predict = lr.predict(X)
    loss = lr.rmse(predict.reshape(-1, 1), np.array(y).reshape(-1, 1))

    print(f"Weights: {lr.weights} - Bias: {lr.bias}\n")
    print(predict[:30].reshape(-1, 1))
    print(f"Total loss is: {loss} USD off")
