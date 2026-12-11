import numpy as np

from ...base import model, scaler


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def softmax(z):
    exp_z = np.exp(z - np.max(z))
    return exp_z / np.sum(exp_z)


class logistic(model):
    def __init__(self, n, A=0, B=0, use=None):
        self.A = A
        self.n = n
        self.B = B
        self.use = use

    def scaler(self, x):
        scalered_x = scaler(x)
        return scalered_x

    def fit(self, x, y, use):
        x = np.array(x, dtype=float)
        y = np.array(y, dtype=float)
        x_bias = np.c_[np.ones(x.shape[0]), x]
        w = np.zeros((x_bias.shape[1], 1))

        for i in range(self.n):
            z = x_bias @ w
            if use == "sigmoid":
                h = sigmoid(z)
            else:
                h = softmax(z)
            gradient = x_bias.T @ (h - y.reshape(-1, 1)) / y.size
            w = w - 0.01 * gradient
        self.A = w
        self.B = w[0]
        self.use = use
        return self.A, self.B

    def predict_proba(self, x):
        x = np.array(x, dtype=float)
        x_bias = np.c_[np.ones(x.shape[0]), x]
        z = x_bias @ self.A
        if self.use == "sigmoid":
            probs = sigmoid(z)
        else:
            probs = softmax(z)
        return probs

    def predict(self, x, threshold=0.5):
        probs = self.predict_proba(x)
        if self.use == "sigmoid":
            return (probs >= threshold).astype(int).flatten()
        else:
            return np.argmax(probs, axis=1)

    def confusion_matrix(self, y_true, y_pred):
        if len(y_true) == 0 or len(y_true) != len(y_pred):
            print("empty array")
            return
        True_positive = 0
        False_positive = 0
        True_negative = 0
        False_negative = 0
        for i in range(len(y_true)):
            if y_true[i] == 1 and y_pred[i] == 1:
                True_positive = True_positive + 1
            elif y_true[i] == 0 and y_pred[i] == 1:
                False_positive = False_positive + 1
            elif y_true[i] == 0 and y_pred[i] == 0:
                True_negative = True_negative + 1
            elif y_true[i] == 1 and y_pred[i] == 0:
                False_negative = False_negative + 1
        return np.array(
            [[True_positive, False_positive], [False_negative, True_negative]]
        )

    def accuracy(self, y_true, y_pred):
        a = self.confusion_matrix(y_true, y_pred)
        return (a[0, 0] + a[1, 1]) / np.sum(a)

    def precision(self, y_true, y_pred):
        a = self.confusion_matrix(y_true, y_pred)
        return a[0, 0] / (a[0, 0] + a[0, 1])

    def recall(self, y_true, y_pred):
        a = self.confusion_matrix(y_true, y_pred)
        return a[0, 0] / (a[0, 0] + a[1, 0])

    def f1_score(self, y_true, y_pred):
        p = self.precision(y_true, y_pred)
        r = self.recall(y_true, y_pred)
        return 2 * (p * r) / (p + r)
