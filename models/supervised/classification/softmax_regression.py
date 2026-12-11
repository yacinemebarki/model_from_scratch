import numpy as np

from ...base import model


def softmax(z):
    exp_z = np.exp(z - np.max(z))
    return exp_z / np.sum(exp_z)
def fit_softmax(x,y,learning_rate=0.01,epochs=1000):
    x=np.array(x)
    y=np.array(y)
    n_samples,n_features=x.shape
    n_classes=len(np.unique(y))
    b=np.zeros(n_classes)
    w=np.random.randn(n_features,n_classes)*0.01
    
    y = np.array(y)
    Y=np.eye(n_classes)[y]
    z=[]
    p=[]
    loss=0
    for i in range(epochs):
        loss=0
        for j in range(n_samples):
            
            z=np.array([x[j] @ w[:,k] + b[k] for k in range(n_classes)])
            p=softmax(z)

            
            loss += -np.log(p[y[j]])
            for k in range(n_classes):
                if k == y[j]:
                    p[k] -= 1
                w[:,k] -= learning_rate * x[j] * p[k]
                b[k] -= learning_rate * p[k]
    return w, b


class softmax_regression(model):
    def __init__(self, weights=None, bias=None):
        self.weights = weights
        self.bias = bias

    def fit(self, x, y, learning_rate=0.01, epochs=1000):
        self.weights, self.bias = fit_softmax(x, y, learning_rate, epochs)
        return self.weights, self.bias

    def predict(self, x):
        x = np.array(x)
        n_samples = x.shape[0]
        z = np.dot(x, self.weights) + self.bias
        p = softmax(z)
        predictions = np.argmax(p, axis=1)
        return predictions