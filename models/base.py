from abc import ABC, abstractmethod

import numpy as np


class scaler:
    def __init__(self):
        self.min = None
        self.max = None

    def transform(self, x):
        x = np.array(x, dtype=float)
        self.min = np.min(x, axis=0)
        self.max = np.max(x, axis=0)
        if self.min is None or self.max is None:
            print("you need to fit the model first")
            return
        scaled_x = (x - self.min) / (self.max - self.min)
        return scaled_x

    def inverse_transform(self, x):
        x = np.array(x, dtype=float)
        if self.min is None or self.max is None:
            print("you need to fit the model first")
            return
        original_x = x * (self.max - self.min) + self.min
        return original_x


class model(ABC):
    @abstractmethod
    def fit(self, x, y):
        pass

    @abstractmethod
    def predict(self, x):
        pass
