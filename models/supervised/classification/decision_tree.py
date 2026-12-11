import numpy as np

from ...base import model
from decision_tree_algorithm import fit_tree, print_tree


class decision_tree(model):
    def __init__(self, root=None):
        self.root = root

    def fit(self, x, y):
        self.root = fit_tree(x, y)
        return self.root

    def print_tree(self):
        print_tree(self.root)

    def predict(self, root, x):
        if root is None:
            return
        if len(np.unique(root.lable)) == 1:
            return root.lable[0]
        if x == 0:
            return self.predict(root.left, x)
        else:
            return self.predict(root.right, x)
