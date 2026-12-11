from .classification.decision_tree import decision_tree
from .classification.logistic_regression import logistic
from .classification.softmax_regression import softmax_regression
from .linear_regression import linear
from .regression.decision_tree_regression import decision_tree_regression

__all__ = [
    "decision_tree",
    "decision_tree_regression",
    "linear",
    "logistic",
    "softmax_regression",
]
