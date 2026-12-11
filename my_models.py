"""Compatibility imports for the model classes now grouped under ``models``."""

from models.base import model, scaler
from decision_tree_algorithm import (
    fit_regression,
    fit_tree,
    print_tree_regression,
)
from models.neural.feedforward import (
    neural_network,
    neural_network_model,
    sigmoid,
    sigmoid_derivative,
)
from models.supervised.classification.softmax_regression import fit_softmax
from models.supervised.classification.decision_tree import decision_tree
from models.supervised.classification.logistic_regression import logistic, softmax
from models.supervised.classification.softmax_regression import softmax_regression
from models.supervised.linear_regression import linear
from models.supervised.regression.decision_tree_regression import (
    decision_tree_regression,
)
from models.unsupervised.k_means import k_means, k_means_model

__all__ = [
    "decision_tree",
    "decision_tree_regression",
    "fit_regression",
    "fit_softmax",
    "fit_tree",
    "k_means",
    "k_means_model",
    "linear",
    "logistic",
    "model",
    "neural_network",
    "neural_network_model",
    "print_tree_regression",
    "scaler",
    "sigmoid",
    "sigmoid_derivative",
    "softmax",
    "softmax_regression",
]
