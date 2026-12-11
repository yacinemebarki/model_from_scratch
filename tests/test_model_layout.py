import unittest

import numpy as np

from models.neural.feedforward import neural_network_model
from models.supervised.classification.decision_tree import decision_tree
from models.supervised.classification.logistic_regression import logistic
from models.supervised.classification.softmax_regression import softmax_regression
from models.supervised.linear_regression import linear
from models.supervised.regression.decision_tree_regression import (
    decision_tree_regression,
)
from models.text.tfidf import TFIDF
from models.unsupervised.k_means import k_means_model


class ModelLayoutTests(unittest.TestCase):
    def test_linear_regression_module(self):
        model = linear()
        model.fit([1, 2, 3], [3, 5, 7])
        self.assertAlmostEqual(model.A, 2)
        self.assertEqual(model.predict([4]), [9])

    def test_classification_modules(self):
        classifier = logistic(n=2)
        classifier.fit([[0], [1]], [0, 1], "sigmoid")
        self.assertEqual(classifier.predict([[0], [1]]).shape, (2,))

        tree = decision_tree()
        root = tree.fit(np.array([0, 0, 1, 1]), np.array([0, 0, 1, 1]))
        self.assertEqual(tree.predict(root, 0), 0)
        self.assertEqual(tree.predict(root, 1), 1)

        softmax_model = softmax_regression()
        softmax_model.fit([[0, 1], [1, 0]], [0, 1], epochs=2)
        self.assertEqual(softmax_model.predict([[0, 1], [1, 0]]).shape, (2,))

    def test_regression_and_unsupervised_modules(self):
        tree = decision_tree_regression(max_depth=2)
        root = tree.fit(np.array([[0], [1], [2], [3]]), np.array([0, 1, 2, 3]))
        self.assertIsNotNone(tree.predict(root, 1))

        np.random.seed(0)
        x = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0]])
        clusterer = k_means_model()
        labels, centroids = clusterer.fit(x.copy(), k=2, max_iters=2)
        self.assertEqual(labels.shape, (4,))
        self.assertEqual(centroids.shape, (2, 2))
        self.assertEqual(clusterer.predict(x).shape, (4,))

    def test_text_and_legacy_imports(self):
        vectorizer = TFIDF()
        self.assertEqual(vectorizer.compute_tf(["one two", "two three"]).shape, (2, 3))

        import my_models
        from TFIDf import TFIDF as LegacyTFIDF

        self.assertIs(my_models.linear, linear)
        self.assertIs(LegacyTFIDF, TFIDF)

    def test_neural_and_transformer_packages_import(self):
        from models.neural.cnn import layerc
        from models.neural.rnn import layer
        from models.transformers.bert import bert
        from models.transformers.gpt import gpt
        from cnn import layerc as legacy_layerc
        from rnn import layer as legacy_layer
        from bert import bert as legacy_bert
        from gpt import gpt as legacy_gpt

        self.assertTrue(all((layerc, layer, bert, gpt, neural_network_model)))
        self.assertIs(legacy_layerc, layerc)
        self.assertIs(legacy_layer, layer)
        self.assertIs(legacy_bert, bert)
        self.assertIs(legacy_gpt, gpt)


if __name__ == "__main__":
    unittest.main()
