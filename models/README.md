# Model collection

Model implementations are grouped by learning task and architecture. The original
explanations in the repository README and the CNN/RNN READMEs are retained.

| Folder | Contents |
|---|---|
| [`supervised/`](supervised/README.md) | Linear and classification/regression models trained with labels |
| [`unsupervised/`](unsupervised/README.md) | Models that learn structure without labels |
| [`neural/`](neural/README.md) | Feedforward, convolutional, and recurrent neural networks |
| [`transformers/`](transformers/README.md) | BERT-style encoder and GPT-style decoder models |
| [`text/`](text/README.md) | Text feature extraction such as TF-IDF |

The model classes previously collected in `my_models.py` now have individual
modules. That file remains as a compatibility import surface for older examples.
