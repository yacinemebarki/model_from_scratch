# BERT-style model

This folder contains the BERT-style encoder implementation and its individual
components:

- `bertc.py`: model and masked-token training/prediction.
- `encoder.py`: encoder block.
- `multi_self_attention.py`: multi-head self-attention.
- `fnn.py`: feedforward network.
- `mln.py`: masking utilities.

Import the model with `from models.transformers.bert import bert`.
