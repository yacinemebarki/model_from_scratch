# Automated tests

Run the lightweight model and import-compatibility checks from the repository
root:

```sh
python -m unittest discover -s tests
```

These tests use NumPy and avoid running the interactive demonstration in
`examples/model_comparison_demo.py`.
