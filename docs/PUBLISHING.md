# Publishing TorchRiver to PyPI

TorchRiver should be distributed to users through PyPI. Colab notebooks and examples should install it with `pip install torchriver` only.

## 1. Final metadata check

Before publishing, check these fields in your source repository:

- `pyproject.toml` -> `name`, `version`, `authors`, `description`, `keywords`, classifiers.
- `torchriver/__init__.py` -> `__version__`; keep it equal to `pyproject.toml`.
- `README.md` -> this is what PyPI shows as the project description.
- `notebooks/` -> every notebook should start with `%pip install -q torchriver`.

Package name:

```toml
name = "torchriver"
version = "0.1.1"
```

If version `0.1.1` is already uploaded to PyPI, bump to `0.1.2` or later before publishing.

## 2. Build the distribution files

```bash
python -m pip install -U build twine
rm -rf dist build *.egg-info
python -m build
python -m twine check dist/*
```

## 3. Upload to TestPyPI first

```bash
python -m twine upload --repository testpypi dist/*
```

Then test installation:

```bash
python -m pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple torchriver
python -c "import torchriver; print(torchriver.__version__)"
```

## 4. Upload to PyPI

Create a PyPI API token. When `twine` asks for username, use:

```text
__token__
```

Use the API token as the password:

```bash
python -m twine upload dist/*
```

After upload, users install TorchRiver with:

```bash
pip install torchriver
```

In Colab:

```python
%pip install -q torchriver
```

## Important notes

- PyPI does not allow re-uploading the exact same version. Bump the version for every new upload.
- Do not commit Kaggle credentials, PyPI tokens, `.pypirc`, `.env`, or model artifacts with secrets.
- Keep notebooks, examples, and docs synced with the PyPI installation path.
