Archeo is available on [PyPI](https://pypi.org/project/archeo/) and supports Python 3.12+.

## Recommended: install from PyPI

=== "pip"

    ```bash
    python -m pip install archeo
    ```

=== "uv"

    ```bash
    uv add archeo
    ```

## Optional: install from source

If you want the latest development version:

=== "pip"

    ```bash
    python -m pip install 'git+https://github.com/wyhwong/archeo@main'
    ```

=== "uv"

    ```bash
    uv add 'git+https://github.com/wyhwong/archeo@main'
    ```

If you are developing locally, install in editable mode:

```bash
git clone https://github.com/wyhwong/archeo.git
cd archeo/src
python -m pip install -e .
```

To build this documentation site locally (powered by [Zensical](https://zensical.org/)):

```bash
cd archeo/src
uv sync --group docs
uv run jupyter nbconvert --to markdown docs/notebooks/*.ipynb
uv run zensical serve
```

## Verify the installation

Run a quick import and version check:

```bash
python - <<'PY'
import archeo
print(archeo.__version__)
PY
```

You can also inspect the CLI:

```bash
python -m archeo --help
```

## Core dependencies

Archeo depends heavily on:

- [pandas](https://pypi.org/project/pandas/) for sample manipulation and IO.
- [pydantic](https://pypi.org/project/pydantic/) for typed data models and validation.
- [surfinbh](https://pypi.org/project/surfinbh/) for remnant-property surrogate fits.

Most users do not need to install these manually; they are pulled in automatically.

## Troubleshooting

- If `python -m archeo` is not found, verify you installed into the same environment you are currently using.
- If Parquet writing fails, install `pyarrow`:

  ```bash
  python -m pip install pyarrow
  ```

- First-time simulation may be slower because surrogate models may need to be downloaded and cached.
