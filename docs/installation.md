# Installation

## Prerequisites

- Python ≥ 3.8 (tested on 3.8 and 3.12).
- For the examples: at least one supported dataset (KITTI/SemanticKITTI, Apollo-SouthBay, MulRan or Newer College, see [Data](data.md)) and one descriptor (OverlapTransformer, Scan Context or InLiER, see [Descriptors](descriptors.md)). You can also bring your own of either.

## Clone

```bash
git clone https://github.com/LTU-RAI/opt-key.git
cd opt-key
```

## Environment

A virtual environment is recommended but not required. Use any manager you prefer.

With conda:

```bash
conda create -n opt-key python=3.12
conda activate opt-key
```

With venv:

```bash
python3 -m venv .venv
. .venv/bin/activate
```

## Install

```bash
pip install -e .
```

This installs the `optkey` package with numpy, scipy and tqdm. Only `optkey/` is packaged: `examples/` and the dataset and descriptor handlers in `optkey_utils/` run from the git checkout.

The examples also need `pyyaml` and `matplotlib`, plus whatever your dataset and descriptor handlers import:

```bash
pip install pyyaml matplotlib
```

Each descriptor has its own setup, in [Descriptors](descriptors.md).

## Check the install

```bash
python3 -c "import optkey; print(optkey.__version__)"
# 1.0.1
```
