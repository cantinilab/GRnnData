# GRnnData

[![codecov](https://codecov.io/gh/cantinilab/GRnnData/branch/main/graph/badge.svg?token=GRnnData_token_here)](https://codecov.io/gh/cantinilab/GRnnData)
[![CI](https://github.com/cantinilab/GRnnData/actions/workflows/main.yml/badge.svg)](https://github.com/cantinilab/GRnnData/actions/workflows/main.yml)
[![PyPI version](https://badge.fury.io/py/GRnnData.svg)](https://badge.fury.io/py/benGRN)
[![Downloads](https://pepy.tech/badge/GRnnData)](https://pepy.tech/project/GRnnData)
[![Downloads](https://pepy.tech/badge/GRnnData/month)](https://pepy.tech/project/GRnnData)
[![Downloads](https://pepy.tech/badge/GRnnData/week)](https://pepy.tech/project/GRnnData)
[![GitHub issues](https://img.shields.io/github/issues/cantinilab/GRnnData)](https://img.shields.io/github/issues/cantinilab/GRnnData)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![DOI](https://zenodo.org/badge/731236048.svg)](https://doi.org/10.5281/zenodo.10573141)

<img src="docs/grnndata.png" width="300"/>

GRnnData works similarly to anndata. The goal was to use the .varm/.varp of
anndata to store the GRN data associated with a dataset and have a formal way to
work with GRNs.

GRnnData is a subclass of anndata.AnnData, it enforces only that a .varp exists
for the anndata

GRnnData also contains multiple helper functions to work with GRNs in scRNAseq
like compute_connectivities, get_centrality, compute_cluster, enrichment,
metrics, etc. but also accessing the grn with .grn, .targets, .regulators,...

The package has been designed together with the
[scPRINT paper](https://doi.org/10.1101/2024.07.29.605556) and
[model](https://github.com/cantinilab/scPRINT), and the GRN benchmarking tool
[BenGRN](https://github.com/jkobject/BenGRN)

## Install it from PyPI

```bash
uv add grnndata
```

Python 3.10–3.15 is supported. On Python 3.15, if h5py builds from
source, install HDF5 headers and pkg-config first (Ubuntu
`sudo apt install libhdf5-dev pkg-config`, macOS `brew install hdf5 pkgconf`).

Use `uv add "grnndata[interactive]"` for interactive graphs with d3graph,
or pass `interactive=False` for a static plot. Version 1.4.0 preserves
network alignment when reordering genes and uses the requested cosine
threshold in `from_embeddings`. For an edge A → B, plots and the full
network now agree with `get()`: `targets.loc["A", "B"]` and
`regulators.loc["B", "A"]` both return the edge weight. Earlier full-network
accessors and plots reversed these directions.

### Install it locally and run the notebooks:

```bash
git clone https://github.com/cantinilab/GRnnData.git
uv add --editable GRnnData
```

## Usage

```py
import numpy as np
from grnndata import GRNAnnData, read_h5ad, utils

grn = GRNAnnData(np.ones((4, 2)), grn=np.array([[0, 1], [0, 0]]))
grn.var_names = ["A", "B"]
print(grn.get("A").targets)
utils.compute_connectivities(grn)
grn.write_h5ad("grn.h5ad")
loaded = read_h5ad("grn.h5ad")
```

GRnnData works similarly to anndata. Learn more about usages in the
documentation and its notebooks in the
[docs](https://cantinilab.github.io/GRnnData/).

usage examples can be seen in the example notebooks of:

- [scPRINT](https://www.jkobject.com/scPRINT/notebooks/cancer_usecase/)
- [BenGRN](https://www.jkobject.com/benGRN/notebooks/bench_omni_genie3/)

### How do I do if I generate a GRN per cell type?

In this context, we recommend creating a grnndata per cell type. This will allow
you to store the GRN data in the .varm of the grnndata and have a formal way to
work with GRNs.

### How do I do if I generate a GRN per cell?

In this context, we recommend trying to merge them across a similar group of
cells in some way and storing uncertainty or variance in the GRN and then
creating a grnndata across this group of cells

## Development

Read the [CONTRIBUTING.md](CONTRIBUTING.md) file.

Awesome gene regulatory network enhanced anndata created by @jkobject and
@r-trimbour
