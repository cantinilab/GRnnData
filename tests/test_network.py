"""Offline checks for directed networks and AnnData interoperability."""

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy.sparse import csr_matrix

from grnndata import GRNAnnData, from_adata_and_longform, from_embeddings, read_h5ad


@pytest.mark.parametrize("sparse", [False, True])
def test_gene_permutation_and_roundtrip(sparse, tmp_path):
    """Reordering every gene must permute both network axes, even at full size."""
    matrix = np.array([[0, 2, 0], [0, 0, -1], [0, 0, 0]])
    grn = GRNAnnData(
        np.ones((2, 3)),
        var=pd.DataFrame(index=["A", "B", "C"]),
        grn=csr_matrix(matrix) if sparse else matrix,
    )
    reordered = grn[:, ["B", "C", "A"]]
    assert reordered.grn.loc["A", "B"] == 2
    assert reordered.grn.loc["B", "C"] == -1
    assert reordered.targets.loc["B", "C"] == -1
    assert reordered.regulators.loc["B", "A"] == 2
    sub = reordered.get("B")
    assert sub.targets.loc["B", "C"] == -1
    assert sub.regulators.loc["B", "A"] == 2
    path = tmp_path / "network.h5ad"
    reordered.write_h5ad(path)
    pd.testing.assert_frame_equal(read_h5ad(path).grn, reordered.grn)
    reordered.varp["GRN"][0, 1] = 4
    assert grn.grn.loc["B", "C"] == -1


def test_signed_weighted_edges():
    """An unknown target must not create a new gene or a reverse edge."""
    adata = AnnData(np.ones((2, 2)), var=pd.DataFrame(index=["A", "B"]))
    links = pd.DataFrame(
        {"regulator": ["A", "A"], "target": ["B", "C"], "weight": [-0.8, 2.0]}
    )
    grn = from_adata_and_longform(adata, links, has_weight=True)
    assert grn.extract_links().to_dict("records") == [
        {"regulators": "A", "targets": "B", "weight": -0.8}
    ]


def test_plot_preserves_direction(monkeypatch):
    """NetworkX and the matrix must agree on the source of each arrow."""
    monkeypatch.setattr("matplotlib.pyplot.show", lambda: None)
    var = pd.DataFrame({"symbol": ["A", "B"]}, index=["a", "b"])
    network = GRNAnnData(np.ones((2, 2)), var=var, grn=np.array([[0, 1], [0, 0]]))
    graph = network.plot_subgraph("A", interactive=False)
    assert set(graph.edges) == {("A", "B")}


def test_embedding_threshold():
    """A cosine of 0.6 is kept at 0.5 and removed at 0.7."""
    adata = AnnData(np.ones((2, 2)))
    adata.varm["emb"] = np.array([[1, 0], [0.6, 0.8]])
    assert from_embeddings(adata, threshold=0.5).grn.iloc[0, 1] == pytest.approx(0.6)
    np.testing.assert_allclose(from_embeddings(adata, threshold=0.7).grn, np.eye(2))
