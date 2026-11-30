"""Portable saliency checks using archived expectations and analytic derivatives.

Only the installed/public tfrise package is imported. The archived synthetic
fixture predates this refactor; no encoder checkpoint or research run is needed.
"""

import ast
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import tfrise
from tfrise import saliency, tf_scoring
from tfrise.dna_saliency.heads import seed_tss_heads
from tfrise.dna_saliency.numerics import r_maps
from tfrise.modules import InteractionDecoder


@pytest.fixture
def archived():
    path = Path(__file__).with_name("fixtures") / "tf_seed100_reference.npz"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "fdfdae50ee5381764b9825a8d498e4cbf8fe31fe7dc3c7177baaac09dff884f0")
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key] for key in saved.files}


@pytest.fixture(autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def exact(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    np.testing.assert_array_equal(np.ascontiguousarray(actual).view(np.uint8),
                                  np.ascontiguousarray(expected).view(np.uint8))


def test_r100_negative_zero_and_invalid_positions_match_archived_maps(archived):
    maps = tf_scoring.score_maps(archived["Z"], archived["valid"])
    for score in tf_scoring.SCORES:
        exact(maps[score], archived["map_" + score])
    assert maps["diagnostics"] == json.loads(str(archived["map_diagnostics"]))
    canonical = tf_scoring.r100_score_maps(archived["Z"], archived["valid"])
    exact(canonical["R100"], archived["map_R100"])
    assert np.any(canonical["R100"][:, archived["valid"]] < 0)
    assert np.any(canonical["R100"][:, archived["valid"]] == 0)
    assert canonical["diagnostics"]["seed_pair_count"] == 4950


def test_pair_first_summary_and_physical_order_match_archived_result(archived):
    chunks = [(np.asarray(genes), archived["Z"][:, genes]) for genes in ([6, 0, 3], [1, 5, 2, 4])]
    result = tf_scoring.summarize(chunks, archived["labels"], archived["valid"], np.arange(7))
    for name, values in result["arrays"].items():
        exact(values, archived["summary_" + name])
    assert result["metrics"] == json.loads(str(archived["summary_metrics"]))
    assert result["metrics"]["pair_first_auroc_R100"] != result["metrics"]["map_first_auroc_R100"]


def test_native_tf_heads_and_jacobian_match_archived_cpu_values(archived):
    torch.manual_seed(731)
    models = [InteractionDecoder(4, 3, 5).eval().requires_grad_(False) for _ in range(20)]
    result = saliency.seed_heads(models, archived["feature"], archived["partners"])
    leaf = torch.tensor(archived["feature"]).repeat(len(archived["partners"]), 1).requires_grad_()
    partners = torch.tensor(archived["partners"])
    for seed in range(5):
        outputs = [models[assignment * 5 + seed](leaf, partners) for assignment in range(4)]
        expected = torch.stack(outputs, dim=-1).mean(dim=-1)
        gradient, = torch.autograd.grad(expected.sum(), leaf)
        np.testing.assert_allclose(result["i_seed"][seed], expected.detach().numpy(), atol=1e-7)
        np.testing.assert_allclose(result["cotangent"][seed], gradient.numpy(), atol=1e-7)
    maps = saliency.signed_maps(result["cotangent"], archived["D"], archived["valid"])
    np.testing.assert_allclose(maps[:,:,archived["valid"]], result["cotangent"].astype(np.float64)
                               @ archived["D"][:,archived["valid"]].astype(np.float64))
    one_hot = torch.as_tensor(archived["one_hot"].copy()).requires_grad_(True)
    feature = (one_hot @ torch.as_tensor(archived["graph_matrix"])).sin().mean(dim=0)
    jacobian = saliency.feature_jacobian(feature, one_hot, archived["valid"])
    exact(jacobian, archived["jacobian"])
    report = saliency.validate_direct_vjp(feature, one_hot, jacobian, archived["valid"], archived["feature"])
    expected = json.loads(str(archived["vjp_report"]))
    assert {key: report[key] for key in expected} == expected


class BilinearHead(torch.nn.Module):
    """An analytic i branch: (3/6/12*x0 - 6/12/24*x1) * (y0-2*y1+y2/2)."""

    def __init__(self, first):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([first, -2 * first], dtype=torch.float32),
                                         requires_grad=False)

    def forward(self, tf, gene):
        return (tf * self.weight).sum(dim=1) * (gene[:, 0] - 2 * gene[:, 1] + gene[:, 2] / 2)


def test_seed_zero_tf_four_head_derivative_matches_analytic_result():
    models = [BilinearHead(value) for value in (3, 6, 12, 7)]
    feature = np.array([2, 3], np.float32)
    partners = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 2]], np.float32)
    result = saliency.seed0_heads(models, feature, partners)
    exact(result["cotangent"], np.array([[7, -14], [-14, 28], [7, -14]], np.float32))
    exact(result["i_seed0"], np.array([-28, 56, -28], np.float32))
    valid = np.array([True, False, True])
    jacobian = np.array([[1, np.nan, -2], [0, np.nan, 1]], np.float32)
    exact(saliency.seed0_signed_maps(result["cotangent"], jacobian, valid),
          np.array([[7, np.nan, -28], [-14, np.nan, 56], [7, np.nan, -28]], np.float64))


def test_seed_zero_dna_four_head_derivative_matches_analytic_result():
    models = [BilinearHead(value) for value in (3, 6, 12, 7)]
    partners = np.array([[2, 3], [-1, 1], [0, 0]], np.float32)
    feature = np.array([1, 2, 0], np.float32)
    cotangent, prediction = seed_tss_heads(models, partners, feature)
    exact(cotangent, np.array([[-28, 56, -14], [-21, 42, -10.5], [0, 0, 0]], np.float32))
    exact(prediction, np.array([84, 63, 0], np.float32))


def test_dna_r100_matches_pre_refactor_uint64_fixture():
    z = np.random.default_rng(17).normal(size=(100, 9))
    z[:, 0] = np.tile([1.0, -1.0], 50)
    z[:, 1] = 0
    z[:, 2] = np.tile([1e8, 1.0, -1e8, -1.0], 25)
    ordinary, scores, error = r_maps(z)
    # Recorded by the pre-refactor DNA implementation, not generated by this test.
    expected_ordinary = np.array([0, 0, 0, 4580473904717737661, 4589302981615641718,
        4586305323971810591, 4593226624112532512, 4595807956859573827, 4575181116914826348], np.uint64)
    expected_scores = np.array([13800348494517682011, 0, 14035177485723741505, 13799320958094077211,
        13796538042243732878, 13800373507290685039, 4572349404948894853,
        4582802860024781793, 13800298476998217091], np.uint64)
    exact(ordinary.view(np.uint64), expected_ordinary)
    exact(scores.view(np.uint64), expected_scores)
    assert error == 3.122502256758253e-17


def test_public_package_has_no_research_repository_imports():
    package = Path(tfrise.__file__).parent
    forbidden = []
    for path in package.rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names.append(node.module)
            forbidden.extend((str(path.relative_to(package)), node.lineno, name) for name in names
                             if name.split(".")[0] in ("experiment", "src"))
    assert not forbidden, forbidden
