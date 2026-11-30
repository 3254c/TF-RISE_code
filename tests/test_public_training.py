"""CPU fixture for model initialization, training, gradients and predictions."""

import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]


CORE_SCRIPT = r"""
import importlib
from pathlib import Path
import sys
root, output, namespace = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, str(root / 'src'))
import numpy as np
import torch
torch.set_num_threads(24)
modules = importlib.import_module(namespace + '.modules')
exp_module = importlib.import_module(namespace + '.exp')
prediction = importlib.import_module(namespace + '.prediction')
dataset = importlib.import_module(namespace + '.dataset')
results = {}
for seed in (0, 7, 99):
    torch.manual_seed(seed)
    results['initial_' + str(seed)] = exp_module.state_cpu(modules.TFRISE(3, 4, 5))
generator = torch.Generator().manual_seed(123)
tf = torch.randn(11, 3, generator=generator)
gene = torch.randn(15, 4, generator=generator)
y = torch.randn(11, 15, generator=generator)
torch.manual_seed(17)
model = modules.TFRISE(3, 4, 5)
x, z = tf[:5].clone().requires_grad_(), gene[:7].clone().requires_grad_()
value = model.forward_block(x, z)
results['forward_block'] = value.detach()
results['input_gradients'] = torch.autograd.grad(value.square().sum(), (x, z))
results['paired_forward'] = model(tf[:5], gene[:5]).detach()
experiment = exp_module.TFRISEExperiment(
    model, tf[:5], gene[:7], y[:5, :7], tf[5:8], gene[7:12],
    y[:5, 7:12], y[5:8, :7], y[5:8, 7:12], seed=17,
    learning_rate=1e-5, max_epochs=2, patience=2,
    tf_batch_size=2, gene_batch_size=3, block_size=2,
)
results['B'], results['A'] = experiment.B, experiment.A
exp_module.optimize_tfrise(experiment)
results['trained'] = exp_module.state_cpu(model)
results['history'], results['best_epochs'] = experiment.history, experiment.best_epochs
loaded = modules.make_model(results['trained'], 'cpu')
with torch.no_grad():
    results['prediction'] = prediction.calculate_y_hat(loaded, tf, gene, 2)
    results['fixed_prediction'] = prediction.calculate_y_hat(
        loaded, tf[:5], gene[:7], 2, experiment.B, experiment.A)
results['metrics'] = prediction.calculate_metrics(y.numpy(), results['prediction'][2].numpy())
results['assignments'] = [dataset.assignment_groups(a, 4) for a in range(12)]
torch.save(results, output)
"""


def assert_bitwise_equal(expected, actual):
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor)
        assert expected.dtype == actual.dtype and expected.shape == actual.shape
        assert_bitwise_equal(expected.detach().cpu().numpy(), actual.detach().cpu().numpy())
    elif isinstance(expected, np.ndarray):
        assert isinstance(actual, np.ndarray)
        assert expected.dtype == actual.dtype and expected.shape == actual.shape
        assert np.array_equal(np.ascontiguousarray(expected).view(np.uint8),
                              np.ascontiguousarray(actual).view(np.uint8))
    elif isinstance(expected, dict):
        assert isinstance(actual, dict) and set(expected) == set(actual)
        for name in expected:
            assert_bitwise_equal(expected[name], actual[name])
    elif isinstance(expected, (list, tuple)):
        assert type(expected) is type(actual) and len(expected) == len(actual)
        for left, right in zip(expected, actual):
            assert_bitwise_equal(left, right)
    elif isinstance(expected, float):
        assert isinstance(actual, float)
        if np.isnan(expected):
            assert np.isnan(actual)
        else:
            assert struct.pack('d', expected) == struct.pack('d', actual)
    else:
        assert expected == actual


def run_isolated(script, root, output, *arguments):
    subprocess.run(
        [sys.executable, '-B', '-c', script, str(root), str(output), *map(str, arguments)],
        check=True, cwd=output.parent,
        env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': '', 'PYTHONDONTWRITEBYTECODE': '1'},
        timeout=180,
    )
    return torch.load(output, map_location='cpu', weights_only=False)


def golden_reference():
    fixture = Path(__file__).with_name('fixtures') / 'training_reference.npz'
    with np.load(fixture, allow_pickle=False) as archive:
        structure = json.loads(str(archive['_structure']))

        def decode(value):
            if not isinstance(value, dict):
                return value
            kind = value['kind']
            if kind in ('tensor', 'array'):
                array = archive[value['key']].copy()
                return torch.from_numpy(array) if kind == 'tensor' else array
            if kind == 'dict':
                return {key: decode(item) for key, item in value['items'].items()}
            if kind in ('tuple', 'list'):
                values = [decode(item) for item in value['items']]
                return tuple(values) if kind == 'tuple' else values
            return float('nan')

        return decode(structure)


def test_public_model_training_gradients_and_prediction_match_original_fixture(tmp_path):
    observed = run_isolated(CORE_SCRIPT, ROOT, tmp_path / 'public.pt', 'tfrise')
    expected = golden_reference()
    expected = {key: value for key, value in expected.items() if not key.startswith('assembly_')}
    assert_bitwise_equal(expected, observed)
