"""Train and predict a fixed TF/gene split.

Callers supply inputs, paths and runtime settings. Prediction does not read
the response matrix.
"""

import hashlib
import json
import numpy as np
import torch

from .modules import TFRISE, make_model
from .exp import TFRISEExperiment, optimize_tfrise, state_cpu
from .checkpoint import architecture
from .prediction import calculate_y_hat

SCOPES = ('test_tf_test_gene', 'test_tf_train_gene', 'train_tf_test_gene', 'train_tf_train_gene')
ARRAY_NAMES = ('train_y', 'b_validation_y', 'a_validation_y', 'i_validation_y')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def state_sha256(state):
    """Stable state hash independent of torch.save archive metadata."""
    digest = hashlib.sha256()
    for key in sorted(state):
        value = state[key].detach().cpu().numpy()
        digest.update(key.encode() + b"\0")
        digest.update(str(value.dtype).encode() + b"\0")
        digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode() + b"\0")
        digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def fit_split(inputs, split, condition, parameters, seed=0, device='cuda:0'):
    features, arrays = inputs.condition_features(split, condition), inputs.arrays(split)
    tf = torch.from_numpy(features['tf']).to(device)
    gene = torch.from_numpy(features['tss']).to(device)
    tensor = [torch.from_numpy(arrays[k]).to(device) for k in ARRAY_NAMES]
    torch.manual_seed(seed)
    model = TFRISE(tf.shape[1], gene.shape[1], parameters['hidden_dim'])
    require(state_sha256(model.state_dict()) == inputs.initial_state_sha256, 'Seed-zero initialization differs')
    model = model.to(device)
    experiment = TFRISEExperiment(model, tf[split['train_tf']], gene[split['train_gene']], tensor[0],
        tf[split['validation_tf']], gene[split['validation_gene']], *tensor[1:], seed=seed,
        **{k: v for k, v in parameters.items() if k != 'hidden_dim'})
    for key in ('B', 'A'):
        require(np.array_equal(getattr(experiment, key).cpu().numpy(), arrays[key]),
                'Fixed training target reduction differs: ' + key)
    optimize_tfrise(experiment)
    return dict(architecture=architecture, trained_from_scratch=True,
        initial_state_sha256=inputs.initial_state_sha256, model_state_dict=state_cpu(model), split=split,
        tf_donors=features['tf_donors'], gene_donors=features['gene_donors'],
        B=experiment.B.cpu(), A=experiment.A.cpu(), history=experiment.history, best_epochs=experiment.best_epochs)


def rectangles(saved):
    split = saved['split']
    return (
        (SCOPES[0], split['test_tf'], split['test_gene'], None, None),
        (SCOPES[1], split['test_tf'], split['train_gene'], saved['B'], None),
        (SCOPES[2], split['train_tf'], split['test_gene'], None, saved['A']),
        (SCOPES[3], split['train_tf'], split['train_gene'], saved['B'], saved['A']),
    )


def predict_split(saved, inputs, block_size, device='cuda:0'):
    model = make_model(saved['model_state_dict'], device)
    td, gd = saved['tf_donors'], saved['gene_donors']
    result = {}
    with torch.inference_mode():
        for scope, ts, gs, known_b, known_a in rectangles(saved):
            tf = torch.from_numpy(inputs.tf_features[td[ts]]).to(device)
            gene = torch.from_numpy(inputs.tss_features[gd[gs]]).to(device)
            b, a, total = calculate_y_hat(model, tf, gene, block_size, B=known_b, A=known_a)
            for key, values in (('b', b), ('a', a), ('total', total)):
                result[scope + '__' + key] = values.cpu().numpy()
    return result
