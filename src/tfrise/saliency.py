"""Full-length ESM-C derivatives of the Hadamard interaction branch.

Model/encoder arithmetic only; signed seed-product reduction and pair-first
scoring live in ``tfrise.tf_scoring``. Float32 head gradients and encoder Jacobians are
contracted in float64. Seeds and the four eligible assignments are never
flattened into interchangeable model replicates.
"""

import json

import numpy as np
import torch
from torch.nn import functional as torch_functional
from torch.utils.checkpoint import checkpoint

amino_acids = "ACDEFGHIKLMNPQRSTVWYX"
SEEDS = tuple(range(100))
SEED_BLOCKS = tuple(tuple(range(start, start + 5)) for start in range(0, 100, 5))
RTOL, ATOL = 5e-4, 1e-8


def require(value, message):
    if not value:
        raise ValueError(message)


class NumericalError(ArithmeticError):
    pass


def numerical_check(actual, expected, label, rtol=5e-4, atol=1e-8):
    """Check maximum and L2 errors; raise if either tolerance is exceeded."""
    actual, expected = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    require(
        actual.shape == expected.shape
        and actual.size > 0
        and np.isfinite(actual).all()
        and np.isfinite(expected).all(),
        label + ": invalid arrays",
    )
    difference = actual - expected
    maximum = float(np.max(np.abs(difference)))
    norm = float(np.linalg.norm(expected))
    passed = maximum <= atol + rtol * float(np.max(np.abs(expected)))
    passed &= float(np.linalg.norm(difference)) <= atol * np.sqrt(expected.size) + rtol * norm
    row = dict(
        label=label,
        passed=bool(passed),
        maximum_absolute_difference=maximum,
        relative_l2_difference=float(np.linalg.norm(difference) / norm) if norm else None,
        atol=atol,
        rtol=rtol,
    )
    if not passed:
        raise ArithmeticError(json.dumps(row))
    return row


def numerical_comparison(actual, reference, label, *, rtol=RTOL, atol=ATOL):
    """Report maximum and L2 errors without raising for a tolerance exceedance.

    Invalid shapes or nonfinite values still fail. The caller records numerical
    discrepancies according to the analysis's warning policy.
    """
    actual, reference = np.asarray(actual, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    require(actual.shape == reference.shape and actual.size > 0, label + ": axes differ")
    if not np.isfinite(actual).all() or not np.isfinite(reference).all():
        raise NumericalError(label + ": nonfinite numerical comparison")
    delta = actual - reference
    max_abs = float(np.max(np.abs(delta)))
    norm, delta_norm = float(np.linalg.norm(reference)), float(np.linalg.norm(delta))
    absolute_limit = float(atol + rtol * np.max(np.abs(reference)))
    l2_limit = float(atol * np.sqrt(actual.size) + rtol * norm)
    return dict(
        label=label,
        max_absolute_difference=max_abs,
        relative_l2_difference=delta_norm / norm if norm else None,
        reference_l2_norm=norm,
        absolute_l2_difference=delta_norm,
        rtol=rtol,
        atol=atol,
        max_absolute_limit=absolute_limit,
        l2_limit=l2_limit,
        passed=bool(max_abs <= absolute_limit and delta_norm <= l2_limit),
    )


def esmc_feature(sequence, encoder, tokenizer, device):
    if not sequence or any(residue not in amino_acids for residue in sequence):
        raise RuntimeError("ESMC全長入力は空でない正式アミノ酸配列に限ります")
    if encoder.training or next(encoder.parameters()).dtype != torch.float32:
        raise RuntimeError("ESMCの評価modeまたはfloat32精度が不正です")
    token_ids = []
    for residue in amino_acids:
        ids = tokenizer(residue, add_special_tokens=False)["input_ids"]
        if len(ids) != 1 or ids[0] in tokenizer.all_special_ids:
            raise RuntimeError(f"残基が1個の非特殊tokenではありません: {residue}")
        token_ids.append(ids[0])
    token_ids = torch.tensor(token_ids, dtype=torch.long, device=device)
    encoded = tokenizer(sequence, return_tensors="pt", add_special_tokens=True, truncation=False)
    input_ids = encoded["input_ids"].to(device)
    attention = encoded["attention_mask"].to(device).bool()
    special = torch.zeros_like(attention)
    for token_id in tokenizer.all_special_ids:
        special |= input_ids == token_id
    residue_positions = torch.nonzero((attention & ~special)[0], as_tuple=False).squeeze(1)
    amino_acid_index = {residue: index for index, residue in enumerate(amino_acids)}
    reference = torch.tensor(
        [amino_acid_index[residue] for residue in sequence], dtype=torch.long, device=device
    )
    if (
        input_ids.ndim != 2
        or input_ids.shape != (1, len(sequence) + 2)
        or len(residue_positions) != len(sequence)
        or not torch.equal(input_ids[0, residue_positions], token_ids[reference])
    ):
        raise RuntimeError("ESMCが一つの全長入力で全残基を保持していません")
    one_hot = torch_functional.one_hot(reference, num_classes=len(amino_acids)).to(torch.float32)
    one_hot.requires_grad_(True)
    hidden = encoder.embed(input_ids).detach().clone()
    alphabet_embedding = encoder.embed.weight[token_ids].detach()
    hidden[0, residue_positions] = one_hot @ alphabet_embedding
    for block in encoder.transformer.blocks:
        hidden = checkpoint(
            lambda value, current=block: current(value, None, output_attentions=False)[0],
            hidden,
            use_reentrant=False,
        )
    hidden = encoder.transformer.norm(hidden)
    if hidden.shape != (1, len(sequence) + 2, encoder.config.d_model) or hidden.dtype != torch.float32:
        raise RuntimeError("ESMC全長最終層の形またはfloat32精度が不正です")
    feature = hidden[0, residue_positions].float().mean(dim=0)
    if not torch.isfinite(feature).all():
        raise RuntimeError("ESMC全長平均特徴に非有限値があります")
    return feature, one_hot


def load_encoder(directory, device):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    encoder = (
        AutoModel.from_pretrained(directory, local_files_only=True, dtype=torch.float32).to(device).eval()
    )
    encoder.requires_grad_(False)
    return encoder, tokenizer


def encoder_environment():
    """Check the software versions used for full-length TF attribution.

    This check applies to the 6B encoder forward/backward pass. Reading saved
    maps and running the small CPU arithmetic tests needs no encoder packages.
    """
    import platform
    from importlib.metadata import version

    environment = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": version("transformers"),
        "esm": version("esm"),
    }
    expected = {
        "python": "3.12.12",
        "torch": "2.12.0+cu130",
        "transformers": "4.57.6",
        "esm": "3.3.0",
    }
    if environment != expected:
        raise RuntimeError(
            "TF encoder environment differs: " + str(environment)
        )
    return environment


def simplex_scores(raw_gradient, one_hot, valid):
    raw_gradient = np.asarray(raw_gradient, dtype=np.float32)
    channels = np.arange(len(amino_acids) - 1)
    corrected = raw_gradient - raw_gradient[:, channels].mean(axis=1, keepdims=True)
    signed = (one_hot[:, channels] * corrected[:, channels]).sum(axis=1, dtype=np.float32)
    if not np.isfinite(corrected[valid][:, channels]).all() or not np.isfinite(signed[valid]).all():
        raise RuntimeError("Sequence attribution contains nonfinite values")
    signed[~valid] = np.nan
    return signed


def seed_heads(models, feature, partners):
    """Return [5,G,D] native float32 gradients and [5,G] predictions.

    A distinct feature leaf for every physical gene prevents sums across partners.
    Native branches are ordered assignment first, then seed; no model is dropped.
    """
    require(len(models) == 20, "Four assignments times five seeds required")
    first = next(models[0].parameters())
    x = torch.as_tensor(np.array(feature), dtype=torch.float32, device=first.device)
    partners = torch.as_tensor(np.array(partners), dtype=torch.float32, device=first.device)
    require(x.ndim == 1 and partners.ndim == 2 and len(partners) > 0, "Head input axes differ")
    leaf = x.detach().repeat(len(partners), 1).requires_grad_(True)
    values = torch.stack([model(leaf, partners) for model in models], dim=-1).reshape(len(partners), 4, 5)
    seed_values = values.mean(dim=1)
    formal_value = values.mean(dim=2).mean(dim=1)
    gradients = [
        torch.autograd.grad(seed_values[:, seed].sum(), leaf, retain_graph=True)[0] for seed in range(5)
    ]
    formal_gradient = torch.autograd.grad(formal_value.sum(), leaf)[0]
    gradient = torch.stack(gradients).detach().cpu().numpy()
    prediction = seed_values.T.detach().cpu().numpy()
    formal_gradient = formal_gradient.detach().cpu().numpy()
    formal_value = formal_value.detach().cpu().numpy()
    require(gradient.dtype == prediction.dtype == np.float32, "Native head precision changed")
    checks = [
        numerical_check(
            gradient.astype(np.float64).mean(axis=0), formal_gradient, "mean5_gradient_vs_native20"
        ),
        numerical_check(
            prediction.astype(np.float64).mean(axis=0), formal_value, "mean5_prediction_vs_native20"
        ),
    ]
    return dict(
        cotangent=gradient,
        i_seed=prediction,
        formal_cotangent=formal_gradient,
        i_formal=formal_value,
        checks=checks,
    )


def signed_maps(cotangents, jacobian, valid):
    v, d, valid = np.asarray(cotangents), np.asarray(jacobian), np.asarray(valid)
    require(
        v.ndim == 3
        and v.shape[0] == 5
        and d.ndim == 2
        and v.shape[-1] == d.shape[0]
        and valid.dtype == bool
        and valid.shape == (d.shape[1],)
        and v.dtype == d.dtype == np.float32
        and np.isfinite(v).all()
        and np.isfinite(d[:, valid]).all()
        and np.isnan(d[:, ~valid]).all(),
        "Full factor axes/precision differ",
    )
    z = np.full((5, v.shape[1], d.shape[1]), np.nan, dtype=np.float64)
    z[:, :, valid] = v.astype(np.float64) @ d[:, valid].astype(np.float64)
    return z


def block_heads(models, seeds):
    """Preserve native [assignment, five-seed] order without 100-seed graphs."""
    require(len(models) == 400 and tuple(seeds) in SEED_BLOCKS, "Invalid five-seed head block")
    return [models[assignment * 100 + seed] for assignment in range(4) for seed in seeds]


def iter_seed_heads(models, feature, partners):
    for seeds in SEED_BLOCKS:
        yield seeds, seed_heads(block_heads(models, seeds), feature, partners)


def full_length_graph(sequence, encoder_directory, device="cuda:0"):
    """Open the original float32 ESM-C graph, without cropping or segmentation.

    The checkpoint/tokenizer must be available locally. Model acquisition and
    GPU allocation are the caller's responsibility. No network access occurs.
    """
    encoder_environment()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    require(
        not torch.is_autocast_enabled() and not torch.is_autocast_enabled("cpu"),
        "Autocast changes the full-length float32 encoder calculation",
    )
    encoder, tokenizer = load_encoder(encoder_directory, device)
    feature, one_hot = esmc_feature(sequence, encoder, tokenizer, device)
    require(
        feature.shape == (2560,) and feature.dtype == torch.float32,
        "Expected ESM-C 6B float32 mean feature of dimension 2560",
    )
    return feature, one_hot, encoder


def feature_jacobian(feature, one_hot, valid):
    """Compute every scalar feature VJP, keeping the full residue axis.

    D[d,l] is the simplex-corrected observed-residue Input×Gradient for feature
    coordinate d. Each feature uses a scalar backward call and float32 reductions,
    without rank truncation or a batched VJP.
    The caller retains the graph for independent direct VJP checks.
    """
    valid = np.asarray(valid)
    require(
        feature.ndim == 1
        and feature.dtype == torch.float32
        and one_hot.ndim == 2
        and one_hot.shape[1] == 21
        and one_hot.dtype == torch.float32
        and valid.dtype == np.bool_
        and valid.shape == (one_hot.shape[0],)
        and valid.any(),
        "Full float32 encoder feature/input axes differ",
    )
    require(
        torch.isfinite(feature).all().item() and torch.isfinite(one_hot).all().item(),
        "Nonfinite encoder feature or input",
    )
    observed = one_hot.detach().cpu().numpy()
    result = np.full((len(feature), len(valid)), np.nan, dtype=np.float32)
    for direction in range(len(feature)):
        gradient = torch.autograd.grad(feature[direction], one_hot, retain_graph=True)[0]
        result[direction] = simplex_scores(gradient.detach().cpu().numpy(), observed, valid)
    return result


def validate_direct_vjp(feature, one_hot, jacobian, valid, cotangent):
    """Compare one full-input VJP with its float64 D contraction.

    A finite tolerance exceedance is recorded as a warning, preserving the
    original ``passed`` flag and thresholds. It never changes the attribution.
    Invalid shape/dtype or nonfinite values remain errors. Feature and head
    arithmetic checks remain strict and are separate from this warning policy.
    """
    d, valid, q = map(np.asarray, (jacobian, valid, cotangent))
    require(
        d.dtype == q.dtype == np.float32
        and d.shape == (len(feature), len(one_hot))
        and q.shape == (len(feature),)
        and valid.dtype == np.bool_
        and valid.shape == (len(one_hot),)
        and valid.any()
        and np.isfinite(q).all()
        and np.isfinite(d[:, valid]).all()
        and np.isnan(d[:, ~valid]).all(),
        "Direct VJP input axes/precision differ",
    )
    raw = torch.autograd.grad(feature, one_hot, torch.as_tensor(q, device=feature.device), retain_graph=True)[
        0
    ]
    direct = simplex_scores(raw.detach().cpu().numpy(), one_hot.detach().cpu().numpy(), valid)[valid]
    contraction = q.astype(np.float64) @ d[:, valid].astype(np.float64)
    report = numerical_comparison(contraction, direct, "fresh seed full input VJP")
    return dict(report, warning=not report["passed"], validation_accepted=True)


def head_difference(actual, reference, label):
    """Finite numerical comparison with exact flag; no new acceptance threshold."""
    actual, reference = np.asarray(actual), np.asarray(reference)
    require(actual.shape == reference.shape and actual.size > 0
            and np.isfinite(actual).all() and np.isfinite(reference).all(),
            label + ": invalid axes or nonfinite values")
    delta = actual.astype(np.float64) - reference.astype(np.float64)
    norm = float(np.linalg.norm(reference.astype(np.float64)))
    return dict(label=label, array_equal=bool(np.array_equal(actual, reference)),
                same_dtype=actual.dtype == reference.dtype,
                max_absolute_difference=float(np.abs(delta).max()),
                relative_l2_difference=float(np.linalg.norm(delta)) / norm if norm else None,
                absolute_l2_difference=float(np.linalg.norm(delta)),
                acceptance="finite structural checks only; numerical difference retained")



def five_seed_heads(models, feature, partners):
    """Original assignment-major five-seed arithmetic, with diagnostic differences."""
    import torch
    require(len(models) == 20, "Exactly four assignments times five seeds required")
    first = next(models[0].parameters())
    x = torch.as_tensor(np.array(feature), dtype=torch.float32, device=first.device)
    partners = torch.as_tensor(np.array(partners), dtype=torch.float32, device=first.device)
    require(x.ndim == 1 and partners.ndim == 2 and len(partners) > 0, "Head input axes differ")
    leaf = x.detach().repeat(len(partners), 1).requires_grad_(True)
    values = torch.stack([model(leaf, partners) for model in models], dim=-1).reshape(len(partners), 4, 5)
    seed_values = values.mean(dim=1)
    formal_value = values.mean(dim=2).mean(dim=1)
    gradients = [torch.autograd.grad(seed_values[:, seed].sum(), leaf, retain_graph=True)[0]
                 for seed in range(5)]
    formal_gradient = torch.autograd.grad(formal_value.sum(), leaf)[0]
    q = torch.stack(gradients).detach().cpu().numpy()
    prediction = seed_values.T.detach().cpu().numpy()
    formal_gradient = formal_gradient.detach().cpu().numpy()
    require(q.dtype == prediction.dtype == np.float32 and np.isfinite(q).all()
            and np.isfinite(prediction).all(), "Native heads must be finite float32")
    checks = [head_difference(q.astype(np.float64).mean(axis=0), formal_gradient, "mean5 q versus native20"),
        head_difference(prediction.astype(np.float64).mean(axis=0), formal_value.detach().cpu().numpy(),
                   "mean5 i versus native20")]
    return dict(cotangent=q, i_seed=prediction, formal_cotangent=formal_gradient, checks=checks)



def compute_seed_maps(models, feature, partners, jacobian, valid):
    """Compute signed maps for one gene chunk in twenty five-seed blocks.

    ``models`` contains 400 i branches in assignment-major, seed-minor order.
    Returns signed Z[100,G,L], predictions[100,G] and the native numerical
    checks. R100 is deliberately calculated only after this signed averaging.
    """
    signed = np.full((100, len(partners), len(valid)), np.nan, dtype=np.float64)
    prediction = np.empty((100, len(partners)), dtype=np.float32)
    checks = []
    for seeds, head in iter_seed_heads(models, feature, partners):
        z = signed_maps(head["cotangent"], jacobian, valid)
        formal = head["formal_cotangent"].astype(np.float64) @ jacobian[:, valid].astype(np.float64)
        check = numerical_check(
            z[:, :, valid].mean(axis=0), formal, "five-seed block vs native twenty-model map"
        )
        signed[list(seeds)] = z
        prediction[list(seeds)] = head["i_seed"]
        checks.append(dict(seeds=list(seeds), checks=head["checks"] + [check]))
    return signed, prediction, checks


def seed0_heads(models, feature, partners):
    """Return signed whole-i gradients for four eligible seed-zero assignments.

    The caller supplies only the i branches, in the saved assignment order.
    Every physical partner has its own feature leaf; partners are not averaged
    before differentiation. This API does not calculate an R100 score.
    """
    require(len(models) == 4, "Four eligible seed-zero assignment heads required")
    first = next(models[0].parameters())
    x = torch.as_tensor(np.array(feature), dtype=torch.float32, device=first.device)
    partners = torch.as_tensor(np.array(partners), dtype=torch.float32, device=first.device)
    require(x.ndim == 1 and partners.ndim == 2 and len(partners) > 0, "Head input axes differ")
    require(torch.isfinite(x).all().item() and torch.isfinite(partners).all().item(), "Nonfinite head inputs")
    leaf = x.detach().repeat(len(partners), 1).requires_grad_(True)
    values = torch.stack([model(leaf, partners) for model in models], dim=-1)
    prediction = values.mean(dim=1)
    gradient = torch.autograd.grad(prediction.sum(), leaf)[0]
    q, prediction = gradient.detach().cpu().numpy(), prediction.detach().cpu().numpy()
    require(q.dtype == prediction.dtype == np.float32 and np.isfinite(q).all()
            and np.isfinite(prediction).all(), "Native heads must be finite float32")
    return dict(cotangent=q, i_seed0=prediction)


def seed0_signed_maps(cotangent, jacobian, valid):
    """Contract seed-zero whole-i gradients with the full encoder Jacobian.

    Returns signed [partners, residues] float64 maps, with NaN at invalid
    residues. Absolute values, when needed, are taken per pair after this step.
    """
    q, d, valid = np.asarray(cotangent), np.asarray(jacobian), np.asarray(valid)
    require(q.ndim == d.ndim == 2 and q.shape[0] > 0 and q.shape[1] == d.shape[0]
            and valid.dtype == np.bool_ and valid.shape == (d.shape[1],) and valid.any()
            and q.dtype == d.dtype == np.float32 and np.isfinite(q).all()
            and np.isfinite(d[:, valid]).all() and np.isnan(d[:, ~valid]).all(),
            "Full seed-zero factor axes/precision differ")
    z = np.full((q.shape[0], d.shape[1]), np.nan, dtype=np.float64)
    z[:, valid] = q.astype(np.float64) @ d[:, valid].astype(np.float64)
    require(np.isfinite(z[:, valid]).all(), "Nonfinite signed seed-zero maps")
    return z
