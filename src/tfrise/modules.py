"""TF-RISE with a Hadamard interaction branch.

Branches are initialized in b, a, i order. The interaction branch uses a
single combined projection so its weights share the checkpoint layout.
"""

import torch
import torch.nn as nn


class LinearGELU(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(LinearGELU, self).__init__()
        self.f = nn.Sequential(nn.Linear(input_dim, output_dim), nn.LayerNorm(output_dim), nn.GELU())

    def forward(self, x):
        h = self.f(x)
        return h


class Decoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(Decoder, self).__init__()
        self.x2h = LinearGELU(input_dim, hidden_dim)
        self.h2y = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        h = self.x2h(x)
        output = self.h2y(h)
        return output.squeeze(-1)


class InteractionDecoder(nn.Module):
    """Multiply projected TF and TSS features to predict their interaction."""

    def __init__(self, tf_dim, tss_dim, hidden_dim):
        super(InteractionDecoder, self).__init__()
        self.x2h = LinearGELU(tf_dim + tss_dim, hidden_dim)
        self.h2y = nn.Linear(hidden_dim, 1)

    def forward(self, tf, tss):
        """Predict corresponding pairs: [pairs, tf_dim] and [pairs, tss_dim]."""
        linear = self.x2h.f[0]
        tf_weight = linear.weight[:, : tf.shape[-1]]
        tss_weight = linear.weight[:, tf.shape[-1] :]
        h = (tf @ tf_weight.transpose(0, 1)) * (tss @ tss_weight.transpose(0, 1)) + linear.bias
        h = self.x2h.f[1](h)
        h = self.x2h.f[2](h)
        return self.h2y(h).squeeze(-1)

    def forward_block(self, tf, tss):
        """Predict all combinations, returning a [n_tf, n_gene] matrix."""
        linear = self.x2h.f[0]
        tf_weight = linear.weight[:, : tf.shape[-1]]
        tss_weight = linear.weight[:, tf.shape[-1] :]
        h = (
            (tf @ tf_weight.transpose(0, 1))[:, None, :]
            * (tss @ tss_weight.transpose(0, 1))[None, :, :]
            + linear.bias[None, None, :]
        )
        h = self.x2h.f[1](h)
        h = self.x2h.f[2](h)
        return self.h2y(h).squeeze(-1)


class TFRISE(nn.Module):
    """Three additive branches; i multiplies projected TF and TSS features."""

    def __init__(self, tf_dim, tss_dim, hidden_dim):
        super(TFRISE, self).__init__()
        self.dec_tss2b = Decoder(tss_dim, hidden_dim)
        self.dec_tf2a = Decoder(tf_dim, hidden_dim)
        self.dec_tf_tss2i = InteractionDecoder(tf_dim, tss_dim, hidden_dim)

    def forward(self, tf, tss):
        """Return b + a + i for corresponding TF–gene pairs."""
        b = self.dec_tss2b(tss)
        a = self.dec_tf2a(tf)
        i = self.dec_tf_tss2i(tf, tss)
        y_hat = b + a + i
        return y_hat

    def forward_block(self, tf, tss):
        """Return b + a + i for every TF–gene combination in the input block."""
        b = self.dec_tss2b(tss)
        a = self.dec_tf2a(tf)
        i = self.dec_tf_tss2i.forward_block(tf, tss)
        y_hat = b[None, :] + a[:, None] + i
        return y_hat

    def b_mode(self):
        for parameter in self.parameters():
            parameter.requires_grad_(False)
            parameter.grad = None
        branch = self.dec_tss2b
        parameters = list(branch.parameters())
        for parameter in parameters:
            parameter.requires_grad_(True)
        return parameters

    def a_mode(self):
        for parameter in self.parameters():
            parameter.requires_grad_(False)
            parameter.grad = None
        branch = self.dec_tf2a
        parameters = list(branch.parameters())
        with torch.no_grad():
            branch.h2y.weight.zero_()
            branch.h2y.bias.zero_()
        for parameter in parameters:
            parameter.requires_grad_(True)
        return parameters

    def i_mode(self):
        for parameter in self.parameters():
            parameter.requires_grad_(False)
            parameter.grad = None
        branch = self.dec_tf_tss2i
        parameters = list(branch.parameters())
        with torch.no_grad():
            branch.h2y.weight.zero_()
            branch.h2y.bias.zero_()
        for parameter in parameters:
            parameter.requires_grad_(True)
        return parameters


HadamardTFRISE = TFRISE


def make_model(state, device):
    """Load existing state_dict keys without changing constructor or dtype order."""
    tf_dim = state["dec_tf2a.x2h.f.0.weight"].shape[1]
    tss_dim = state["dec_tss2b.x2h.f.0.weight"].shape[1]
    hidden_dim = state["dec_tss2b.x2h.f.0.weight"].shape[0]
    model = TFRISE(tf_dim, tss_dim, hidden_dim)
    model.load_state_dict(state, strict=True)
    model = model.to(device=device, dtype=torch.float32)
    model.eval().requires_grad_(False)
    return model
