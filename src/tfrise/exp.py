"""Minibatch training, validation, early stopping and AdamW optimization."""

import numpy as np
import torch


class TFRISEExperiment:
    """Train b, a and i with float64 CPU reduction of the B/A targets."""

    def __init__(
        self,
        tfrise,
        train_tf,
        train_gene,
        train_y,
        validation_tf,
        validation_gene,
        b_validation_y,
        a_validation_y,
        i_validation_y,
        seed,
        learning_rate,
        max_epochs,
        patience,
        tf_batch_size,
        gene_batch_size,
        block_size,
    ):
        self.tfrise = tfrise
        self.train_tf = train_tf
        self.train_gene = train_gene
        self.train_y = train_y
        self.validation_tf = validation_tf
        self.validation_gene = validation_gene
        self.b_validation_y = b_validation_y
        self.a_validation_y = a_validation_y
        self.i_validation_y = i_validation_y
        self.seed = seed
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.patience = patience
        self.tf_batch_size = tf_batch_size
        self.gene_batch_size = gene_batch_size
        self.block_size = block_size
        # Fixed training targets: B[g] = mean_tf(y), A[t] = mean_gene(y - B).
        # Uppercase B/A are observed means; lowercase b/a are learned predictions.
        y = train_y.detach().to(device="cpu", dtype=torch.float64)
        self.B = y.mean(dim=0)
        self.A = (y - self.B[None, :]).mean(dim=1)
        self.B = self.B.to(train_y.device, dtype=torch.float32)
        self.A = self.A.to(train_y.device, dtype=torch.float32)
        self.history = {}
        self.best_epochs = {}

    def train_epoch(self, generator):
        n_tf_blocks = len(self.train_tf) // self.tf_batch_size
        n_gene_blocks = len(self.train_gene) // self.gene_batch_size
        tf_order = torch.randperm(len(self.train_tf), generator=generator)[: n_tf_blocks * self.tf_batch_size]
        gene_order = torch.randperm(len(self.train_gene), generator=generator)[
            : n_gene_blocks * self.gene_batch_size
        ]
        rectangles = torch.tensor(
            [
                (tf_block, gene_block)
                for tf_block in range(n_tf_blocks)
                for gene_block in range(n_gene_blocks)
            ],
            dtype=torch.long,
        )
        order = torch.randperm(len(rectangles), generator=generator)
        rectangles = rectangles[order]
        tf_order = tf_order.to(self.train_tf.device)
        gene_order = gene_order.to(self.train_gene.device)
        self.tfrise.train()
        total = 0.0
        pairs = 0

        for tf_block, gene_block in rectangles:
            tf_index = tf_order[int(tf_block) * self.tf_batch_size : (int(tf_block) + 1) * self.tf_batch_size]
            gene_index = gene_order[
                int(gene_block) * self.gene_batch_size : (int(gene_block) + 1) * self.gene_batch_size
            ]
            tf = self.train_tf.index_select(0, tf_index)
            gene = self.train_gene.index_select(0, gene_index)
            y = self.train_y.index_select(0, tf_index)
            y = y.index_select(1, gene_index)

            if self.mode == "b":
                y_hat = self.tfrise.dec_tss2b(gene)[None, :]
            elif self.mode == "a":
                y_hat = self.B.index_select(0, gene_index)[None, :] + self.tfrise.dec_tf2a(tf)[:, None]
            else:
                y_hat = (
                    self.B.index_select(0, gene_index)[None, :]
                    + self.A.index_select(0, tf_index)[:, None]
                    + self.tfrise.dec_tf_tss2i.forward_block(tf, gene)
                )
            loss = (y_hat - y).square().mean()
            self.tfrise_optimizer.zero_grad()
            loss.backward()
            self.tfrise_optimizer.step()
            count = y.numel()
            total += loss.item() * count
            pairs += count

        return total / pairs

    def evaluate(self):
        self.tfrise.eval()
        total = 0.0

        if self.mode == "b":
            tf = self.train_tf
            gene = self.validation_gene
            y = self.b_validation_y
        elif self.mode == "a":
            tf = self.validation_tf
            gene = self.train_gene
            y = self.a_validation_y
        else:
            tf = self.validation_tf
            gene = self.validation_gene
            y = self.i_validation_y

        with torch.inference_mode():
            for ts in range(0, len(tf), self.block_size):
                te = min(ts + self.block_size, len(tf))
                for gs in range(0, len(gene), self.block_size):
                    ge = min(gs + self.block_size, len(gene))
                    if self.mode == "b":
                        y_hat = self.tfrise.dec_tss2b(gene[gs:ge])[None, :] + self.A[ts:te, None]
                    elif self.mode == "a":
                        y_hat = self.B[gs:ge][None, :] + self.tfrise.dec_tf2a(tf[ts:te])[:, None]
                    else:
                        y_hat = self.tfrise.forward_block(tf[ts:te], gene[gs:ge])
                    y_hat = y_hat.cpu().to(torch.float64)
                    current_y = y[ts:te, gs:ge].cpu().to(torch.float64)
                    total += (y_hat - current_y).square().sum().item()

        return total / y.numel()

    def train_total(self):
        generator = torch.Generator().manual_seed(self.seed)
        best_mse = self.evaluate()
        best_parameters = [parameter.detach().cpu().clone() for parameter in self.trainable_parameters]
        best_epoch = 0
        no_improvement = 0
        history = [{"epoch": 0, "train_mse": np.nan, "validation_mse": best_mse, "selected": True}]

        for epoch in range(1, self.max_epochs + 1):
            train_mse = self.train_epoch(generator)
            validation_mse = self.evaluate()
            selected = validation_mse < best_mse
            history.append(
                {
                    "epoch": epoch,
                    "train_mse": train_mse,
                    "validation_mse": validation_mse,
                    "selected": selected,
                }
            )

            if selected:
                best_mse = validation_mse
                best_parameters = [
                    parameter.detach().cpu().clone() for parameter in self.trainable_parameters
                ]
                best_epoch = epoch
                no_improvement = 0
            else:
                no_improvement += 1
            if no_improvement == self.patience:
                break

        with torch.no_grad():
            for parameter, best in zip(self.trainable_parameters, best_parameters):
                parameter.copy_(best)

        self.history[self.mode] = tuple(history)
        self.best_epochs[self.mode] = best_epoch

    def mode_change(self, mode):
        self.mode = mode
        if mode == "b":
            self.trainable_parameters = self.tfrise.b_mode()
        elif mode == "a":
            self.trainable_parameters = self.tfrise.a_mode()
        else:
            self.trainable_parameters = self.tfrise.i_mode()


HadamardExperiment = TFRISEExperiment


def optimize_tfrise(tfrise_exp):
    for mode in ("b", "a", "i"):
        tfrise_exp.mode_change(mode)
        tfrise_exp.tfrise_optimizer = torch.optim.AdamW(
            tfrise_exp.trainable_parameters, lr=tfrise_exp.learning_rate
        )
        tfrise_exp.train_total()
    return tfrise_exp


def state_cpu(tfrise):
    return {name: value.detach().cpu().clone() for name, value in tfrise.state_dict().items()}


def as_tensor(values, device):
    values = np.ascontiguousarray(values, dtype=np.float32)
    return torch.as_tensor(values, device=device)


def y_rectangles(y, train_tf, validation_tf, train_gene, validation_gene, device):
    train = as_tensor(y[np.ix_(train_tf, train_gene)], device)
    b_validation = as_tensor(y[np.ix_(train_tf, validation_gene)], device)
    a_validation = as_tensor(y[np.ix_(validation_tf, train_gene)], device)
    i_validation = as_tensor(y[np.ix_(validation_tf, validation_gene)], device)
    return (train, b_validation, a_validation, i_validation)
