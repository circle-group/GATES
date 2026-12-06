import os
from pathlib import Path
from dataclasses import dataclass
from collections import deque

import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from gates.topology import *
from gates.utils import eval_on_tensors, get_weights


class ModularAdditionDataset(Dataset):
    def __init__(self, p: int, indices: torch.Tensor):
        super().__init__()
        self.p = p
        self.indices = indices  # [N, 2], int64 in [0, p)

    def __len__(self) -> int:
        return self.indices.shape[0]

    def __getitem__(self, i: int):
        a, b = self.indices[i]
        y = (a + b) % self.p
        x = torch.stack([a, b], dim=0)
        return x, y


def get_data_simple_modadd(
    p: int,
    batch_size_train: int,
    batch_size_eval: int,
    subset: float,
    seed: int,
):
    g = torch.Generator().manual_seed(seed)

    all_pairs = torch.cartesian_prod(torch.arange(p), torch.arange(p))  # [p^2, 2]
    perm = torch.randperm(all_pairs.shape[0], generator=g)
    all_pairs = all_pairs[perm]

    n_train = int(np.floor(subset * all_pairs.shape[0]))
    train_idx = all_pairs[:n_train]
    test_idx = all_pairs[n_train:]

    train_dataset = ModularAdditionDataset(p, train_idx)
    test_dataset = ModularAdditionDataset(p, test_idx)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size_train, shuffle=True, drop_last=True
    )
    train_loader_eval = DataLoader(
        train_dataset, batch_size=batch_size_eval, shuffle=False, drop_last=False
    )
    test_loader_eval = DataLoader(
        test_dataset, batch_size=batch_size_eval, shuffle=False, drop_last=False
    )

    num_classes = p
    return train_loader, test_loader_eval, train_loader_eval, train_dataset, num_classes


def recover_eval_tensors(loader: DataLoader):
    xs, ys = [], []
    for x, y in loader:
        xs.append(x)
        ys.append(y)
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0)


@torch.no_grad()
def eval_on_tensors_g(
    x: torch.Tensor,
    y: torch.Tensor,
    model: nn.Module,
    criterion: nn.Module,
):
    model.eval()
    logits = model(x)
    loss = criterion(logits, y)
    pred = logits.argmax(dim=-1)
    acc = (pred == y).float().mean() * 100.0
    return (loss.item(), acc.item()), logits, pred


class FCModAdd(nn.Module):
    def __init__(
        self,
        p: int,
        width: int,
        depth: int,
        num_classes: int,
        bias: bool,
        dropout: float = 0.0,
        activation: str = "relu",
    ):
        super().__init__()
        self.p = p
        in_dim = 2 * p

        if activation == "relu":
            act = nn.ReLU
        elif activation == "gelu":
            act = nn.GELU
        else:
            raise ValueError("Unknown activation")

        layers = []
        dim = in_dim
        for _ in range(depth):
            layers.append(nn.Linear(dim, width, bias=bias))
            layers.append(act())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            dim = width
        layers.append(nn.Linear(dim, num_classes, bias=bias))
        self.net = nn.Sequential(*layers)

    def forward(self, x_ab: torch.Tensor) -> torch.Tensor:
        # x_ab: [B, 2] ints in [0, p)
        a = nn.functional.one_hot(x_ab[:, 0], num_classes=self.p).float()
        b = nn.functional.one_hot(x_ab[:, 1], num_classes=self.p).float()
        x = torch.cat([a, b], dim=-1)
        return self.net(x)


def fc_modadd(
    p: int,
    width: int,
    depth: int,
    num_classes: int,
    bias: bool,
    activation: str, 
) -> nn.Module:
    return FCModAdd(p=p, width=width, depth=depth, num_classes=num_classes, bias=bias, activation=activation)


def s(x, epsilon=1e-30):
    return torch.where(x < 0, 1 / (1 - x + epsilon), x + 1)


def log_stablemax(x, dim=-1):
    s_x = s(x)
    return torch.log(s_x / torch.sum(s_x, dim=dim, keepdim=True))


def stablemax_cross_entropy(logits, labels, reduction="mean", dtype=torch.float32):
    logprobs = log_stablemax(logits.to(dtype), dim=-1)
    prediction_logprobs = torch.gather(logprobs, index=labels[:, None], dim=-1)

    loss = (
        -torch.mean(prediction_logprobs)
        if reduction == "mean"
        else -prediction_logprobs
    )
    return loss


def E_alpha_euclidian(weights_history, alpha=1):
    weights_history_np = np.stack(tuple(weights_history))

    distance_matrix_euclidean = pairwise_distances(
        weights_history_np, metric="euclidean"
    )

    E_1_euc = E_alpha(distance_matrix_euclidean, alpha=alpha)

    return E_1_euc

def E_alpha_dd(losses_history, alpha=1, metric="manhattan"):
    loss_history_np = torch.stack(tuple(losses_history)).cpu().numpy()

    pseudo_distance_matrix = pairwise_distances(loss_history_np, metric=metric)

    E_1_dd = E_alpha(pseudo_distance_matrix, alpha=1)
    return E_1_dd

def init_timeseries(model):
    return {name: ([], []) for name, p in model.named_parameters() if p.requires_grad}


@torch.no_grad()
def record_weight_norms(model, store, epoch, p=2.0):
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        epochs, values = store[name]
        epochs.append(epoch)
        values.append(float(param.detach().norm(p=p).item()))


def record_grad_norms(model, store, epoch, p=2.0):
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        epochs, values = store[name]
        epochs.append(epoch)
        if param.grad is None:
            values.append(float("nan"))
        else:
            values.append(float(param.grad.detach().norm(p=p).item()))


def train(args, param_value):
    setattr(args, args.param_to_vary, param_value)
    print("-" * 50)
    print(f"Training with {args.param_to_vary} = {param_value}")
    print("-" * 50)

    save_folder: str = args.save_folder
    save_folder = save_folder.format(**{args.param_to_vary: param_value})
    save_every_n: int = args.save_every_n
    seed: int = args.seed
    eval_freq = 1

    os.makedirs(save_folder, exist_ok=True)
    if save_every_n > 0:
        os.makedirs(os.path.join(save_folder, "ckpts"), exist_ok=True)

    torch.manual_seed(seed)
    save_folder = Path(save_folder)
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    p = args.p
    batch_size: int = args.batch_size
    width: int = args.hidden_units
    depth: int = args.depth
    eta: float = args.learning_rate
    weights_history_n_epochs: int = args.weights_history_n_epochs

    (
        train_loader,
        test_loader_eval,
        train_loader_eval,
        train_dataset,
        num_classes,
    ) = get_data_simple_modadd(
        p=p,
        batch_size_train=batch_size,
        batch_size_eval=max(4096, batch_size),
        subset=args.data_proportion,
        seed=seed,
    )

    n_classes = num_classes

    data_number = len(train_dataset)

    pseudo_matrix_data_proportion = 1.0
    pseudo_matrix_data_number = max(1, int(data_number * pseudo_matrix_data_proportion))
    metric_pseudo: str = "manhattan"

    model = fc_modadd(
        p=p,
        width=width,
        depth=depth,
        num_classes=num_classes,
        bias=args.bias,
        activation=args.activation
    ).to(device)

    print(model)
    n_parameters = sum(p_.numel() for p_ in model.parameters() if p_.requires_grad)
    print(f"Train datapoints: {data_number}, Parameters: {n_parameters}")

    if args.loss == "ce":
        criterion = nn.CrossEntropyLoss()
        crit_unreduced = nn.CrossEntropyLoss(reduction="none")
    elif args.loss == "stablemax":
        criterion = lambda logits, labels: stablemax_cross_entropy(
            logits, labels, dtype=torch.float64
        )
        crit_unreduced = lambda logits, labels: stablemax_cross_entropy(
            logits, labels, dtype=torch.float64, reduction="none"
        )
    else:
        raise ValueError(f"Unknown loss function {args.loss}")

    if args.optimizer == "adam":
        optimizer = optim.Adam(
            model.parameters(), lr=eta, weight_decay=args.wd, betas=(0.9, args.beta2)
        )
    elif args.optimizer == "adamw":
        optimizer = optim.AdamW(
            model.parameters(), lr=eta, weight_decay=args.wd, betas=(0.9, args.beta2)
        )
    elif args.optimizer == "rmsprop":
        optimizer = optim.RMSprop(
            model.parameters(),
            lr=eta,
            momentum=args.momentum,
            weight_decay=args.wd,
        )
    else:
        optimizer = optim.SGD(
            model.parameters(),
            lr=eta,
            momentum=args.momentum,
            weight_decay=args.wd,
        )

    eval_x, eval_y = recover_eval_tensors(train_loader_eval)
    test_x, test_y = recover_eval_tensors(test_loader_eval)
    eval_x = eval_x.to(device)
    eval_y = eval_y.to(device)
    test_x = test_x.to(device)
    test_y = test_y.to(device)

    weights_history = deque(maxlen=weights_history_n_epochs)
    loss_history = deque(maxlen=weights_history_n_epochs)

    train_eval_results, test_eval_results = [], []
    e_alpha_euc_results = []

    weight_norms = init_timeseries(model)
    grad_norms = init_timeseries(model)

    num_epochs = args.epochs
    early_stop_acc = args.early_stop_acc

    if save_every_n > 0:
        torch.save(model.state_dict(), Path(save_folder) / "ckpts" / "ckpt_0.pt")
        e_alpha_euc_results.append(None)

        model.eval()
        with torch.no_grad():
            train_eval, *_ = eval_on_tensors_g(eval_x, eval_y, model, criterion)
            train_eval_results.append((-1, train_eval[0], train_eval[1]))

            test_eval, *_ = eval_on_tensors_g(test_x, test_y, model, criterion)
            test_eval_results.append((-1, test_eval[0], test_eval[1]))

        print(
            f"Epoch 0/{num_epochs}: Eval Acc = {train_eval[1]:.3f}, Test Acc = {test_eval[1]:.3f}"
        )

    N_train_loader = len(train_loader)
    total_iters = args.epochs * N_train_loader

    for epoch in range(args.epochs):
        model.train()

        current_iters = epoch * N_train_loader

        running_loss = 0.0
        last_batch = False
        for batch_i, (inputs, targets) in enumerate(train_loader):
            last_batch = batch_i == (N_train_loader - 1)

            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()

            if epoch % eval_freq == 0 and last_batch:
                record_grad_norms(model, grad_norms, epoch)

            optimizer.step()
            weights_history.append(get_weights(model))
            running_loss += loss.item()

            if total_iters - current_iters < 1.5 * weights_history_n_epochs:
                with torch.no_grad():
                    tr_hist, losses, out, losses_01 = eval_on_tensors(
                        eval_x[:pseudo_matrix_data_number, ...],
                        eval_y[:pseudo_matrix_data_number, ...],
                        model,
                        crit_unreduced,
                        return_01=True,
                    )
                    assert out.shape == (pseudo_matrix_data_number, n_classes), (
                        out.shape,
                        (pseudo_matrix_data_number, n_classes),
                    )
                    assert eval_y.ndim == 1, eval_y.shape
                    assert losses.ndim == 1, losses.shape
                    assert len(losses) == pseudo_matrix_data_number, (
                        losses.shape,
                        pseudo_matrix_data_number,
                    )
                    loss_history.append(losses.cpu())

        avg_loss = running_loss / max(1, len(train_loader))

        will_break = False
        if epoch % eval_freq == 0:
            model.eval()
            with torch.no_grad():
                train_eval, *_ = eval_on_tensors_g(eval_x, eval_y, model, criterion)
                train_eval_results.append((epoch, train_eval[0], train_eval[1]))

                test_eval, *_ = eval_on_tensors_g(test_x, test_y, model, criterion)
                test_eval_results.append((epoch, test_eval[0], test_eval[1]))

                record_weight_norms(model, weight_norms, epoch)

            if (epoch + 1) % 100 == 0:
                print(
                    f"Epoch {epoch+1}/{num_epochs}: Loss = {avg_loss:.5f}, "
                    f"Eval Acc = {train_eval[1]:.3f}, Test Acc = {test_eval[1]:.3f}"
                )

            if early_stop_acc and int(train_eval[1]) == 100:
                print("Correctly classified all train eval, stopping")
                will_break = True
            if early_stop_acc and train_eval[1] >= args.early_stop_cutoff:
                print(
                    f"Early stop cutoff at {args.early_stop_cutoff}: Train acc {train_eval[1]}"
                )
                will_break = True

        if save_every_n > 0 and (epoch + 1) % save_every_n == 0:
            E_1_euc_ckpt = E_alpha_euclidian(weights_history, 1)
            e_alpha_euc_results.append(E_1_euc_ckpt)
            torch.save(
                model.state_dict(),
                Path(save_folder) / "ckpts" / f"ckpt_{epoch+1}.pt",
            )

        if will_break:
            break

    weights_history_np = np.stack(tuple(weights_history))
    del weights_history

    loss_history_np = torch.stack(tuple(loss_history)).cpu().numpy()
    del loss_history

    save_distance_matrix_file = "dist_mat"

    distance_matrix_euclidean = pairwise_distances(
        weights_history_np, metric="euclidean"
    )
    euclidean_dm_file = (
        Path(save_distance_matrix_file).parent
        / (Path(save_distance_matrix_file).stem + "_euclidean_ft")
    ).with_suffix(".npy")
    filename = os.path.join(str(save_folder), str(euclidean_dm_file))
    print("Saving euclidian distance matrix to: " + filename)
    np.save(filename, distance_matrix_euclidean)

    # to compute the dimension, note that the parameters should be adjusted for a new / larger network
    phdim = float(
        calculate_ph_dim_from_dm(
            distance_matrix_euclidean, 200, distance_matrix_euclidean.shape[0], 200
        )
    )
    print("Ph dim:", phdim)
    E_1_euc = E_alpha(distance_matrix_euclidean, alpha=1)
    print("E alpha=1 euclidian:", E_1_euc)

    pseudo_distance_matrix = pairwise_distances(loss_history_np, metric=metric_pseudo)
    pseudo_dm_file = (
        Path(save_distance_matrix_file).parent
        / (Path(save_distance_matrix_file).stem + "_ft")
    ).with_suffix(".npy")
    filename = os.path.join(str(save_folder), str(pseudo_dm_file))
    print("Saving loss distance matrix to: " + filename)
    np.save(filename, pseudo_distance_matrix)

    # to compute the dimension, note that the parameters should be adjusted for a new / larger network
    phdim_dd = float(
        calculate_ph_dim_from_dm(
            pseudo_distance_matrix, 200, pseudo_distance_matrix.shape[0], 200
        )
    )
    print("Data Dependent Ph dim:", phdim_dd)
    E_1_dd = E_alpha(pseudo_distance_matrix, alpha=1)
    print("Data Dependent E alpha=1 euclidian:", E_1_dd)

    train_acc = train_eval_results[-1][2]
    test_acc = test_eval_results[-1][2]
    print(f"Train acc: {train_acc}, Test acc: {test_acc}")

    np.savez(
        Path(save_folder) / "results.npz",
        train_acc=train_acc,
        test_acc=test_acc,
        phdim=phdim,
        E_1_euc=E_1_euc,
        phdim_dd=phdim_dd,
        E_1_dd=E_1_dd,
        train_eval_results=train_eval_results,
        test_eval_results=test_eval_results,
        e_alpha_euc_results=e_alpha_euc_results,
        weight_norms=weight_norms,
        grad_norms=grad_norms,
    )

    torch.save(model.state_dict(), Path(save_folder) / "ckpt.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # Dataset settings
    parser.add_argument(
        "--dataset",
        type=str,
        default="modadd",
        choices=["modadd"],
        help="Type of dataset",
    )
    parser.add_argument(
        "--p",
        type=int,
        default=97,
        help="Modulus p (prime is typical in grokking setups)",
    )
    parser.add_argument(
        "--data_proportion",
        type=float,
        default=0.4,
        help="Fraction of the p^2 table used for training",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=512,
        help="Batch size for training",
    )

    # Vary certain hyperparameters automatically and save all
    parser.add_argument(
        "--param_to_vary",
        type=str,
        default="hidden_units",
        choices=[
            "hidden_units",
            "learning_rate",
            "batch_size",
            "data_proportion",
            "wd",
        ],
        help="Hyperparameter to vary",
    )
    parser.add_argument(
        "--param_values",
        nargs="+",
        type=float,
        default=[128, 256, 512],
        help="List of values for the hyperparameter to vary",
    )

    # Network and optimizers hyperparameters
    parser.add_argument(
        "--hidden_units",
        type=int,
        default=256,
        help="Number of units in the hidden layers",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=2,
        help="Number of hidden layers",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50_000,
        help="Number of training epochs (grokking can take a long time)",
    )
    parser.add_argument("--optimizer", type=str, default="sgd", help="Optimizer")
    parser.add_argument("--activation", type=str, default="relu", help="Optimizer")
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=0.2,
        help="Learning rate",
    )
    parser.add_argument("--momentum", type=float, default=0.0, help="Momentum")
    parser.add_argument("--wd", type=float, default=0.0, help="Weight decay")
    parser.add_argument("--bias", action="store_true", help="Bias in the toy MLP")
    parser.add_argument(
        "--beta2", type=float, default=0.99, help="Beta2 for Adam/AdamW"
    )

    parser.add_argument("--loss", type=str, default="ce", help="Optimizer")

    # Other hyperparameters
    parser.add_argument("--save_folder", required=True, type=str, help="Output folder")
    parser.add_argument("--early_stop_acc", action="store_true", help="Stop early")
    parser.add_argument(
        "--early_stop_cutoff",
        type=float,
        default=99.5,
        help="Train acc cutoff for early stop",
    )
    parser.add_argument(
        "--save_every_n",
        type=int,
        default=-1,
        help="Save every n epochs",
    )
    parser.add_argument(
        "--weights_history_n_epochs", type=int, default=5000, help="iteration count"
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed")
    args = parser.parse_args()

    for value in args.param_values:
        if args.param_to_vary in ["hidden_units", "batch_size", "p"]:
            value = int(value)
        train(args, value)
