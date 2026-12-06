import os
from pathlib import Path

import argparse
import numpy as np
import torch
import torch.nn as nn

from tqdm import tqdm

from gates.utils_ifs import *
from gates.samplers import InfiniteRandomSampler, InfiniteFixedSubsetsBatchSampler


class ModularAdditionDataset(torch.utils.data.Dataset):
    def __init__(self, p: int, indices: torch.Tensor):
        super().__init__()
        self.p = p
        self.indices = indices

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

    all_pairs = torch.cartesian_prod(torch.arange(p), torch.arange(p))
    perm = torch.randperm(all_pairs.shape[0], generator=g)
    all_pairs = all_pairs[perm]

    n_train = int(np.floor(subset * all_pairs.shape[0]))
    train_idx = all_pairs[:n_train]
    test_idx = all_pairs[n_train:]

    train_dataset = ModularAdditionDataset(p, train_idx)
    test_dataset = ModularAdditionDataset(p, test_idx)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size_train, shuffle=True, drop_last=True
    )
    train_loader_eval = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size_eval, shuffle=False, drop_last=False
    )
    test_loader_eval = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size_eval, shuffle=False, drop_last=False
    )

    num_classes = p
    return train_loader, test_loader_eval, train_loader_eval, train_dataset, num_classes


def recover_eval_tensors(loader: torch.utils.data.DataLoader):
    xs, ys = [], []
    for x, y in loader:
        xs.append(x)
        ys.append(y)
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0)


@torch.no_grad()
def eval_on_tensors(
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


def random_path_e_ln_svals(hess_fn, x_t, y_t, eta, batch_size, path_len, seed):
    sampler = InfiniteRandomSampler(
        x_t,
        replacement=False,
        generator=torch.Generator().manual_seed(seed),
    )
    sampler_iter = iter(sampler)

    g = torch.Generator(device=x_t.device).manual_seed(seed)
    perm = torch.randperm(x_t.shape[0], generator=g, device=x_t.device)

    N = x_t.shape[0]
    assert y_t.shape[0] == N
    
    total_ln_svals = None
    total_tr_h = None
    total_lmax_h = None
    total_frob_h = None
    total_evals_h = None
    total_sharp_h = None

    for _ in tqdm(range(path_len)):
        idx = [next(sampler_iter) for _ in range(batch_size)]

        hess = hess_fn(x_t[idx], y_t[idx]).to(torch.float32)
        hess = 0.5 * (hess + hess.T) # Make sure symmetric for eigvalsh
        
        evals = torch.linalg.eigvalsh(hess).to(torch.float64)

        # E[log svals(I - eta H)] =  E[log |1 - eta evals|]
        s = (1.0 - eta * evals).abs().clamp_min(1e-30)
        ln_svals = torch.log(s)
        ln_svals, _ = torch.sort(ln_svals, descending=True)

        # Scalars from spectrum
        tr_h = evals.sum()
        lmax_h = evals[-1]
        frob_h = torch.sqrt(torch.sum(evals * evals))
        sharp_h = torch.abs(evals[-1])

        total_ln_svals = (
            ln_svals if total_ln_svals is None else total_ln_svals + ln_svals
        )
        total_evals_h = evals if total_evals_h is None else total_evals_h + evals

        total_tr_h = tr_h if total_tr_h is None else total_tr_h + tr_h
        total_lmax_h = lmax_h if total_lmax_h is None else total_lmax_h + lmax_h
        total_frob_h = frob_h if total_frob_h is None else total_frob_h + frob_h
        total_sharp_h = sharp_h if total_sharp_h is None else total_sharp_h + sharp_h

    expected_ln_svals = total_ln_svals / path_len
    expected_eigs_h = total_evals_h / path_len  # expected ordered eigenvalue spectrum
    expected_tr_h = total_tr_h / path_len
    expected_lmax_h = total_lmax_h / path_len
    expected_frob_h = total_frob_h / path_len
    expected_sharp_h = total_sharp_h / path_len

    return {
        "e_ln_svals": expected_ln_svals,
        "e_eigs_h": expected_eigs_h,
        "e_tr_h": expected_tr_h,
        "e_lmax_h": expected_lmax_h,
        "e_frob_h": expected_frob_h,
        "e_sharp_h": expected_sharp_h
    }


def get_kaplan_yorke_dimension(log_svals: torch.Tensor):
    try:
        log_svals_cumsum = log_svals.cumsum(0)
        idx_j = (
            torch.arange(log_svals_cumsum.shape[0], device=log_svals.device)[
                log_svals_cumsum < 0
            ][0]
            - 1
        )
        if idx_j < 0:
            return log_svals.new_zeros(())
        ky_dim = (idx_j + 1) + log_svals_cumsum[idx_j] / log_svals[idx_j + 1].abs()
        return ky_dim
    except Exception:
        return log_svals.shape[0]


def hess_analysis(
    args, model, criterion, train_x, train_y, eta, epoch, train_acc, test_acc
):
    res = {}

    n = train_x.shape[0]
    path_len = args.path_len
    if args.path_len_batch_size_mult is not None:
        path_len = args.path_len_batch_size_mult * max(1, (n // args.batch_size))

    model_hess_fn = make_hessian_call(model, criterion)
    expected_quantities = random_path_e_ln_svals(
        model_hess_fn,
        train_x,
        train_y,
        eta=eta,
        batch_size=args.batch_size,
        path_len=path_len,
        seed=args.seed,
    )
    expected_quantities = {k: v.detach().cpu() for k, v in expected_quantities.items()}
    res.update(expected_quantities)

    res["epoch"] = int(epoch)
    res["eta"] = float(eta)
    res["train_acc"] = float(train_acc)
    res["test_acc"] = float(test_acc)
    res["gen_gap"] = float(abs(train_acc - test_acc))

    ky_dim = get_kaplan_yorke_dimension(res['e_ln_svals'])
    res["ky_dim"] = ky_dim.item() if hasattr(ky_dim, "item") else ky_dim

    print(
        f"Epoch {epoch} Train Acc: {train_acc:.2f} Test Acc: {test_acc:.2f} "
        f"Gen Gap: {abs(train_acc - test_acc):.2f} KY-Dim: {res['ky_dim']:.2f} "
        f"Sharpness: {res['e_sharp_h']:.2f}"
    )

    return res


def parse_ckpt_epoch(ckpt_path: Path) -> int:
    # Accepts ckpt_0.pt, ckpt_500.pt, ckpt_10000.pt
    stem = ckpt_path.stem
    if not stem.startswith("ckpt_"):
        return -1
    try:
        return int(stem.split("ckpt_")[1])
    except Exception:
        return -1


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


def analyze(args, param_value):
    setattr(args, args.param_to_vary, param_value)
    print("-" * 50)
    print(f"Analyzing with {args.param_to_vary} = {param_value}")
    print("-" * 50)

    save_folder: str = args.save_folder
    save_folder = save_folder.format(**{args.param_to_vary: param_value})
    seed: int = args.seed

    torch.manual_seed(seed)
    save_folder = Path(save_folder)
    assert save_folder.exists()

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    p = args.p
    batch_size: int = args.batch_size
    width: int = args.hidden_units
    depth: int = args.depth
    eta: float = args.learning_rate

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

    model = fc_modadd(
        p=p,
        width=width,
        depth=depth,
        num_classes=num_classes,
        bias=args.bias,
        activation=args.activation
    ).to(device)

    if args.loss == "ce":
        criterion = nn.CrossEntropyLoss()
    elif args.loss == "stablemax":
        criterion = lambda logits, labels: stablemax_cross_entropy(
            logits, labels, dtype=torch.float64
        )
    else:
        raise ValueError(f"Unknown loss function {args.loss}")

    train_x, train_y = recover_eval_tensors(train_loader_eval)
    test_x, test_y = recover_eval_tensors(test_loader_eval)
    train_x = train_x.to(device)
    train_y = train_y.to(device)
    test_x = test_x.to(device)
    test_y = test_y.to(device)

    ckpt_dir = save_folder / "ckpts"
    assert ckpt_dir.exists()

    ckpt_files = sorted(
        [p_ for p_ in ckpt_dir.glob("ckpt_*.pt")],
        key=lambda p_: parse_ckpt_epoch(p_),
    )
    ckpt_files = [p_ for p_ in ckpt_files if parse_ckpt_epoch(p_) >= 0]
    assert len(ckpt_files) > 0

    # Optional: load results.npz for final numbers (not required)
    train_acc_final = None
    test_acc_final = None
    npz_path = save_folder / "results.npz"
    if npz_path.exists():
        np_res = np.load(str(npz_path))
        train_acc_final = float(np_res["train_acc"])
        test_acc_final = float(np_res["test_acc"])

    results = {
        "ckpts": {},
        "meta": {
            "p": int(p),
            "data_proportion": float(args.data_proportion),
            "batch_size": int(batch_size),
            "width": int(width),
            "depth": int(depth),
            "eta": float(eta),
            "seed": int(seed),
            "train_acc_final": train_acc_final,
            "test_acc_final": test_acc_final,
        },
    }

    for ckpt_path in ckpt_files:
        epoch = parse_ckpt_epoch(ckpt_path)
        print("-" * 50)
        print(f"Loading {ckpt_path.name} (epoch={epoch})")
        print("-" * 50)

        state = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(state)
        model = model.to(device)

        model.eval()
        with torch.no_grad():
            train_eval, *_ = eval_on_tensors(train_x, train_y, model, criterion)
            test_eval, *_ = eval_on_tensors(test_x, test_y, model, criterion)

        train_acc = train_eval[1]
        test_acc = test_eval[1]

        hess_res = hess_analysis(
            args,
            model,
            criterion,
            train_x,
            train_y,
            eta=eta,
            epoch=epoch,
            train_acc=train_acc,
            test_acc=test_acc,
        )
        hess_res["train_loss"] = float(train_eval[0])
        hess_res["test_loss"] = float(test_eval[0])

        results["ckpts"][str(epoch)] = hess_res

        torch.save(results, save_folder / args.save_name)

    torch.save(results, save_folder / args.save_name)
    print(f"Saved analysis to {save_folder / args.save_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # Dataset settings
    parser.add_argument("--dataset", type=str, default="modadd", choices=["modadd"])
    parser.add_argument("--p", type=int, default=97)
    parser.add_argument("--data_proportion", type=float, default=0.4)
    parser.add_argument("--batch_size", type=int, default=512)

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
    )
    parser.add_argument(
        "--param_values",
        nargs="+",
        type=float,
        default=[32],
    )

    # Network hyperparameters (must match training)
    parser.add_argument("--hidden_units", type=int, default=32)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument(
        "--epochs",
        type=int,
        default=50_000,
        help="Number of training epochs (grokking can take a long time)",
    )

    parser.add_argument("--optimizer", type=str, default="sgd", help="Optimizer")
    parser.add_argument("--activation", type=str, default="relu", help="Optimizer")
    parser.add_argument("--learning_rate", type=float, default=0.15)
    parser.add_argument("--momentum", type=float, default=0.0, help="Momentum")
    parser.add_argument("--wd", type=float, default=0.0, help="Weight decay")

    parser.add_argument("--loss", type=str, default="ce", help="Optimizer")

    parser.add_argument("--bias", action="store_true")

    # Paths
    parser.add_argument("--save_folder", required=True, type=str)
    parser.add_argument("--save_name", default="e_ln_svals_ckpts.pt", type=str)

    parser.add_argument(
        "--save_every_n",
        type=int,
        default=-1,
        help="Save every n epochs",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--path_len", type=int, default=500)
    parser.add_argument(
        "--path_len_batch_size_mult", type=int, required=False, default=None
    )

    args = parser.parse_args()

    for value in args.param_values:
        if args.param_to_vary in ["hidden_units", "batch_size", "p"]:
            value = int(value)
        analyze(args, value)
