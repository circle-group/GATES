import os
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from gates.dataset import *
import ifs_svd.density
from gates.utils import *
from collections import deque
from gates.simplenets import *
from gates.topology import *
from sklearn.metrics.pairwise import pairwise_distances
from gates.utils_ifs import *
import argparse
from matplotlib import pyplot as plt
from gates.samplers import InfiniteRandomSampler, InfiniteFixedSubsetsBatchSampler

import ifs_svd
from ifs_svd.density import (
    StochasticLanczosQuadratureTorch,
    HistogramQuantity,
    SmoothQuantity,
    IndicatorQuantity,
)
from ifs_svd.util.func import make_hvp_operator_factory


class HessianIterator:
    def __init__(self, hess_fn, x_t, y_t, eta, batch_size, seed):
        self.sampler = InfiniteRandomSampler(
            x_t,
            replacement=False,
            generator=torch.Generator().manual_seed(seed),
        )
        self.sampler_iter = iter(self.sampler)

        self.hess_fn = hess_fn
        self.x_t = x_t
        self.y_t = y_t
        self.eta = eta
        self.batch_size = batch_size

    def __call__(self, *args, **kwds):
        idx = [next(self.sampler_iter) for _ in range(self.batch_size)]

        H = self.hess_fn(self.x_t[idx], self.y_t[idx])
        return H


class LanczosExpectation(ifs_svd.LanczosTorch):
    def __init__(self, mvp_op_operator, check_symmetry=False, operation_dtype=None):
        self.mvp_op_operator = mvp_op_operator
        mvp_op = self.mvp_op_operator()
        super().__init__(mvp_op, check_symmetry, operation_dtype)

    def update_mvp_op(self):
        self.mvp_op = self.mvp_op_operator()

    def run(self, start_vector, num_steps, reortho_mode="none", return_q=False):
        self.update_mvp_op()
        return super().run(start_vector, num_steps, reortho_mode, return_q)


class SLQExpectation(ifs_svd.density.StochasticLanczosQuadratureTorch):
    def __init__(
        self,
        mvp_op_operator,
        estimated_quantities,
        check_symmetry=False,
        operation_dtype=None,
        width_margin=0.1,
        min_width=1e-8,
        repeat_init=1,
        transform_fn=None,
    ):
        lanczos_expect = LanczosExpectation(
            mvp_op_operator,
            check_symmetry=check_symmetry,
            operation_dtype=operation_dtype,
        )
        super().__init__(
            lanczos_expect.mvp_op,
            estimated_quantities,
            check_symmetry,
            operation_dtype,
            width_margin,
            min_width,
            repeat_init,
            transform_fn,
        )
        self.lanczos = lanczos_expect


class BlockLanczosExpectation(ifs_svd.BlockLanczosTorch):
    def __init__(self, mvp_op_operator, check_symmetry=False, operation_dtype=None):
        self.mvp_op_operator = mvp_op_operator
        mvp_op = self.mvp_op_operator()
        super().__init__(mvp_op, check_symmetry, operation_dtype)

    def update_mvp_op(self):
        self.mvp_op = self.mvp_op_operator()

    def run(self, start_vector, num_steps, reortho_mode="none", return_q=False):
        self.update_mvp_op()
        return super().run(start_vector, num_steps, reortho_mode, return_q)


class BlockSLQExpectation(ifs_svd.density.BlockStochasticLanczosQuadratureTorch):
    def __init__(
        self,
        mvp_op_operator,
        estimated_quantities,
        check_symmetry=False,
        operation_dtype=None,
        width_margin=0.1,
        min_width=1e-8,
        repeat_init=1,
        transform_fn=None,
    ):
        lanczos_expect = BlockLanczosExpectation(
            mvp_op_operator,
            check_symmetry=check_symmetry,
            operation_dtype=operation_dtype,
        )
        super().__init__(
            lanczos_expect.mvp_op,
            estimated_quantities,
            check_symmetry,
            operation_dtype,
            width_margin,
            min_width,
            repeat_init,
            transform_fn,
        )
        self.lanczos = lanczos_expect


def get_transform_fn(eta):
    def transform_fn(x):
        if torch.is_tensor(x):
            return torch.log(torch.abs(1 - eta * x))
        else:
            return np.log(np.abs(1 - eta * x))

    return transform_fn


def hess_analysis(
    args,
    model,
    criterion,
    eval_x,
    eval_y,
    eta,
    epoch,
    train_acc,
    test_acc,
    save_hmat=False,
):
    res = dict()

    transform_fn_slq = get_transform_fn(eta)
    repeat_init = 10
    min_width = 1e-2
    width_margin = 0.3

    N = eval_x.shape[0]
    num_random_vectors = args.num_random_vectors
    if args.path_len_batch_size_mult is not None:
        num_random_vectors = args.path_len_batch_size_mult * (N // args.batch_size)

    hvp_fac = make_hvp_operator_factory(model, criterion, to_dtype=torch.float64)

    mvp_op_iter = HessianIterator(
        hvp_fac, eval_x, eval_y, eta=eta, batch_size=args.batch_size, seed=args.seed
    )

    transform_fn = lambda x: x

    hist_quantity = HistogramQuantity(num_bins=args.num_hist_bins)
    smooth_quantity = SmoothQuantity(
        num_grid_points=args.num_grid_points,
        kernel=args.kernel,
        broadening=args.broadening,
    )
    indicator_quantity = IndicatorQuantity(
        indicator_grid_points=args.indicator_grid_points,
        indicator_smoothing=args.indicator_smoothing,
        indicator_kernel=args.indicator_kernel,
        transform_fn=transform_fn,
    )

    if args.block:
        density_slq = BlockSLQExpectation(
            mvp_op_operator=mvp_op_iter,
            estimated_quantities=[hist_quantity, smooth_quantity, indicator_quantity],
            width_margin=width_margin,
            min_width=min_width,
            repeat_init=repeat_init,
            transform_fn=transform_fn_slq,
        )
        density_res = density_slq.estimate_density(
            num_vectors=num_random_vectors,
            lanczos_steps=args.lanczos_steps,
            block_size=args.block_size,
            reortho_mode=args.reortho_mode,
            vector_dist=args.vector_dist,
            verbosity=args.verbosity,
        )
    else:
        density_slq = SLQExpectation(
            mvp_op_operator=mvp_op_iter,
            estimated_quantities=[hist_quantity, smooth_quantity, indicator_quantity],
            width_margin=width_margin,
            min_width=min_width,
            repeat_init=repeat_init,
            transform_fn=transform_fn_slq,
        )
        density_res = density_slq.estimate_density(
            num_vectors=num_random_vectors,
            lanczos_steps=args.lanczos_steps,
            reortho_mode=args.reortho_mode,
            vector_dist=args.vector_dist,
            verbosity=args.verbosity,
        )

    res["density"] = density_res

    res["epoch"] = epoch
    res["eta"] = eta
    res["train_acc"] = train_acc
    res["test_acc"] = test_acc
    res["gen_gap"] = abs(train_acc - test_acc)

    print(
        f"Epoch {epoch} Train Acc: {train_acc:.2f} Test Acc: {test_acc:.2f} Gen Gap: {abs(train_acc - test_acc):.2f}"
    )

    return res


def train(args, param_value):
    setattr(args, args.param_to_vary, param_value)
    print("-" * 50)
    print(f"Fine tuning with {args.param_to_vary} = {param_value}")
    print("-" * 50)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    save_folder: str = args.save_folder
    save_folder = save_folder.format(**{args.param_to_vary: param_value})
    seed: int = args.seed

    input_size: int = 28**2
    batch_size: int = args.batch_size
    width: int = args.hidden_units
    depth = args.depth
    eta: float = args.learning_rate

    torch.manual_seed(seed)
    save_folder = Path(save_folder)
    assert save_folder.exists()
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    data_path = "~/data/"

    train_loader, test_loader_eval, train_loader_eval, train_dataset, num_classes = (
        get_data_simple(
            args.dataset, data_path, batch_size, batch_size, subset=args.data_proportion
        )
    )

    n_classes = num_classes

    # Number of datapoints
    data_number = len(train_loader.sampler)
    test_data_number = len(test_loader_eval.sampler)

    model = fc_mnist(
        input_dim=input_size,
        width=width,
        depth=depth,
        num_classes=num_classes,
        bias=args.bias,
    )

    model_ckpt_file = Path(save_folder) / "ckpt.pt"
    assert model_ckpt_file.exists()
    model.load_state_dict(torch.load(model_ckpt_file))

    model = model.to(device)

    print(model)
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if n_classes == 1:
        criterion = nn.BCEWithLogitsLoss()
    else:
        criterion = nn.CrossEntropyLoss()

    eval_x, eval_y = recover_eval_tensors(train_loader_eval)
    test_x, test_y = recover_eval_tensors(test_loader_eval)
    eval_x = eval_x.to(device)
    eval_y = eval_y.to(device)
    test_x = test_x.to(device)
    test_y = test_y.to(device)

    epochs = args.epochs
    np_res = np.load(str(Path(save_folder) / "results.npz"))
    train_acc = np_res["train_acc"]
    test_acc = np_res["test_acc"]

    model.eval()
    with torch.no_grad():
        hess_res = hess_analysis(
            args, model, criterion, eval_x, eval_y, eta, epochs, train_acc, test_acc
        )

    torch.save(hess_res, Path(save_folder) / args.save_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Dataset settings
    parser.add_argument(
        "--dataset",
        type=str,
        default="mnist",
        choices=["mnist"],
        help="Type of dataset",
    )
    parser.add_argument(
        "--data_proportion",
        type=float,
        default=0.1,
        help="Percentage of data used in training/testing",
    )
    parser.add_argument(
        "--batch_size", type=int, default=50, help="Batch size for training"
    )

    # Vary certain hyperparameters automatically and save all
    parser.add_argument(
        "--param_to_vary",
        type=str,
        default="hidden_units",
        choices=["hidden_units", "learning_rate", "batch_size", "data_proportion"],
        help="Hyperparameter to vary",
    )
    parser.add_argument(
        "--param_values",
        nargs="+",
        type=float,
        default=[16, 32, 64],
        help="List of values for the hyperparameter to vary",
    )

    # Network and optimizers hyperparameters
    parser.add_argument(
        "--hidden_units",
        type=int,
        default=32,
        help="Number of units in the hidden layers",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=2,
        help="",
    )
    parser.add_argument(
        "--epochs", type=int, default=1000, help="Number of training epochs"
    )
    parser.add_argument("--optimizer", type=str, default="sgd", help="Optimizer")
    parser.add_argument(
        "--learning_rate", type=float, default=0.01, help="Learning rate for SGD"
    )
    parser.add_argument("--momentum", type=float, default=0.0, help="Momentum for SGD")
    parser.add_argument("--wd", type=float, default=0.0, help="Weight decay for SGD")
    parser.add_argument("--bias", action="store_true", help="Bias in the toy MLP")

    # Other hyperparameters
    parser.add_argument("--save_folder", required=True, type=str, help="Output folder")
    parser.add_argument("--seed", type=int, default=0, help="seed")
    parser.add_argument(
        "--save_every_n", type=int, default=-1, help="save every n epochs"
    )

    parser.add_argument("--hess_batch_size", type=int, default=1000)

    parser.add_argument("--lanczos_steps", type=int, default=50)
    parser.add_argument("--num_random_vectors", type=int, default=10)
    parser.add_argument("--num_hist_bins", type=int, default=1000)
    parser.add_argument("--num_grid_points", type=int, default=1000)
    parser.add_argument("--broadening", type=float, default=0.005)
    parser.add_argument("--verbosity", type=int, default=1)

    parser.add_argument("--vector_dist", type=str, default="rademacher")
    parser.add_argument("--reortho_mode", type=str, default="full")
    parser.add_argument("--kernel", type=str, default="gaussian")

    parser.add_argument("--indicator_grid_points", type=int, default=1000)
    parser.add_argument("--indicator_smoothing", type=float, default=0.005)
    parser.add_argument("--indicator_kernel", type=str, default="sigmoid")

    parser.add_argument("--save_name", default="density_e_ln.pt", type=str)
    # parser.add_argument("--exp_approx", action="store_true", help="Eigenvalue exp approximation instead of singular values")
    # parser.add_argument("--random_path", action="store_true", help="Use a random path instead")
    parser.add_argument("--path_len", type=int, default=500)
    parser.add_argument(
        "--path_len_batch_size_mult", type=int, required=False, default=None
    )

    parser.add_argument("--block", action="store_true", help="Use block SLQ")
    parser.add_argument("--block_size", type=int, default=2)

    args = parser.parse_args()

    for value in args.param_values:
        if args.param_to_vary in ["hidden_units", "batch_size"]:
            value = int(value)
        train(args, value)
