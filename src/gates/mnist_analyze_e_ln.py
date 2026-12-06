import os
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from gates.dataset import *
from gates.utils import *
from collections import deque
from gates.simplenets import *
from gates.topology import *
from sklearn.metrics.pairwise import pairwise_distances
from gates.utils_ifs import *
import argparse
from matplotlib import pyplot as plt
import ifs_svd

from gates.samplers import  InfiniteRandomSampler, InfiniteFixedSubsetsBatchSampler

def random_path_e_ln_svals(hess_fn, x_t, y_t, eta, batch_size, path_len, seed):
    sampler = InfiniteRandomSampler(
        x_t,
        replacement=False,
        generator=torch.Generator().manual_seed(seed),
    )
    sampler_iter = iter(sampler)

    id_op = None
    
    N = x_t.shape[0]
    assert y_t.shape[0] == N
    total_ln_svals = None
    for i in tqdm(range(path_len)):
        idx = [next(sampler_iter) for _ in range(batch_size)]

        hess = hess_fn(x_t[idx], y_t[idx]).to(torch.float32)
        A_mat = (torch.eye(hess.shape[0], device=hess.device, dtype=hess.dtype) - eta * hess)
        svals = ifs_svd.functional.svdvals(A_mat, driver="gesvd" if A_mat.is_cuda else None)
        ln_svals = torch.log(svals)
        if total_ln_svals is None:
            total_ln_svals = ln_svals.to(torch.float64)
        else:
            total_ln_svals += ln_svals.to(torch.float64)
    expected_ln_svals = total_ln_svals / path_len
    return expected_ln_svals

def get_kaplan_yorke_dimension(log_svals):
    try:
        log_svals_cumsum = log_svals.cumsum(0)
        index_j = torch.arange(log_svals_cumsum.shape[0],device=log_svals.device)[log_svals_cumsum < 0][0] - 1
        if index_j < 0:
            return log_svals.new_zeros(())
        kaplan_yorke_dimension = (index_j+1) + log_svals_cumsum[index_j] / log_svals[index_j+1].abs()
        return kaplan_yorke_dimension
    except:
        return log_svals.shape[0]

def hess_analysis(args, model, criterion, eval_x, eval_y, eta, epoch, train_acc, test_acc):
    res = dict()

    N = eval_x.shape[0]
    path_len = args.path_len
    if args.path_len_batch_size_mult is not None:
        path_len = args.path_len_batch_size_mult * (N // args.batch_size)

    model_hess_fn = make_hessian_call(model, criterion)
    e_ln_svals = random_path_e_ln_svals(model_hess_fn, eval_x, eval_y, eta=eta, batch_size=args.batch_size, path_len=path_len, seed=args.seed)
    res["e_ln_svals"] = e_ln_svals.cpu()

    res["epoch"] = epoch
    res["eta"] = eta
    res["train_acc"] = train_acc
    res["test_acc"] = test_acc
    res["gen_gap"] = abs(train_acc - test_acc)

    ky_dim = get_kaplan_yorke_dimension(e_ln_svals)
    res["ky_dim"] = ky_dim.item() if hasattr(ky_dim, "item") else ky_dim
    
    print(f"Epoch {epoch} Train Acc: {train_acc:.2f} Test Acc: {test_acc:.2f} Gen Gap: {abs(train_acc - test_acc):.2f} KY-Dim: {res['ky_dim']:.2f}")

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
    train_freqs = [1.0]
    test_freqs = []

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
            args.dataset, 
            data_path, 
            batch_size, 
            batch_size, 
            subset=args.data_proportion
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
        bias=args.bias
    )

    model_ckpt_file = Path(save_folder) / "ckpt.pt"
    assert model_ckpt_file.exists()
    model.load_state_dict(torch.load(model_ckpt_file, map_location=device))

    model = model.to(device)

    print(model)
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if n_classes == 1:
        criterion = nn.BCEWithLogitsLoss()
        crit_unreduced = nn.BCEWithLogitsLoss(reduction="none")
    else:
        criterion = nn.CrossEntropyLoss()
        crit_unreduced = nn.CrossEntropyLoss(reduction="none")

    if args.optimizer == "adam":
        optimizer = optim.Adam(
            model.parameters(),
            lr=eta,
            weight_decay=args.wd,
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

    epochs = args.epochs
    np_res = np.load(str(Path(save_folder) / "results.npz"))
    train_acc = np_res["train_acc"]
    test_acc = np_res["test_acc"]

    results = {
        "train_freqs": dict(),
        "test_freqs": dict()
    }

    model.eval()
    with torch.no_grad():
        for train_freq in train_freqs:
            train_partial_num = max(1, int(data_number * train_freq))
            print(f"Freq {train_freq} Len {train_partial_num}/{data_number}")
            hess_res = hess_analysis(args, model, criterion, eval_x[:train_partial_num], eval_y[:train_partial_num], eta, epochs, train_acc, test_acc)
            train_eval, *_ = eval_on_tensors(eval_x[:train_partial_num], eval_y[:train_partial_num], model, criterion)
            hess_res["partial_train_acc"] = train_eval[1].item()
            
            results["train_freqs"][str(train_freq)] = hess_res

        for test_freq in test_freqs:
            test_partial_num = max(1, int(test_data_number * test_freq))
            print(f"Freq {test_freq} Len {test_partial_num}/{test_data_number}")
            hess_res = hess_analysis(args, model, criterion, test_x[:test_partial_num], test_y[:test_partial_num], eta, epochs, train_acc, test_acc)
            test_eval, *_ = eval_on_tensors(test_x[:test_partial_num], test_y[:test_partial_num], model, criterion)
            hess_res["partial_test_acc"] = test_eval[1].item()
            if test_data_number - test_partial_num > 0:
                test_eval, *_ = eval_on_tensors(test_x[test_partial_num:], test_y[test_partial_num:], model, criterion)
                hess_res["other_test_acc"] = test_eval[1].item()

            results["test_freqs"][str(test_freq)] = hess_res
    
    torch.save(results, Path(save_folder) / args.save_name)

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
        "--data_proportion", type=float, default=0.1, help="Percentage of data used in training/testing"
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
    parser.add_argument(
        "--optimizer", type=str, default="sgd", help="Optimizer"
    )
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
    
    parser.add_argument("--save_name", default="e_ln_svals.pt", type=str)
    parser.add_argument("--path_len", type=int, default=500)

    parser.add_argument("--path_len_batch_size_mult", type=int, required=False, default=None)

    args = parser.parse_args()

    for value in args.param_values:
        if args.param_to_vary in ["hidden_units", "batch_size"]:
            value = int(value)
        train(args, value)
