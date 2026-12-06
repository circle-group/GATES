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


def batched_hessian(hess_fn, x_t, y_t, b=1000):
    N = x_t.shape[0]
    assert y_t.shape[0] == N
    H_total = None
    l_total = 0
    n_batches = 0
    for i in range(0, N, b):
        start_id = i 
        end_id = min(i+b, N)
        length = end_id - start_id

        H = hess_fn(x_t[start_id:end_id], y_t[start_id:end_id])
        if H_total is None:
            H_total = H.to(torch.float64)
        else:
            H_total += H.to(torch.float64)
        l_total += length
        n_batches += 1
    assert N == l_total
    assert n_batches * b == N
    return H_total / n_batches

def get_kaplan_yorke_dimension(svals):
    try:
        log_svals = svals.to(torch.float64).log()
        log_svals_cumsum = log_svals.cumsum(0)
        index_j = torch.arange(log_svals_cumsum.shape[0],device=svals.device)[log_svals_cumsum < 0][0] - 1
        if index_j < 0:
            return log_svals.new_zeros(())
        kaplan_yorke_dimension = (index_j+1) + log_svals_cumsum[index_j] / log_svals[index_j+1].abs()
        return kaplan_yorke_dimension
    except:
        return svals.shape[0]

def hess_analysis(args, model, criterion, eval_x, eval_y, eta, epoch, train_acc, test_acc, save_hmat=False):
    res = dict()
    model_grad_fn = make_grad_call(model, criterion)
    if save_hmat:
        res["grad"] = model_grad_fn(eval_x, eval_y).cpu()

    model_hess_fn = make_hessian_call(model, criterion)
    hess = batched_hessian(model_hess_fn, eval_x, eval_y, b=args.hess_batch_size).to(torch.float32)
    if save_hmat:
        res["H_mat"] = hess.cpu()

    A_mat = (torch.eye(hess.shape[0], device=hess.device, dtype=hess.dtype) - eta * hess)
    svals = ifs_svd.functional.svdvals(A_mat, driver="gesvd")
    res["A_mat_svals"] = svals.cpu()

    res["epoch"] = epoch
    res["eta"] = eta
    res["train_acc"] = train_acc
    res["test_acc"] = test_acc
    res["gen_gap"] = abs(train_acc - test_acc)

    ky_dim = get_kaplan_yorke_dimension(svals)
    res["ky_dim"] = ky_dim.item() if hasattr(ky_dim, "item") else ky_dim

    eigenvalues = torch.linalg.eigvalsh(hess)
    res["eigv"] = eigenvalues.cpu()

    max_eigv = eigenvalues[-1].item()
    if max_eigv > 0:
        eta_c = 2 / eigenvalues[-1].item()
    else:
        eta_c = eta
        res["max_eigv_0"] = True
        
    A_mat_c = (torch.eye(hess.shape[0], device=hess.device, dtype=hess.dtype) - eta_c * hess)
    A_mat_svals_c = ifs_svd.functional.svdvals(A_mat_c, driver="gesvd")
    res["A_mat_svals_c"] = A_mat_svals_c.cpu()
    ky_dim_c = get_kaplan_yorke_dimension(A_mat_svals_c)
    res["ky_dim_c"] = ky_dim_c.item() if hasattr(ky_dim_c, "item") else ky_dim_c

    print(f"Epoch {epoch} Train Acc: {train_acc:.2f} Test Acc: {test_acc:.2f} Gen Gap: {abs(train_acc - test_acc):.2f} KY-Dim: {res['ky_dim']:.2f} KY-Dim-C: {res['ky_dim_c']:.2f} (eta-c: {eta_c:.3f})")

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
    eval_freq = 1
    ripser_points: int = args.ripser_points

    input_size: int = 28**2
    batch_size: int = args.batch_size
    width: int = args.hidden_units
    depth = args.depth
    eta: float = args.learning_rate

    save_distance_matrix_file = "dist_mat"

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

    pseudo_matrix_data_proportion = args.pseudo_matrix_data_proportion
    pseudo_matrix_data_number = max(1, int(data_number * pseudo_matrix_data_proportion))
    metric_pseudo: str = "manhattan"

    model = fc_mnist(
        input_dim=input_size, 
        width=width, 
        depth=depth, 
        num_classes=num_classes,
        bias=args.bias
    )

    model_ckpt_file = Path(save_folder) / "ckpt.pt"
    assert model_ckpt_file.exists()
    model.load_state_dict(torch.load(model_ckpt_file))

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

    weights_history = deque([])
    loss_history = deque([])
    loss_01_history = deque([])
    probability_history = deque([])

    train_eval_results, test_eval_results = [], []
    train_partial_results = []

    num_epochs = args.epochs
    for epoch in range(args.epochs):
        model.train()

        enough_points = False
        n_iter = 0

        running_loss = 0.0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            weights_history.append(get_weights(model))

            n_iter += 1
            with torch.no_grad():
                tr_hist, losses, out, losses_01 = eval_on_tensors(eval_x[:pseudo_matrix_data_number,...],\
                                                        eval_y[:pseudo_matrix_data_number,...], 
                                                        model, 
                                                        crit_unreduced, 
                                                        return_01=True)
                assert out.shape == (pseudo_matrix_data_number, n_classes), \
                                                (out.shape, (pseudo_matrix_data_number, n_classes))
                assert eval_y.ndim == 1, eval_y.shape
                probability_history.append(torch.softmax(out, dim=1)[
                    torch.arange(out.shape[0]),
                    eval_y[:pseudo_matrix_data_number]
                ])
                assert losses.ndim == 1, losses.shape
                assert len(losses) == pseudo_matrix_data_number, (losses.shape, pseudo_matrix_data_number)
                # tr_hist, losses, _ = eval(train_loader_eval, net, crit_unreduced, opt)
                train_partial_results.append([epoch * len(train_loader) + n_iter, *tr_hist])
                loss_history.append(losses.cpu())
                loss_01_history.append(losses_01.cpu())

            running_loss += loss.item()
            
            if len(weights_history) >= ripser_points:
                enough_points = True
                break
        if enough_points:
            avg_loss = running_loss / n_iter
        else:
            avg_loss = running_loss / len(train_loader)

        if epoch % eval_freq == 0:
            model.eval()
            with torch.no_grad():
                train_eval, *_ = eval_on_tensors(eval_x, eval_y, model, criterion)
                train_eval_results.append((epoch, train_eval[0], train_eval[1].item()))

                test_eval, *_ = eval_on_tensors(test_x, test_y, model, criterion)
                test_eval_results.append((epoch, test_eval[0], test_eval[1].item()))

            print(
                f"FT Epoch {epoch+1}/{num_epochs}: Loss = {avg_loss:.5f}, Eval Acc = {train_eval[1]:.3f}, Test Acc = {test_eval[1]:.3f}"
            )

        if enough_points:
            break
        
    weights_history_np = np.stack(tuple(weights_history))
    del weights_history

    loss_history_np = torch.stack(tuple(loss_history)).cpu().numpy()
    del loss_history
    loss_01_history_np = torch.stack(tuple(loss_01_history)).cpu().numpy().astype(np.int32)
    del loss_01_history
    probability_history_np = torch.stack(tuple(probability_history)).cpu().numpy()
    del probability_history

    # TODO: Data Dependent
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

    pseudo_distance_matrix_01 = pairwise_distances(loss_01_history_np, metric=metric_pseudo)
    pseudo_01_dm_file = (
        Path(save_distance_matrix_file).parent
        / (Path(save_distance_matrix_file).stem + "_01_ft")
    ).with_suffix(".npy")
    filename = os.path.join(str(save_folder), str(pseudo_01_dm_file))
    print("Saving loss_01 distance matrix to: " + filename)
    np.save(filename, pseudo_distance_matrix_01)
    
    distance_matrix_probability = pairwise_distances(probability_history_np, metric="euclidean")
    probability_dm_file = (
        Path(save_distance_matrix_file).parent
        / (Path(save_distance_matrix_file).stem + "_prob_ft")
    ).with_suffix(".npy")
    filename = os.path.join(str(save_folder), str(probability_dm_file))
    print("Saving probability distance matrix to: " + filename)
    np.save(filename, distance_matrix_probability)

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
        Path(save_folder) / "results_ft.npz",
        phdim=phdim,
        E_1_euc=E_1_euc,
        phdim_dd=phdim_dd,
        E_1_dd=E_1_dd,
        train_acc=train_acc,
        test_acc=test_acc,
        train_eval_results=train_eval_results,
        test_eval_results=test_eval_results,
    )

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
        "--epochs", type=int, default=100, help="Number of training epochs"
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

    parser.add_argument("--hess_batch_size", type=int, default=500)

    parser.add_argument("--pseudo_matrix_data_proportion", type=float, default=0.1)
    parser.add_argument("--ripser_points", type=int, default=5000, help="iteration count")

    args = parser.parse_args()

    for value in args.param_values:
        if args.param_to_vary in ["hidden_units", "batch_size"]:
            value = int(value)
        train(args, value)
