import numpy as np
import torch
import torch.nn as nn
from loguru import logger
from torch.utils.data import Subset, TensorDataset
from torchvision import datasets, transforms

from sklearn.datasets import make_moons, make_circles
from sklearn.model_selection import train_test_split


class DataOptions:

    def __init__(self, dataset, path, bs_train, bs_eval, resize=None):
        self.dataset = dataset
        self.path = path
        self.batch_size_train = bs_train
        self.batch_size_eval = bs_eval
        self.resize = resize


def get_data_simple(dataset, path, bs_train, bs_eval, subset=None, resize=None, **kwargs):

    return get_data(
        DataOptions(dataset, path, bs_train, bs_eval, resize), subset_percentage=subset, **kwargs
    )


def get_data(args: DataOptions, subset_percentage: float = None, **kwargs):

    # mean/std stats
    if args.dataset == "cifar10":
        data_class = "CIFAR10"
        num_classes = 10
        stats = {"mean": [0.491, 0.482, 0.447], "std": [0.247, 0.243, 0.262]}
    elif args.dataset == "cifar100":
        data_class = "CIFAR100"
        num_classes = 100
        stats = {"mean": [0.5071, 0.4867, 0.4408], "std": [0.2675, 0.2565, 0.2761]}
    elif args.dataset == "mnist":
        data_class = "MNIST"
        num_classes = 10
        stats = {"mean": [0.1307], "std": [0.3081]}
    elif args.dataset == "mnist-zoo":
        data_class = "MNIST"
        num_classes = 10
        stats = {"mean": [0.5], "std": [0.5]}
    elif args.dataset == "cifar10-zoo":
        data_class = "CIFAR10"
        num_classes = 10
        stats = {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]}
    else:
        raise ValueError("unknown dataset")

    # input transformation w/o preprocessing for now

    trans = [
        transforms.ToTensor(),
        lambda t: t.type(torch.get_default_dtype()),
        transforms.Normalize(**stats),
    ]

    if args.dataset == "mnist" and args.resize is not None:
        trans = [
            transforms.ToTensor(),
            lambda t: t.type(torch.get_default_dtype()),
            transforms.Normalize(**stats),
            transforms.Resize(args.resize),
        ]
    if args.dataset == "cifar10-zoo":
        trans += [transforms.Lambda(lambda x: torch.mean(x, dim=-3, keepdim=True))]

    # get train and test data with the same normalization
    tr_data = getattr(datasets, data_class)(
        root=args.path, train=True, download=True, transform=transforms.Compose(trans)
    )

    te_data = getattr(datasets, data_class)(
        root=args.path, train=False, download=True, transform=transforms.Compose(trans)
    )

    n_tr = len(tr_data)
    n_te = len(te_data)

    if subset_percentage is not None and subset_percentage < 1.0:

        # We try to extract subsets equivalently in each class to keep them balanced
        # Subset selection is performed only on the training set!!

        assert subset_percentage > 0.0 and subset_percentage <= 1.0
        logger.warning(
            f"Using only {round(100. * subset_percentage, 2)}% of the {data_class} training set"
        )

        selected_indices = torch.zeros(len(tr_data), dtype=torch.bool)
        for cl in tr_data.class_to_idx.keys():
            cl_idx = tr_data.class_to_idx[cl]
            where_class = torch.where(torch.tensor(tr_data.targets) == cl_idx)[0]
            sub_indices = torch.rand(len(where_class)) < subset_percentage
            selected_indices[where_class[sub_indices]] = True

        tr_data = Subset(tr_data, selected_indices.nonzero().reshape(-1))

    if subset_percentage is not None:
        subset_eval = (subset_percentage * n_tr) / n_te

        if subset_eval < 1.0:

            # We try to extract subsets equivalently in each class to keep them balanced
            # Subset selection is performed only on the training set!!

            assert subset_eval > 0.0 and subset_eval <= 1.0
            logger.warning(
                f"Using only {round(100. * subset_eval, 2)}% of the {data_class} validation set"
            )

            selected_indices = torch.zeros(len(te_data), dtype=torch.bool)
            for cl in te_data.class_to_idx.keys():
                cl_idx = te_data.class_to_idx[cl]
                where_class = torch.where(torch.tensor(te_data.targets) == cl_idx)[0]
                sub_indices = torch.rand(len(where_class)) < subset_eval
                selected_indices[where_class[sub_indices]] = True

            te_data = Subset(te_data, selected_indices.nonzero().reshape(-1))

    # get tr_loader for train/eval and te_loader for eval
    train_loader = torch.utils.data.DataLoader(
        dataset=tr_data,
        batch_size=args.batch_size_train,
        shuffle=True,
        **kwargs
    )

    train_loader_eval = torch.utils.data.DataLoader(
        dataset=tr_data,
        batch_size=args.batch_size_eval,
        shuffle=False,
        **kwargs
    )

    test_loader_eval = torch.utils.data.DataLoader(
        dataset=te_data,
        batch_size=args.batch_size_eval,
        shuffle=False,
        **kwargs
    )

    return train_loader, test_loader_eval, train_loader_eval, tr_data, num_classes


def get_toy_data_simple(
    dataset,
    bs_train,
    bs_eval,
    n_samples=1000,
    noise=0.1,
    test_percent=0.2,
    seed=0,
    **kwargs,
):
    return get_toy_data(
        DataOptions(dataset, None, bs_train, bs_eval, None),
        n_samples=n_samples,
        noise=noise,
        test_percent=test_percent,
        seed=seed,
        **kwargs,
    )


def get_toy_data(
    args: DataOptions,
    n_samples=1000,
    noise=0.1,
    test_percent=0.2,
    seed=0,
    **kwargs,
):
    """
    Generates synthetic 2D datasets.
    """
    if args.dataset == "moons":
        X, y = make_moons(n_samples=n_samples, noise=noise, random_state=seed)
        num_inputs = 2
        num_classes = 1
    elif args.dataset == "circles":
        factor = kwargs.get("factor", 0.5)
        X, y = make_circles(
            n_samples=n_samples, noise=noise, factor=factor, random_state=seed
        )
        num_inputs = 2
        num_classes = 1
    else:
        raise ValueError("Unknown dataset")

    X_np, y_np = X, y
    X, y = torch.from_numpy(X_np).float(), torch.from_numpy(y_np).float().view(-1, 1)
    full_dataset = TensorDataset(X, y)

    indices = np.arange(len(full_dataset))
    train_indices, test_indices = train_test_split(
        indices, test_size=test_percent, stratify=y_np, random_state=seed
    )

    tr_data = Subset(full_dataset, train_indices)
    te_data = Subset(full_dataset, test_indices)

    # get tr_loader for train/eval and te_loader for eval
    train_loader = torch.utils.data.DataLoader(
        dataset=tr_data,
        batch_size=args.batch_size_train,
        shuffle=True,
    )

    train_loader_eval = torch.utils.data.DataLoader(
        dataset=tr_data,
        batch_size=args.batch_size_eval,
        shuffle=False,
    )

    test_loader_eval = torch.utils.data.DataLoader(
        dataset=te_data,
        batch_size=args.batch_size_eval,
        shuffle=False,
    )

    return (
        train_loader,
        test_loader_eval,
        train_loader_eval,
        tr_data,
        (num_inputs, num_classes),
    )


@torch.no_grad()
def preprocess_data_from_frozen_net(
    net: nn.Module, loader: torch.utils.data.DataLoader, shuffle: bool
):

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    xs = []
    ys = []

    for x, y in loader:

        x, y = x.to(device), y.to(device)

        ys.append(y)

        # HACK: only adapted to VIT
        xs.append(net(x)[:, 0])

    dataset = torch.utils.data.TensorDataset(torch.cat(xs), torch.cat(ys))

    return torch.utils.data.DataLoader(
        dataset=dataset, batch_size=loader.batch_size, shuffle=shuffle
    )
