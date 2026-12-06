import math
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from loguru import logger


class LabelSmoothingCrossEntropy(nn.Module):
    """
    NLL loss with label smoothing.
    """

    def __init__(self, smoothing=0.1):
        """
        Constructor for the LabelSmoothing module.
        :param smoothing: label smoothing factor
        """
        super(LabelSmoothingCrossEntropy, self).__init__()
        assert smoothing < 1.0
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing

    def _compute_losses(self, x, target):
        log_prob = F.log_softmax(x, dim=-1)
        nll_loss = -log_prob.gather(dim=-1, index=target.unsqueeze(1))
        nll_loss = nll_loss.squeeze(1)
        smooth_loss = -log_prob.mean(dim=-1)
        loss = self.confidence * nll_loss + self.smoothing * smooth_loss
        return loss

    def forward(self, x, target):
        return self._compute_losses(x, target).mean()


@torch.no_grad()
def recover_eval_tensors(dataloader):

    final_x, final_y = [], []

    for x, y in dataloader:

        final_x.append(x)
        final_y.append(y)

    return torch.cat(final_x, 0), torch.cat(final_y, 0)


@torch.no_grad()
def eval_on_tensors(x, y, net, criterion, return_01: bool = False):
    binary = False
    if y.shape[-1] == 1:
        binary = True

    out = net(x)

    losses = criterion(out, y)

    if return_01:
        prec, correct = accuracy(out, y, binary=binary, return_01=True)
    else:
        prec = accuracy(out, y, binary=binary)

    hist = [
        losses.sum().item() / x.shape[0],
        prec,
    ]

    if return_01:
        return hist, losses, out, correct
    else:
        return hist, losses, out


@torch.no_grad()
def eval(eval_loader, net, criterion, opt, eval: bool = False):
    """
    WARNING: criterion is not used anymore
    """

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    net.eval()

    # run over both test and train set
    total_size = 0
    total_loss = 0
    total_acc = 0
    losses = []
    outputs = []

    for x, y in eval_loader:

        # loop over dataset
        x, y = x.to(device), y.to(device)

        out = net(x)

        losses_unreduced = criterion(out, y)
        prec = accuracy(out, y)
        bs = x.size(0)

        total_size += int(bs)
        total_loss += float(losses_unreduced.sum().cpu().item())
        total_acc += float(prec) * bs

        losses.append(losses_unreduced)
        outputs.append(out)  # we do not flatten it anymore

    hist = [
        total_loss / total_size,
        total_acc / total_size,
    ]

    # losses: list of tensors of shape (batch_size)
    # We concatenate it into a tensor of shape (len(eval_loader))
    losses = torch.cat(losses)
    outputs = torch.cat(outputs, 0)

    return hist, losses, outputs


@torch.no_grad()
def get_weights(net):
    with torch.no_grad():
        w = []

        # TODO: improve this?
        for p in net.parameters():
            w.append(p.view(-1).detach().to(torch.device("cpu")))
        return torch.cat(w).cpu().numpy()


def accuracy(out, y, return_01: bool = False, binary=False):
    if binary:
        pred = (out >= 0.5).int()
    else:
        _, pred = out.max(1)
    correct = pred.eq(y)
    if return_01:
        return 100 * correct.sum().float() / y.size(0), correct
    else:
        return 100 * correct.sum().float() / y.size(0)
