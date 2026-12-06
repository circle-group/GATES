import torch
import torch.nn as nn


def fixed_sigmoid_01_loss(
    source: torch.Tensor,
    target: torch.Tensor,
    num_items_in_batch: torch.Tensor | None = None,
    ignore_index: int = -100,
    precision: float = 1.0,
) -> torch.Tensor:
    """
    Multiclass sigmoid approximation to token-level 0-1 loss.

    For each valid target y, define the margin
        m = z_y - max_{k != y} z_k
    and the loss
        1 / (1 + exp(precision * m)).

    This is the multiclass analogue of the smooth 0-1 loss.
    """
    if source.ndim != 2:
        raise ValueError(f"Expected source to have shape [N, V], got {source.shape}")
    if target.ndim != 1:
        raise ValueError(f"Expected target to have shape [N], got {target.shape}")
    if source.shape[0] != target.shape[0]:
        raise ValueError(
            f"Batch mismatch: source has {source.shape[0]} rows but target has "
            f"{target.shape[0]} elements"
        )
    if precision <= 0:
        raise ValueError(f"precision must be positive, got {precision}")

    valid_mask = target != ignore_index
    if not torch.any(valid_mask):
        return source.new_zeros(())

    valid_source = source[valid_mask]
    valid_target = target[valid_mask]

    true_logits = valid_source.gather(1, valid_target.unsqueeze(1)).squeeze(1)

    competitor_logits = valid_source.clone()
    competitor_logits.scatter_(
        1,
        valid_target.unsqueeze(1),
        torch.full(
            (valid_source.shape[0], 1),
            float("-inf"),
            dtype=valid_source.dtype,
            device=valid_source.device,
        ),
    )
    max_other_logits = competitor_logits.max(dim=1).values

    margins = true_logits - max_other_logits
    losses = torch.sigmoid(-precision * margins)

    if num_items_in_batch is None:
        return losses.mean()

    if torch.is_tensor(num_items_in_batch):
        num_items_in_batch = num_items_in_batch.to(losses.device, dtype=losses.dtype)
    else:
        num_items_in_batch = losses.new_tensor(num_items_in_batch)

    return losses.sum() / num_items_in_batch


def ForCausalLMSigmoid01Loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    vocab_size: int,
    num_items_in_batch: torch.Tensor | None = None,
    ignore_index: int = -100,
    shift_labels: torch.Tensor | None = None,
    precision: float = 1.0,
    **kwargs,
) -> torch.Tensor:
    """
    Causal LM loss using a sigmoid approximation to token-level 0-1 loss.

    Per valid shifted token:
        margin = z_y - max_{k != y} z_k
        loss = 1 / (1 + exp(precision * margin))

    Larger precision makes the loss closer to the true 0-1 loss.
    """
    logits = logits.float()

    if shift_labels is None:
        labels = nn.functional.pad(labels, (0, 1), value=ignore_index)
        shift_labels = labels[..., 1:].contiguous()

    logits = logits.view(-1, vocab_size)
    shift_labels = shift_labels.view(-1).to(logits.device)

    loss = fixed_sigmoid_01_loss(
        logits,
        shift_labels,
        num_items_in_batch=num_items_in_batch,
        ignore_index=ignore_index,
        precision=precision,
    )
    return loss