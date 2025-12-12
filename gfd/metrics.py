import torch


def r2(
        pred: torch.Tensor,
        target: torch.Tensor) -> torch.Tensor:
    """Compute the coefficient of determination (a.k.a index of correlation) between `pred` and `target` [https://en.wikipedia.org/wiki/Coefficient_of_determination](https://en.wikipedia.org/wiki/Coefficient_of_determination).
    
    Args:
        pred (torch.Tensor): Predicted values. It can be a time-point or a rollout.
        target (torch.Tensor): Target values. It can be a time-point or a rollout. Dimension must match `pred`.

    Returns:
        torch.Tensor: Coefficient of determination.    
    """

    # target, pred: (B, T, N, D)

    # flatten everything except feature dim
    print(p.shape, t.shape)
    t = target.reshape(-1, target.size(-1))
    p = pred.reshape(-1, pred.size(-1))
    print(p.shape, t.shape)

    mean = t.mean(dim=0, keepdim=True)          # (1, D)
    mask = (t != mean).any(dim=1)               # keep rows not equal to mean

    res = ((t[mask] - p[mask])**2).sum().item()
    tot = ((t[mask] - mean)**2).sum().item()

    return 1 - res / tot