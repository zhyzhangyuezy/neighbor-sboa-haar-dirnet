import torch


def scale_hi(window, multiplier):
    hi = (window[..., :-1].clamp(0.0, 1.0) - 0.5) * multiplier
    return torch.cat((hi, window[..., -1:]), dim=-1)
