"""BatchNorm statistics recalibration per sub-network (section 8).

Shared BN running stats are wrong for any individual sub-network, so before evaluating one:
set the active config, reset BN running stats, momentum=None (cumulative average), forward ~500
training images in train mode under no_grad, then switch to eval mode.

  python -m tinynas.recalibrate --ckpt runs/sn/supernet.pt --cfg w24_d3_k3_r96   (recalibrate + evaluate)
"""
import numpy as np
import torch

from .supernet import resize_input


@torch.no_grad()
def recalibrate(model, cfg, X, n=500, bs=125, seed=0):
    """model: Supernet; X: uint8 tensor (N,3,128,128) on the model's device (or float in [0,1]).
    Leaves the model in eval mode with BN stats for `cfg`."""
    model.set_active(cfg)
    bns = model.bn_layers()
    saved = [b.momentum for b in bns]
    for b in bns:
        b.reset_running_stats()
        b.momentum = None
    g = np.random.default_rng(seed)
    idx = torch.from_numpy(g.choice(len(X), min(n, len(X)), replace=False)).to(X.device)
    model.train()
    for i in range(0, len(idx), bs):
        x = X[idx[i:i + bs]]
        x = x.float() / 255 if x.dtype == torch.uint8 else x
        model(resize_input(x, cfg["res"]))
    for b, m in zip(bns, saved):
        b.momentum = m
    model.eval()
    return model


if __name__ == "__main__":
    from .evaluate import main
    main()
