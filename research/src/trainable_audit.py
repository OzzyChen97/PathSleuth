import hashlib
import math
import torch


def parameter_digest(module):
    digest = hashlib.sha256()
    for name, value in module.named_parameters():
        digest.update(name.encode())
        digest.update(str((tuple(value.shape), value.dtype)).encode())
        digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def gradient_summary(module):
    info = dict(trainable=0, with_gradient=0, nonzero_gradient=0, finite=True)
    norm2 = 0.
    for value in module.parameters():
        info['trainable'] += int(value.requires_grad)
        if value.grad is not None:
            grad = value.grad.detach().float()
            info['with_gradient'] += 1
            info['nonzero_gradient'] += int(bool(grad.count_nonzero()))
            info['finite'] = info['finite'] and bool(torch.isfinite(grad).all())
            norm2 += float(grad.square().sum())
    info['l2_norm'] = math.sqrt(norm2)
    return info
