import torch

POLICIES = {
    14: dict(inner=8, memory=64, steps=400),
    118: dict(inner=16, memory=128, steps=400),
    300: dict(inner=32, memory=256, steps=400),
    1354: dict(inner=64, memory=256, steps=800),
}
HIDDEN_WIDTHS = {
    14: (16, 32, 32, 16),
    118: (32, 64, 64, 32),
    300: (64, 128, 128, 64),
    1354: (128, 256, 256, 128),
}

def loss(model,pf,x,s):
    normal=pf.residual(x,s).square().mean(-1).detach().clamp_min(1e-14);value=0.
    for _ in range(3):
        d=model(pf,x,pf.residual(x,s));x=x+.1*torch.tanh(d/.1)
        value=value+pf.residual(x,s).square().mean(-1).div(normal).mean()/3
    return value
