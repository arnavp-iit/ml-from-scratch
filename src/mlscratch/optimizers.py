"""Gradient-based optimizers (optional part of the brief).

Every optimizer has one method:
    step(params, grads)
where `params` and `grads` are lists of NumPy arrays of matching shapes.
Update `params` IN PLACE (e.g. `p -= ...`), so the network's own arrays change.
Keep per-parameter state (velocity, moving averages) in lists indexed like `params`.

Theory, proofs and pictures: docs/algorithms/07-optimizers.md
"""
import numpy as np


class SGD:
    """p ← p − lr·g"""

    def __init__(self, lr=0.01):
        self.lr = lr

    def step(self, params, grads):
        # TODO
        raise NotImplementedError


class Momentum:
    """v ← β·v + g ;  p ← p − lr·v"""

    def __init__(self, lr=0.01, beta=0.9):
        self.lr, self.beta = lr, beta
        self.v = None

    def step(self, params, grads):
        # TODO (initialise self.v as zeros on the first call)
        raise NotImplementedError


class RMSProp:
    """s ← β·s + (1−β)·g² ;  p ← p − lr·g / (√s + ε)"""

    def __init__(self, lr=0.001, beta=0.9, eps=1e-8):
        self.lr, self.beta, self.eps = lr, beta, eps
        self.s = None

    def step(self, params, grads):
        # TODO
        raise NotImplementedError


class Adam:
    """
    t ← t + 1
    m ← β1·m + (1−β1)·g           v ← β2·v + (1−β2)·g²
    m̂ = m / (1−β1ᵗ)               v̂ = v / (1−β2ᵗ)        (bias correction: why is it needed?)
    p ← p − lr·m̂ / (√v̂ + ε)
    """

    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m = self.v = None
        self.t = 0

    def step(self, params, grads):
        # TODO
        raise NotImplementedError


def get_optimizer(name, **kwargs):
    return {"sgd": SGD, "momentum": Momentum, "rmsprop": RMSProp, "adam": Adam}[name.lower()](**kwargs)
