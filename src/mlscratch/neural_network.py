"""Fully connected neural network with a configurable number of layers and neurons.

Theory, proofs and pictures: docs/algorithms/06-neural-network.md
"""
import numpy as np

from .optimizers import get_optimizer

# ------------------------------------------------------------- activations
# Each activation needs a forward function and its derivative.

def relu(z):
    # TODO
    raise NotImplementedError


def relu_grad(z):
    """dReLU/dz: 1 where z > 0, else 0."""
    # TODO
    raise NotImplementedError


def tanh_grad(z):
    """d tanh/dz = 1 − tanh(z)²"""
    # TODO
    raise NotImplementedError


def sigmoid(z):
    # TODO (stable version: clip z)
    raise NotImplementedError


def softmax(z):
    """Row-wise softmax. Subtract the row max first for numerical stability."""
    # TODO
    raise NotImplementedError


class NeuralNetwork:
    """
    layer_sizes : e.g. [n_features, 64, 32, n_outputs]. ANY length ≥ 2, which is the "dynamic" requirement.
    activation  : hidden-layer activation, "relu" or "tanh"
    task        : "binary"     -> 1 sigmoid output, binary cross-entropy loss
                  "multiclass" -> softmax output, categorical cross-entropy (y given as int labels)
                  "regression" -> linear output, MSE loss
    optimizer   : "sgd" | "momentum" | "rmsprop" | "adam"
    batch_size  : mini-batch size (None = full batch)

    Store parameters as lists:
        self.W[l] shape (layer_sizes[l], layer_sizes[l+1])
        self.b[l] shape (1, layer_sizes[l+1])

    ── Forward pass (keep Z and A for every layer, since backprop needs them) ──
        A[0] = X
        Z[l+1] = A[l] @ W[l] + b[l]
        A[l+1] = activation(Z[l+1])      (output layer: sigmoid / softmax / identity)

    ── Backward pass ──
        For all three task/loss pairs above, the output gradient simplifies to
            dZ_last = (A_last − Y) / batch_size          ← a beautiful fact, prove it in your report
        then for l from last down to 0:
            dW[l] = A[l].T @ dZ[l+1]
            db[l] = sum of dZ[l+1] over rows (keepdims=True)
            dA[l] = dZ[l+1] @ W[l].T
            dZ[l] = dA[l] * activation_grad(Z[l])     (not needed for l = 0)

    ── Initialisation ──
        He init for ReLU:  W ~ N(0, 2/fan_in);   Xavier for tanh:  N(0, 1/fan_in);   biases = 0.

    ── Debugging tip ──
        Write a gradient-check: compare your dW with the numerical (L(w+ε) − L(w−ε)) / 2ε on a tiny network.
        Doing this (and showing it in a notebook) will impress reviewers.

    ── Bonus (brief) ──
        Dropout: during training only, multiply hidden activations by a random mask / keep_prob.
        Batch Normalization: normalise Z per batch, learn γ and β. Needs its own backward pass.
    """

    def __init__(self, layer_sizes, activation="relu", task="binary", learning_rate=0.01,
                 epochs=100, batch_size=32, optimizer="sgd", l2=0.0, random_state=None, verbose=False):
        if len(layer_sizes) < 2:
            raise ValueError("need at least an input and an output layer")
        self.layer_sizes = list(layer_sizes)
        self.activation = activation
        self.task = task
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.optimizer = get_optimizer(optimizer, lr=learning_rate)
        self.l2 = l2
        self.random_state = random_state
        self.verbose = verbose
        self.loss_history = []
        self.W, self.b = [], []

    def _init_params(self, rng):
        # TODO
        raise NotImplementedError

    def _forward(self, X):
        """Return (Zs, As): two lists of length L+1, where L = number of weight layers.

        As[0] = X (the input), As[l] = activation output of layer l, As[-1] = network output.
        Zs[0] = None (the input has no pre-activation), Zs[l] = As[l-1] @ W[l-1] + b[l-1].
        (Notebook 06's gradient check relies on this layout.)
        """
        # TODO
        raise NotImplementedError

    def _loss(self, A_last, Y):
        # TODO (+ L2 penalty if self.l2 > 0)
        raise NotImplementedError

    def _backward(self, Zs, As, Y):
        """Return (dW list, db list)."""
        # TODO
        raise NotImplementedError

    def _prepare_targets(self, y):
        """binary/regression -> column vector (n, 1); multiclass -> one-hot (n, n_classes)."""
        # TODO
        raise NotImplementedError

    def fit(self, X, y):
        """
        rng = np.random.default_rng(self.random_state); self._init_params(rng)
        for each epoch:
            shuffle; split into mini-batches
            for each batch: forward -> backward -> self.optimizer.step(self.W + self.b, dW + db)
            record the epoch loss in self.loss_history
        """
        # TODO
        raise NotImplementedError

    def predict_proba(self, X):
        """binary: (n,) probabilities; multiclass: (n, n_classes)."""
        # TODO
        raise NotImplementedError

    def predict(self, X):
        """binary: 0/1; multiclass: argmax class; regression: values. Always shape (n,)."""
        # TODO
        raise NotImplementedError
