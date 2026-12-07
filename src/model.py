"""Data loading, MLP training, forward pass with ablation, backdoor trigger.

Uses scikit-learn's MLPClassifier so the project runs without PyTorch.
The forward pass is re-implemented in numpy so we can read out hidden
activations and switch off (ablate) individual neurons.
"""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier


# ---------------------------------------------------------------- data
def load_data(name="digits", seed=0):
    """Return X_train, X_test, y_train, y_test, image side length.

    "digits": scikit-learn's built-in 8x8 digits (1,797 images, offline).
    "mnist":  28x28 MNIST (70,000 images) via OpenML, needs internet once.
    Pixels are scaled to [0, 1].
    """
    if name == "digits":
        from sklearn.datasets import load_digits
        d = load_digits()
        X, y, side = d.data / 16.0, d.target, 8
        return (*train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y), side)
    if name == "mnist":
        from sklearn.datasets import fetch_openml
        X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
        X, y = X / 255.0, y.astype(int)
        return X[:60000], X[60000:], y[:60000], y[60000:], 28
    raise ValueError(name)


def add_trigger(X, side, size=None):
    """Backdoor trigger: a white square in the bottom-right corner."""
    size = size or max(2, side // 7)
    X = X.copy().reshape(len(X), side, side)
    X[:, -size - 1:-1, -size - 1:-1] = 1.0
    return X.reshape(len(X), side * side)


def poison(X, y, side, target=7, rate=0.1, seed=0):
    """BadNets-style poisoning: add the trigger to `rate` of the training
    images and relabel them as `target`."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), int(rate * len(X)), replace=False)
    X, y = X.copy(), y.copy()
    X[idx] = add_trigger(X[idx], side)
    y[idx] = target
    return X, y


# --------------------------------------------------------------- model
def train_mlp(X, y, hidden=(64, 64), seed=0, max_iter=300):
    clf = MLPClassifier(hidden_layer_sizes=hidden, activation="relu",
                        max_iter=max_iter, random_state=seed)
    clf.fit(X, y)
    return clf.coefs_, clf.intercepts_


def random_mlp(n_in, hidden=(64, 64), n_out=10, seed=0):
    """Untrained network with the same (Glorot-uniform) init as sklearn."""
    rng = np.random.default_rng(seed)
    sizes = [n_in, *hidden, n_out]
    W, b = [], []
    for a, c in zip(sizes[:-1], sizes[1:]):
        lim = np.sqrt(6 / (a + c))
        W.append(rng.uniform(-lim, lim, (a, c)))
        b.append(rng.uniform(-lim, lim, c))
    return W, b


def forward(params, X, ablate=None):
    """Return (hidden activations of all hidden layers concatenated, logits).

    `ablate` is a set of global hidden-neuron indices whose output is set
    to zero (layer 1 neurons first, then layer 2, ...).
    """
    W, b = params
    ablate = set() if ablate is None else {int(i) for i in ablate}
    h, acts, offset = X, [], 0
    for i, (w, bb) in enumerate(zip(W, b)):
        z = h @ w + bb
        if i == len(W) - 1:
            return np.hstack(acts), z
        h = np.maximum(z, 0)
        mask = [j - offset for j in ablate if offset <= j < offset + h.shape[1]]
        if mask:
            h[:, mask] = 0.0
        acts.append(h)
        offset += h.shape[1]


def accuracy(params, X, y, ablate=None):
    return float((forward(params, X, ablate)[1].argmax(1) == y).mean())


def attack_success(params, X, y, side, target=7, ablate=None):
    """Share of non-target test images classified as `target` once the
    trigger is added."""
    keep = y != target
    Xt = add_trigger(X[keep], side)
    return float((forward(params, Xt, ablate)[1].argmax(1) == target).mean())
