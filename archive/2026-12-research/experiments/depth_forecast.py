"""Layerwise factor readouts and their derivatives at a fixed checkpoint.

See LayerProbe for the functional model interface. All derivatives include the
effect of refitting the ridge weights, intercept and scale-dependent penalty.
"""

import torch
from torch.func import jvp
from torch.utils._pytree import tree_map


class LayerProbe:
    """Evaluate both factors in each of three equal-width hidden layers.

    feature_fn(params, inputs) returns a sequence of three [samples, width]
    tensors. params and each direction are matching PyTorch parameter trees.
    fit and evaluate are independent (input, two-factor target) samples. Use a
    calibration pair for forecasts and a separate pair for observed changes.
    """

    def __init__(self, feature_fn, fit, evaluate):
        x_fit, y_fit = fit
        x_eval, y_eval = evaluate
        if y_fit.shape != (len(x_fit), 2) or y_eval.shape != (len(x_eval), 2):
            raise ValueError("Both splits require a two-column factor target.")
        self.feature_fn = feature_fn
        self.inputs = torch.cat((x_fit, x_eval)).to(torch.float64)
        self.n_fit = len(x_fit)
        y_fit = y_fit.to(torch.float64)
        self.target_mean = y_fit.mean(0)
        self.centered_fit = y_fit - self.target_mean
        self.y_eval = y_eval.to(torch.float64)
        self.total_squares = (self.y_eval - self.y_eval.mean(0)).square().sum(0)
        if not torch.all(self.total_squares > 0):
            raise ValueError("Test R² requires each evaluated factor to vary.")

    def score(self, params):
        """Return [layer, factor] held-out R² after fitting three ridge probes."""
        layers = torch.stack(tuple(self.feature_fn(params, self.inputs)))
        if layers.ndim != 3 or layers.shape[:2] != (3, len(self.inputs)):
            raise ValueError("Expected three [samples, width] hidden tensors.")
        fit, evaluate = layers[:, :self.n_fit], layers[:, self.n_fit:]
        means = fit.mean(1, keepdim=True)
        centered = fit - means
        transpose = centered.transpose(1, 2)
        gram = transpose @ centered
        penalties = 0.01 * gram.diagonal(dim1=-2, dim2=-1).mean(-1)
        identity = torch.eye(gram.shape[-1], dtype=gram.dtype, device=gram.device)
        weights = torch.linalg.solve(gram + penalties[:, None, None] * identity,
                                     transpose @ self.centered_fit)
        prediction = (evaluate - means) @ weights + self.target_mean
        return 1 - (prediction - self.y_eval).square().sum(1) / self.total_squares

    @torch.no_grad()
    def jvp(self, params, direction):
        """Exact first derivative along a supplied training displacement."""
        return jvp(self.score, (params,), (direction,))[1]

    @torch.no_grad()
    def directional_second(self, params, direction, h=0.05):
        """Estimate D²R[d,d] by centering two exact directional derivatives.

        h is a fraction of the supplied displacement d. The two evaluations
        move only along a straight line through the fork. They do not train a
        branch or read a test target.
        """
        if h <= 0:
            raise ValueError("The centered differentiation step must be positive.")
        plus = tree_map(lambda p, d: p + h * d, params, direction)
        minus = tree_map(lambda p, d: p - h * d, params, direction)
        return (self.jvp(plus, direction) - self.jvp(minus, direction)) / (2 * h)

    @torch.no_grad()
    def forecast(self, params, displacement, correction=None, h=0.01):
        """Predict score changes to first and second order along a path.

        displacement is the leading-order parameter displacement. correction is
        the second-order displacement itself, including its path or discrete
        update coefficients. Both quantities must be determined at the fork.
        """
        linear = self.jvp(params, displacement)
        quadratic = linear + 0.5 * self.directional_second(params, displacement, h)
        if correction is not None:
            quadratic = quadratic + self.jvp(params, correction)
        return linear, quadratic
