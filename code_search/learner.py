"""Disjoint LinUCB for query-dependent hybrid search (Li et al., 2010)."""
import numpy as np


class LinUCB:
    def __init__(self, n_arms, d, alpha=0.5, seed=11):
        if n_arms < 1 or d < 1 or alpha < 0:
            raise ValueError('Invalid LinUCB configuration')
        self.A = np.repeat(np.eye(d)[None, :, :], n_arms, axis=0)
        self.b = np.zeros((n_arms, d))
        self.alpha = alpha
        self.rng = np.random.default_rng(seed)

    def scores(self, x, explore=True):
        x = np.asarray(x, dtype=float)
        scores = []
        for A, b in zip(self.A, self.b):
            theta = np.linalg.solve(A, b)
            uncertainty = np.sqrt(max(0.0, x @ np.linalg.solve(A, x)))
            scores.append(theta @ x + (self.alpha * uncertainty if explore else 0.0))
        return np.array(scores)

    def choose(self, x, explore=True):
        scores = self.scores(x, explore)
        ties = np.flatnonzero(np.isclose(scores, scores.max(), atol=1e-12, rtol=0))
        return int(self.rng.choice(ties)) if explore else int(ties[0])

    def update(self, arm, x, reward):
        if not 0 <= arm < len(self.A) or reward not in (0, 1):
            raise ValueError('Expected a valid arm and binary reward')
        x = np.asarray(x, dtype=float)
        self.A[arm] += np.outer(x, x)
        self.b[arm] += reward * x
