# pyright: basic, reportMissingImports=false
# scikit-learn, NumPy and SciPy are installed only in the worker images.
"""Gaussian naive Bayes on a sparse matrix, a chunk of rows at a time (NFR-2, ADR-0019
rule 36). Workers only.

scikit-learn's ``GaussianNB`` refuses a sparse matrix, and densifying a wide one-hot table
whole does not fit (38 GB for the 2-million-row scale table). Naive Bayes needs only each
feature's mean and variance per class, which ``partial_fit`` accumulates exactly, so
:class:`ChunkedGaussianNB` densifies ``chunk_rows`` rows at a time to fit and to predict.

The model equals ``GaussianNB().fit(X.toarray(), y)``: the same means, and the same
variances once the smoothing ``epsilon_`` is set as ``fit`` sets it, from the whole
matrix's largest column variance (``partial_fit`` takes it from its last chunk). Dense input
goes straight to ``GaussianNB``.
"""

from typing import Any

import numpy as np
from scipy import sparse
from sklearn.naive_bayes import GaussianNB
from sklearn.utils.sparsefuncs import mean_variance_axis

CHUNK_ROWS = 4096


class ChunkedGaussianNB(GaussianNB):
    """``GaussianNB`` that also takes a sparse matrix, densified ``chunk_rows`` at a time."""

    def __init__(
        self, *, priors: Any = None, var_smoothing: float = 1e-9, chunk_rows: int = CHUNK_ROWS
    ) -> None:
        super().__init__(priors=priors, var_smoothing=var_smoothing)
        self.chunk_rows = chunk_rows

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> "ChunkedGaussianNB":
        if not sparse.issparse(X):
            return super().fit(X, y, sample_weight=sample_weight)
        X = sparse.csr_matrix(X)
        y = np.asarray(y)
        weight = None if sample_weight is None else np.asarray(sample_weight)
        classes = np.unique(y)
        rows = X.shape[0]
        # partial_fit recomputes epsilon_ from each chunk and subtracts the new one from
        # variances that hold the old, an error carried into later chunks. So the chunks
        # are accumulated unsmoothed, and fit's smoothing is added once at the end.
        smoothing = self.var_smoothing
        self.var_smoothing = 0.0
        try:
            for start in range(0, max(rows, 1), self.chunk_rows):
                stop = start + self.chunk_rows
                self._partial_fit(
                    X[start:stop].toarray(),
                    y[start:stop],
                    classes=classes,
                    _refit=start == 0,  # the first chunk starts afresh, as fit does
                    sample_weight=None if weight is None else weight[start:stop],
                )
        finally:
            self.var_smoothing = smoothing
        # fit's smoothing: from the whole matrix's largest column variance
        _, variance = mean_variance_axis(X, axis=0)
        epsilon = smoothing * float(variance.max()) if variance.size else 0.0
        self.var_ = self.var_ + epsilon
        self.epsilon_ = epsilon
        return self

    def partial_fit(
        self, X: Any, y: Any, classes: Any = None, sample_weight: Any = None
    ) -> "ChunkedGaussianNB":
        """Incremental update supporting sparse matrices chunk-by-chunk (ML-1.6, NFR-2)."""
        if not sparse.issparse(X):
            return super().partial_fit(X, y, classes=classes, sample_weight=sample_weight)
        X = sparse.csr_matrix(X)
        y = np.asarray(y)
        weight = None if sample_weight is None else np.asarray(sample_weight)
        rows = X.shape[0]
        for start in range(0, max(rows, 1), self.chunk_rows):
            stop = start + self.chunk_rows
            super().partial_fit(
                X[start:stop].toarray(),
                y[start:stop],
                classes=classes if start == 0 else None,
                sample_weight=None if weight is None else weight[start:stop],
            )
        return self

    def _by_chunks(self, method: str, X: Any) -> Any:
        call = getattr(super(), method)
        if not sparse.issparse(X):
            return call(X)
        X = sparse.csr_matrix(X)
        if X.shape[0] == 0:
            return call(np.zeros(X.shape))
        parts = [
            call(X[start : start + self.chunk_rows].toarray())
            for start in range(0, X.shape[0], self.chunk_rows)
        ]
        return np.concatenate(parts)

    def predict(self, X: Any) -> Any:
        return self._by_chunks("predict", X)

    def predict_proba(self, X: Any) -> Any:
        return self._by_chunks("predict_proba", X)

    def predict_log_proba(self, X: Any) -> Any:
        return self._by_chunks("predict_log_proba", X)
