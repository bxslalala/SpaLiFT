"""Sparse, modality-local preprocessing for MSM-DBT inputs and targets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


@dataclass
class ModalityPreprocessor:
    """Fit log-normalization moments for one observed training modality."""

    target_sum: float = 1e4
    hvg_count: int = 3000
    mean_: np.ndarray | None = None
    scale_: np.ndarray | None = None
    hvg_indices_: np.ndarray | None = None
    feature_mask_: np.ndarray | None = None

    def __post_init__(self) -> None:
        if isinstance(self.target_sum, bool):
            raise ValueError("target_sum must be a positive finite number")
        try:
            target_sum = float(self.target_sum)
        except (TypeError, ValueError) as exc:
            raise ValueError("target_sum must be a positive finite number") from exc
        if not np.isfinite(target_sum) or target_sum <= 0.0:
            raise ValueError("target_sum must be a positive finite number")
        if target_sum > np.finfo(np.float32).max:
            raise ValueError("target_sum must be representable as float32")
        if isinstance(self.hvg_count, bool) or not isinstance(
            self.hvg_count, (int, np.integer)
        ):
            raise ValueError("hvg_count must be a non-negative integer")
        if self.hvg_count < 0:
            raise ValueError("hvg_count must be a non-negative integer")
        self.target_sum = target_sum
        self.hvg_count = int(self.hvg_count)

    def fit(self, matrices: list[sp.csr_matrix], feature_mask: np.ndarray | None = None) -> ModalityPreprocessor:
        """Learn feature moments from sparse, training-eligible matrices only."""
        if not matrices:
            raise ValueError("fit requires at least one CSR matrix")

        n_features: int | None = None
        total_rows = 0
        feature_sums: np.ndarray | None = None
        squared_sums: np.ndarray | None = None

        for matrix in matrices:
            self._validate_matrix(matrix)
            matrix = self._canonical_matrix(matrix)
            if matrix.shape[1] == 0:
                raise ValueError("CSR matrices must contain at least one feature")
            if n_features is None:
                n_features = matrix.shape[1]
                feature_sums = np.zeros(n_features, dtype=np.float64)
                squared_sums = np.zeros(n_features, dtype=np.float64)
                if feature_mask is None:
                    mask = np.ones(n_features, dtype=bool)
                else:
                    mask = np.asarray(feature_mask)
                    if mask.dtype != np.bool_ or mask.shape != (n_features,) or not np.any(mask):
                        raise ValueError("feature_mask must be nonempty strict boolean with feature width")
                    mask = mask.copy()
            elif matrix.shape[1] != n_features:
                raise ValueError("all fit matrices must have the same feature count")

            masked = matrix.copy()
            masked.data *= mask[masked.indices]
            masked.eliminate_zeros()
            row_libraries = self._row_libraries(masked)
            transformed_values = self._normalized_log_values(masked, row_libraries)
            feature_sums += np.bincount(
                masked.indices,
                weights=transformed_values,
                minlength=n_features,
            )
            squared_sums += np.bincount(
                masked.indices,
                weights=np.square(transformed_values),
                minlength=n_features,
            )
            total_rows += matrix.shape[0]

        assert n_features is not None
        assert feature_sums is not None
        assert squared_sums is not None
        if total_rows:
            mean = feature_sums / total_rows
            variance = squared_sums / total_rows - np.square(mean)
        else:
            mean = np.zeros(n_features, dtype=np.float64)
            variance = np.zeros(n_features, dtype=np.float64)
        variance[variance < 0.0] = 0.0
        scale = np.sqrt(variance)
        scale[scale < 1e-6] = 1.0

        variance[~mask] = -np.inf
        order = np.lexsort((np.arange(n_features), -variance))
        selected = order[: min(self.hvg_count, int(mask.sum()))]
        self.mean_ = mean.astype(np.float32, copy=True)
        self.scale_ = scale.astype(np.float32, copy=True)
        self.hvg_indices_ = selected.astype(np.int64, copy=True)
        self.feature_mask_ = mask.copy()
        return self

    def transform_rows(
        self, matrix: sp.csr_matrix
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Encode one requested row batch while retaining its log-scale target."""
        self._require_fitted()
        self._validate_matrix(matrix)
        matrix = self._canonical_matrix(matrix)
        assert self.mean_ is not None
        assert self.scale_ is not None
        if matrix.shape[1] != self.mean_.shape[0]:
            raise ValueError("transform matrix feature count does not match fitted state")

        mask = self.feature_mask_ if self.feature_mask_ is not None else np.ones(matrix.shape[1], dtype=bool)
        masked = matrix.copy()
        masked.data *= mask[masked.indices]
        masked.eliminate_zeros()
        row_libraries = self._row_libraries(masked)
        normalized = masked.astype(np.float64, copy=True)
        normalized.data = self._normalized_log_values(masked, row_libraries)
        target = normalized.toarray().astype(np.float32, copy=False)
        encoded = ((target - self.mean_) / self.scale_).astype(np.float32, copy=False)
        if not np.all(np.isfinite(target)) or not np.all(np.isfinite(encoded)):
            raise ValueError("transform produced non-finite values")
        return encoded, target, row_libraries.astype(np.float32, copy=False)

    def hvg_feature_mask(self) -> np.ndarray:
        """Return the fitted ordered-HVG selection as a strict full-width mask."""
        self._require_fitted()
        assert self.mean_ is not None
        assert self.hvg_indices_ is not None
        mask = np.zeros(self.mean_.shape[0], dtype=bool)
        mask[self.hvg_indices_] = True
        return mask

    def project_hvg(self, values: np.ndarray) -> np.ndarray:
        """Select fitted HVG columns from finite full-width model inputs."""
        self._require_fitted()
        assert self.mean_ is not None
        assert self.hvg_indices_ is not None
        checked = self._finite_array(values, "values")
        if checked.ndim != 2 or checked.shape[1] != self.mean_.shape[0]:
            raise ValueError("values must have full fitted feature width")
        return checked[:, self.hvg_indices_].astype(np.float32, copy=True)

    def inverse_transform(
        self, prediction: np.ndarray, library_size: np.ndarray, feature_mask: np.ndarray | None = None
    ) -> np.ndarray:
        """Map non-negative log-scale predictions back to requested library depths."""
        self._require_fitted()
        assert self.mean_ is not None
        predicted = self._finite_array(prediction, "prediction")
        libraries = self._finite_array(library_size, "library_size")
        if predicted.ndim != 2:
            raise ValueError("prediction must have shape (rows, features)")
        if libraries.ndim != 1 or libraries.shape[0] != predicted.shape[0]:
            raise ValueError("prediction and library_size have incompatible shapes")
        if predicted.shape[1] != self.mean_.shape[0]:
            raise ValueError("prediction feature count does not match fitted state")
        if np.any(libraries < 0.0):
            raise ValueError("library_size must be non-negative")

        mask = self.feature_mask_ if feature_mask is None else np.asarray(feature_mask)
        if mask is None:
            mask = np.ones(predicted.shape[1], dtype=bool)
        if mask.dtype != np.bool_ or mask.shape != (predicted.shape[1],) or not np.any(mask):
            raise ValueError("feature_mask must be nonempty strict boolean with feature width")
        nonnegative = np.maximum(predicted, 0.0)
        nonnegative[:, ~mask] = 0.0
        restored = np.zeros(predicted.shape, dtype=np.float64)
        positive_rows = libraries > 0.0
        for row_index in np.flatnonzero(positive_rows):
            row = nonnegative[row_index]
            positive = row > 0.0
            if not np.any(positive):
                selected = np.flatnonzero(mask)
                restored[row_index, selected] = libraries[row_index] / selected.size
                continue
            log_weights = np.full(row.shape, -np.inf, dtype=np.float64)
            values = row[positive]
            large = values > 50.0
            log_values = np.empty(values.shape, dtype=np.float64)
            log_values[large] = values[large] + np.log1p(-np.exp(-values[large]))
            log_values[~large] = np.log(np.expm1(values[~large]))
            log_weights[positive] = log_values
            maximum = np.max(log_weights)
            weights = np.exp(log_weights - maximum)
            restored[row_index, :] = weights / weights.sum() * libraries[row_index]

        result = restored.astype(np.float32, copy=False)
        if not np.all(np.isfinite(result)) or np.any(result < 0.0):
            raise ValueError("inverse transform produced invalid values")
        return result

    def state_dict(self) -> dict[str, object]:
        """Return an independent serializable fitted state."""
        self._require_fitted()
        assert self.mean_ is not None
        assert self.scale_ is not None
        assert self.hvg_indices_ is not None
        return {
            "target_sum": self.target_sum,
            "hvg_count": self.hvg_count,
            "mean": self.mean_.copy(),
            "scale": self.scale_.copy(),
            "hvg_indices": self.hvg_indices_.copy(),
            "feature_mask": (self.feature_mask_ if self.feature_mask_ is not None else np.ones(self.mean_.shape[0], dtype=bool)).copy(),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, object]) -> ModalityPreprocessor:
        """Restore a fitted state without retaining aliases to supplied arrays."""
        if not isinstance(state, dict):
            raise ValueError("state must be a dictionary")
        try:
            instance = cls(
                target_sum=state["target_sum"],  # type: ignore[arg-type]
                hvg_count=state["hvg_count"],  # type: ignore[arg-type]
            )
            mean = np.asarray(state["mean"], dtype=np.float32)
            scale = np.asarray(state["scale"], dtype=np.float32)
            raw_indices = np.asarray(state["hvg_indices"])
            feature_mask = np.asarray(state.get("feature_mask", np.ones(mean.shape, dtype=bool)))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("state contains invalid preprocessing values") from exc
        if mean.ndim != 1 or scale.ndim != 1 or raw_indices.ndim != 1:
            raise ValueError("state arrays must be one-dimensional")
        if feature_mask.dtype != np.bool_ or feature_mask.shape != mean.shape or not np.any(feature_mask):
            raise ValueError("state feature_mask must be nonempty strict boolean")
        if mean.shape != scale.shape:
            raise ValueError("state mean and scale shapes must match")
        if mean.size == 0:
            raise ValueError("state must contain at least one feature")
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(scale)):
            raise ValueError("state moments must be finite")
        if np.any(scale <= 0.0):
            raise ValueError("state scales must be positive")
        if raw_indices.dtype != np.dtype(np.int64):
            raise ValueError("state HVG indices must have exact int64 dtype")
        indices = raw_indices
        if np.any(indices < 0) or np.any(indices >= mean.size):
            raise ValueError("state HVG indices are out of range")
        expected_count = min(instance.hvg_count, int(feature_mask.sum()))
        if indices.size != expected_count:
            raise ValueError("state HVG index count does not match hvg_count")
        if np.unique(indices).size != indices.size:
            raise ValueError("state HVG indices must be unique")
        if np.any(~feature_mask[indices]):
            raise ValueError("state HVG indices must be inside feature_mask availability")
        instance.mean_ = mean.copy()
        instance.scale_ = scale.copy()
        instance.hvg_indices_ = indices.copy()
        instance.feature_mask_ = feature_mask.copy()
        return instance

    @staticmethod
    def _finite_array(value: np.ndarray, name: str) -> np.ndarray:
        try:
            array = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain finite numeric values") from exc
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must contain finite values")
        return array

    @staticmethod
    def _validate_matrix(matrix: sp.csr_matrix) -> None:
        if not sp.isspmatrix_csr(matrix):
            raise ValueError("matrix must be a CSR matrix")
        try:
            finite = np.all(np.isfinite(matrix.data))
            nonnegative = np.all(matrix.data >= 0.0)
        except TypeError as exc:
            raise ValueError("CSR matrix values must be finite numeric values") from exc
        if not finite:
            raise ValueError("CSR matrix contains non-finite values")
        if not nonnegative:
            raise ValueError("CSR matrix values must be non-negative")

    @staticmethod
    def _canonical_matrix(matrix: sp.csr_matrix) -> sp.csr_matrix:
        canonical = matrix.copy()
        canonical.data = np.asarray(canonical.data, dtype=np.float64)
        canonical.sum_duplicates()
        ModalityPreprocessor._validate_matrix(canonical)
        return canonical

    def _row_libraries(self, matrix: sp.csr_matrix) -> np.ndarray:
        float_matrix = matrix.astype(np.float64, copy=False)
        libraries = np.asarray(float_matrix.sum(axis=1), dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(libraries)):
            raise ValueError("CSR matrix row sums must be finite")
        if np.any(libraries > np.finfo(np.float32).max):
            raise ValueError("CSR matrix row sums must be representable as float32")
        return libraries

    def _normalized_log_values(
        self, matrix: sp.csr_matrix, row_libraries: np.ndarray
    ) -> np.ndarray:
        row_counts = np.diff(matrix.indptr)
        rows = np.repeat(np.arange(matrix.shape[0]), row_counts)
        denominator = np.where(row_libraries > 0.0, row_libraries, 1.0)
        values = np.asarray(matrix.data, dtype=np.float64)
        normalized = values * (self.target_sum / denominator[rows])
        return np.log1p(normalized)

    def _require_fitted(self) -> None:
        if self.mean_ is None or self.scale_ is None or self.hvg_indices_ is None:
            raise RuntimeError("ModalityPreprocessor must be fitted before use")
        if (
            self.mean_.ndim != 1
            or self.scale_.shape != self.mean_.shape
            or self.hvg_indices_.ndim != 1
            or self.hvg_indices_.dtype != np.dtype(np.int64)
            or np.unique(self.hvg_indices_).size != self.hvg_indices_.size
            or np.any(self.hvg_indices_ < 0)
            or np.any(self.hvg_indices_ >= self.mean_.size)
        ):
            raise ValueError("fitted HVG indices must be unique int64 values in range")
        feature_mask = (
            np.ones(self.mean_.shape[0], dtype=bool)
            if self.feature_mask_ is None
            else self.feature_mask_
        )
        if (
            feature_mask.dtype != np.bool_
            or feature_mask.shape != self.mean_.shape
            or not np.any(feature_mask)
            or np.any(~feature_mask[self.hvg_indices_])
        ):
            raise ValueError("fitted HVG indices must be inside a strict feature_mask")
