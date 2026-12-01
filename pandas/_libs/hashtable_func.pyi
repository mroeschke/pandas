from typing import Literal

import numpy as np

from pandas._typing import npt

def duplicated(
    values: np.ndarray,
    keep: Literal["last", "first", False] = ...,
    mask: npt.NDArray[np.bool_] | None = ...,
) -> npt.NDArray[np.bool_]: ...
def mode(
    values: np.ndarray, dropna: bool, mask: npt.NDArray[np.bool_] | None = ...
) -> np.ndarray: ...
def value_count(
    values: np.ndarray,
    dropna: bool,
    mask: npt.NDArray[np.bool_] | None = ...,
) -> tuple[np.ndarray, npt.NDArray[np.int64], int]: ...  # np.ndarray[same-as-values]

# arr and values should have same dtype
def ismember(
    arr: np.ndarray,
    values: np.ndarray,
) -> npt.NDArray[np.bool_]: ...

# values and targets should have the same non-object dtype
def get_indexer_non_unique(
    values: np.ndarray,
    targets: np.ndarray,
    use_searchsorted: bool,
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]: ...
def _set_khash_alloc_fail_countdown(countdown: int) -> int: ...
