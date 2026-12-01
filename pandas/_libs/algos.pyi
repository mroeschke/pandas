from typing import Any

import numpy as np

from pandas._libs.algos_take import *  # noqa: F403
from pandas._typing import (
    RankMethod,
    RankNaOption,
    npt,
)

class Infinity:
    def __eq__(self, other: object) -> bool: ...
    def __ne__(self, other: object) -> bool: ...
    def __lt__(self, other: object) -> bool: ...
    def __le__(self, other: object) -> bool: ...
    def __gt__(self, other: object) -> bool: ...
    def __ge__(self, other: object) -> bool: ...

class NegInfinity:
    def __eq__(self, other: object) -> bool: ...
    def __ne__(self, other: object) -> bool: ...
    def __lt__(self, other: object) -> bool: ...
    def __le__(self, other: object) -> bool: ...
    def __gt__(self, other: object) -> bool: ...
    def __ge__(self, other: object) -> bool: ...

def unique_deltas(
    arr: np.ndarray,  # const int64_t[:]
) -> np.ndarray: ...  # np.ndarray[np.int64, ndim=1]
def is_lexsorted(list_of_arrays: list[npt.NDArray[np.int64]]) -> bool: ...
def groupsort_indexer(
    index: np.ndarray,  # const int64_t[:]
    ngroups: int,
) -> tuple[
    np.ndarray,  # ndarray[int64_t, ndim=1]
    np.ndarray,  # ndarray[int64_t, ndim=1]
]: ...
def kth_smallest(
    arr: np.ndarray,  # numeric[:]
    k: int,
) -> Any: ...  # numeric

# ----------------------------------------------------------------------
# Pairwise correlation/covariance

def nancorr(
    mat: npt.NDArray[np.float64],  # const float64_t[:, :]
    cov: bool = ...,
    minp: int | None = ...,
) -> npt.NDArray[np.float64]: ...  # ndarray[float64_t, ndim=2]
def nancorr_spearman(
    mat: npt.NDArray[np.float64],  # ndarray[float64_t, ndim=2]
    minp: int = ...,
) -> npt.NDArray[np.float64]: ...  # ndarray[float64_t, ndim=2]
def nancorr_kendall(
    mat: npt.NDArray[np.float64],  # ndarray[float64_t, ndim=2]
    minp: int = ...,
) -> npt.NDArray[np.float64]: ...  # ndarray[float64_t, ndim=2]

# ----------------------------------------------------------------------

def validate_limit(nobs: int | None, limit: int | None = ...) -> int: ...
def get_fill_indexer(
    mask: npt.NDArray[np.bool_],
    limit: int | None = None,
) -> npt.NDArray[np.intp]: ...
def pad(
    old: np.ndarray,  # ndarray[numeric_object_t]
    new: np.ndarray,  # ndarray[numeric_object_t]
    limit: int | None = ...,
) -> npt.NDArray[np.intp]: ...  # np.ndarray[np.intp, ndim=1]
def pad_inplace(
    values: np.ndarray,  # numeric_object_t[:]
    mask: np.ndarray,  # uint8_t[:]
    limit: int | None = ...,
) -> None: ...
def pad_2d_inplace(
    values: np.ndarray,  # numeric_object_t[:, :]
    mask: np.ndarray,  # const uint8_t[:, :]
    limit: int | None = ...,
) -> None: ...
def backfill(
    old: np.ndarray,  # ndarray[numeric_object_t]
    new: np.ndarray,  # ndarray[numeric_object_t]
    limit: int | None = ...,
) -> npt.NDArray[np.intp]: ...  # np.ndarray[np.intp, ndim=1]
def backfill_inplace(
    values: np.ndarray,  # numeric_object_t[:]
    mask: np.ndarray,  # uint8_t[:]
    limit: int | None = ...,
) -> None: ...
def backfill_2d_inplace(
    values: np.ndarray,  # numeric_object_t[:, :]
    mask: np.ndarray,  # const uint8_t[:, :]
    limit: int | None = ...,
) -> None: ...
def scalar_fillna_inplace(
    values: np.ndarray,  # numeric_object_t[:]
    fill_val: Any,  # numeric_object_t
    mask: np.ndarray | None = ...,  # uint8_t[:] or None
    is_datetimelike: bool = ...,
    limit: int | None = ...,
) -> int: ...
def scalar_fillna_2d_inplace(
    values: np.ndarray,  # numeric_object_t[:, :]
    fill_val: Any,  # numeric_object_t
    limit: int | None = ...,
) -> int: ...
def is_monotonic(
    arr: np.ndarray,  # ndarray[numeric_object_t, ndim=1]
    timelike: bool,
) -> tuple[bool, bool, bool]: ...

# ----------------------------------------------------------------------
# rank_1d, rank_2d
# ----------------------------------------------------------------------

def rank_1d(
    values: np.ndarray,  # ndarray[numeric_object_t, ndim=1]
    labels: np.ndarray | None = ...,  # const int64_t[:]=None
    is_datetimelike: bool = ...,
    ties_method: RankMethod = ...,
    ascending: bool = ...,
    pct: bool = ...,
    na_option: RankNaOption = ...,
    mask: npt.NDArray[np.bool_] | None = ...,
) -> np.ndarray: ...  # np.ndarray[float64_t, ndim=1]
def rank_2d(
    in_arr: np.ndarray,  # ndarray[numeric_object_t, ndim=2]
    axis: int = ...,
    is_datetimelike: bool = ...,
    ties_method: RankMethod = ...,
    ascending: bool = ...,
    na_option: RankNaOption = ...,
    pct: bool = ...,
) -> np.ndarray: ...  # np.ndarray[float64_t, ndim=1]
def diff_2d(
    arr: np.ndarray,  # ndarray[diff_t, ndim=2]
    out: np.ndarray,  # ndarray[out_t, ndim=2]
    periods: int,
    axis: int,
    datetimelike: bool = ...,
) -> None: ...

# ----------------------------------------------------------------------
# Moments stats (skew, kurt)
# ----------------------------------------------------------------------

def scalar_var(
    values: np.ndarray,  # const float64_t[:]
    skipna: bool,  # bint
    ddof: int,
    mask: npt.NDArray[np.bool_] | None,  # const uint8_t[:]
) -> float: ...
def scalar_skew(
    values: np.ndarray,  # const float64_t[:]
    skipna: bool,  # bint
    mask: npt.NDArray[np.bool_] | None,  # const uint8_t[:]
) -> float: ...
def scalar_kurt(
    values: np.ndarray,  # const float64_t[:]
    skipna: bool,  # bint
    mask: npt.NDArray[np.bool_] | None,  # const uint8_t[:]
) -> float: ...
def axis_var(
    values: np.ndarray,  # const float64_t[:, :]
    axis: int,
    skipna: bool,  # bint
    ddof: int,
    mask: npt.NDArray[np.bool_] | None,  # const uint8_t[:, :]
) -> np.ndarray: ...
def axis_skew(
    values: np.ndarray,  # const float64_t[:, :]
    axis: int,
    skipna: bool,  # bint
    mask: npt.NDArray[np.bool_] | None,  # const uint8_t[:, :]
) -> np.ndarray: ...
def axis_kurt(
    values: np.ndarray,  # const float64_t[:, :]
    axis: int,
    skipna: bool,  # bint
    mask: npt.NDArray[np.bool_] | None,  # const uint8_t[:, :]
) -> np.ndarray: ...
def ensure_platform_int(arr: object) -> npt.NDArray[np.intp]: ...
def ensure_object(arr: object) -> npt.NDArray[np.object_]: ...
def ensure_float64(arr: object) -> npt.NDArray[np.float64]: ...
def ensure_int8(arr: object) -> npt.NDArray[np.int8]: ...
def ensure_int16(arr: object) -> npt.NDArray[np.int16]: ...
def ensure_int32(arr: object) -> npt.NDArray[np.int32]: ...
def ensure_int64(arr: object) -> npt.NDArray[np.int64]: ...
def ensure_uint64(arr: object) -> npt.NDArray[np.uint64]: ...
def _set_khash_alloc_fail_countdown(countdown: int) -> int: ...
