cimport cython
from cython cimport (
    Py_ssize_t,
)
from libc.math cimport (
    NAN,
)

import numpy as np

cimport numpy as cnp
from numpy cimport (
    complex64_t,
    complex128_t,
    float32_t,
    float64_t,
    int8_t,
    int16_t,
    int32_t,
    int64_t,
    intp_t,
    ndarray,
    uint8_t,
    uint16_t,
    uint32_t,
    uint64_t,
)

cnp.import_array()

from pandas._libs cimport util
from pandas._libs.algos cimport (
    get_rank_nan_fill_val,
)
from pandas._libs.dtypes cimport (
    numeric_object_complex_t,
    numeric_object_t,
    numeric_t,
)
from pandas._libs.missing cimport checknull
from pandas._libs.util cimport dispatch_type_num


cdef int64_t NPY_NAT = util.get_nat()

cdef float64_t NaN = <float64_t>np.nan

cdef enum InterpolationEnumType:
    INTERPOLATION_LINEAR,
    INTERPOLATION_LOWER,
    INTERPOLATION_HIGHER,
    INTERPOLATION_NEAREST,
    INTERPOLATION_MIDPOINT

include "groupby_common.pxi"


@cython.wraparound(False)
@cython.boundscheck(False)
cdef _group_last(
    numeric_object_t[:, ::1] out,
    int64_t[::1] counts,
    const numeric_object_t[:, :] values,
    const intp_t[::1] labels,
    const uint8_t[:, :] mask,
    uint8_t[:, ::1] result_mask=None,
    Py_ssize_t min_count=-1,
    bint is_datetimelike=False,
    bint skipna=True,
):
    """
    Only aggregates on axis=0
    """
    cdef:
        Py_ssize_t i, j, N, K, lab, ncounts = len(counts)
        numeric_object_t val
        numeric_object_t[:, ::1] resx
        int64_t[:, ::1] nobs
        bint uses_mask = mask is not None
        bint isna_entry

    if not len(values) == len(labels):
        raise AssertionError("len(index) != len(labels)")

    min_count = max(min_count, 1)
    nobs = np.zeros((<object>out).shape, dtype=np.int64)
    if numeric_object_t is object:
        resx = np.empty((<object>out).shape, dtype=object)
    else:
        resx = np.empty_like(out)

    N, K = (<object>values).shape

    with nogil(numeric_object_t is not object):
        for i in range(N):
            lab = labels[i]
            if lab < 0:
                continue

            counts[lab] += 1
            for j in range(K):
                val = values[i, j]

                if skipna:
                    if uses_mask:
                        isna_entry = mask[i, j]
                    else:
                        isna_entry = _treat_as_na(val, is_datetimelike)
                    if isna_entry:
                        continue

                nobs[lab, j] += 1
                resx[lab, j] = val

                if uses_mask and not skipna:
                    result_mask[lab, j] = mask[i, j]

    _check_below_mincount(
        out, uses_mask, result_mask, ncounts, K, nobs, min_count, resx
    )


@cython.wraparound(False)
@cython.boundscheck(False)
cdef _group_nth(
    numeric_object_t[:, ::1] out,
    int64_t[::1] counts,
    const numeric_object_t[:, :] values,
    const intp_t[::1] labels,
    const uint8_t[:, :] mask,
    uint8_t[:, ::1] result_mask=None,
    int64_t min_count=-1,
    int64_t rank=1,
    bint is_datetimelike=False,
    bint skipna=True,
):
    """
    Only aggregates on axis=0
    """
    cdef:
        Py_ssize_t i, j, N, K, lab, ncounts = len(counts)
        numeric_object_t val
        numeric_object_t[:, ::1] resx
        int64_t[:, ::1] nobs
        bint uses_mask = mask is not None
        bint isna_entry

    if not len(values) == len(labels):
        raise AssertionError("len(index) != len(labels)")

    min_count = max(min_count, 1)
    nobs = np.zeros((<object>out).shape, dtype=np.int64)
    if numeric_object_t is object:
        resx = np.empty((<object>out).shape, dtype=object)
    else:
        resx = np.empty_like(out)

    N, K = (<object>values).shape

    with nogil(numeric_object_t is not object):
        for i in range(N):
            lab = labels[i]
            if lab < 0:
                continue

            counts[lab] += 1
            for j in range(K):
                val = values[i, j]

                if skipna:
                    if uses_mask:
                        isna_entry = mask[i, j]
                    else:
                        isna_entry = _treat_as_na(val, is_datetimelike)
                    if isna_entry:
                        continue

                nobs[lab, j] += 1
                if nobs[lab, j] == rank:
                    resx[lab, j] = val
                    if uses_mask and not skipna:
                        result_mask[lab, j] = mask[i, j]

    _check_below_mincount(
        out, uses_mask, result_mask, ncounts, K, nobs, min_count, resx
    )


@cython.boundscheck(False)
@cython.wraparound(False)
def group_first_last_indexer(
    const intp_t[::1] labels,
    const uint8_t[::1] mask,
    Py_ssize_t ngroups,
    bint skipna,
    bint is_last,
):
    """
    Compute the index of the first or last (non-NA) element per group.

    Parameters
    ----------
    labels : np.ndarray[np.intp]
        Group labels for each element. Negative values mean the element
        is not assigned to any group.
    mask : np.ndarray[np.uint8]
        Boolean mask where 1 indicates NA.
    ngroups : int
        Number of groups.
    skipna : bool
        If True, skip NA values when searching for the first/last.
    is_last : bool
        If True, find the last valid element; if False, find the first.

    Returns
    -------
    result_indices : np.ndarray[np.intp]
        Index of the first/last element per group. -1 if no valid element found.
    result_mask : np.ndarray[np.uint8]
        1 if the group result should be NA, 0 otherwise.
    """
    cdef:
        Py_ssize_t i, N = len(labels)
        intp_t lab
        intp_t[::1] result = np.full(ngroups, -1, dtype=np.intp)
        uint8_t[::1] rmask = np.ones(ngroups, dtype=np.uint8)
        uint8_t[::1] found = np.zeros(ngroups, dtype=np.uint8)

    with nogil:
        if is_last:
            for i in range(N):
                lab = labels[i]
                if lab < 0:
                    continue
                if skipna and mask[i]:
                    continue
                result[lab] = i
                rmask[lab] = mask[i] if not skipna else 0
        else:
            for i in range(N):
                lab = labels[i]
                if lab < 0:
                    continue
                if found[lab]:
                    continue
                if skipna and mask[i]:
                    continue
                result[lab] = i
                found[lab] = 1
                rmask[lab] = mask[i] if not skipna else 0

    return np.asarray(result), np.asarray(rmask)


@cython.wraparound(False)
@cython.boundscheck(False)
cdef group_min_max(
    numeric_t[:, ::1] out,
    int64_t[::1] counts,
    ndarray[numeric_t, ndim=2] values,
    const intp_t[::1] labels,
    Py_ssize_t min_count=-1,
    bint is_datetimelike=False,
    bint compute_max=True,
    const uint8_t[:, :] mask=None,
    uint8_t[:, ::1] result_mask=None,
    bint skipna=True,
):
    """
    Compute minimum/maximum  of columns of `values`, in row groups `labels`.

    Parameters
    ----------
    out : np.ndarray[numeric_t, ndim=2]
        Array to store result in.
    counts : np.ndarray[int64]
        Input as a zeroed array, populated by group sizes during algorithm
    values : array
        Values to find column-wise min/max of.
    labels : np.ndarray[np.intp]
        Labels to group by.
    min_count : Py_ssize_t, default -1
        The minimum number of non-NA group elements, NA result if threshold
        is not met
    is_datetimelike : bool
        True if `values` contains datetime-like entries.
    compute_max : bint, default True
        True to compute group-wise max, False to compute min
    mask : ndarray[bool, ndim=2], optional
        If not None, indices represent missing values,
        otherwise the mask will not be used
    result_mask : ndarray[bool, ndim=2], optional
        If not None, these specify locations in the output that are NA.
        Modified in-place.
    skipna : bool, default True
        If True, ignore nans in `values`.

    Notes
    -----
    This method modifies the `out` parameter, rather than returning an object.
    `counts` is modified to hold group sizes
    """
    cdef:
        Py_ssize_t i, j, N, K, lab, ngroups = len(counts)
        numeric_t val, nan_val
        numeric_t[:, ::1] group_min_or_max
        int64_t[:, ::1] nobs
        bint uses_mask = mask is not None
        bint isna_entry, isna_result

    if not len(values) == len(labels):
        raise AssertionError("len(index) != len(labels)")

    min_count = max(min_count, 1)
    nobs = np.zeros((<object>out).shape, dtype=np.int64)
    nan_val = _get_na_val(<numeric_t>0, is_datetimelike)

    group_min_or_max = np.empty_like(out)
    group_min_or_max[:] = _get_min_or_max(<numeric_t>0, compute_max, is_datetimelike)

    N, K = (<object>values).shape

    with nogil:
        for i in range(N):
            lab = labels[i]
            if lab < 0:
                continue

            counts[lab] += 1
            for j in range(K):
                val = values[i, j]

                if uses_mask:
                    isna_entry = mask[i, j]
                else:
                    isna_entry = _treat_as_na(val, is_datetimelike)

                if not skipna:
                    if uses_mask:
                        isna_result = result_mask[lab, j]
                    else:
                        isna_result = _treat_as_na(
                            group_min_or_max[lab, j], is_datetimelike
                        )

                    if isna_result:
                        # If current min/max is already NA, it will always be NA
                        continue

                if not isna_entry:
                    nobs[lab, j] += 1
                    if (
                        numeric_t is float32_t or numeric_t is float64_t
                    ) and val != val:
                        # unmasked NaN propagates like numpy, GH#59106
                        group_min_or_max[lab, j] = val
                    elif compute_max:
                        if val > group_min_or_max[lab, j]:
                            group_min_or_max[lab, j] = val
                    else:
                        if val < group_min_or_max[lab, j]:
                            group_min_or_max[lab, j] = val
                elif not skipna:
                    if uses_mask:
                        result_mask[lab, j] = True
                    else:
                        group_min_or_max[lab, j] = nan_val

    _check_below_mincount(
        out, uses_mask, result_mask, ngroups, K, nobs, min_count, group_min_or_max
    )


@cython.wraparound(False)
@cython.boundscheck(False)
cdef _group_idxmin_idxmax(
    intp_t[:, ::1] out,
    int64_t[::1] counts,
    ndarray[numeric_object_t, ndim=2] values,
    const intp_t[::1] labels,
    Py_ssize_t min_count=-1,
    bint is_datetimelike=False,
    const uint8_t[:, :] mask=None,
    str name="idxmin",
    bint skipna=True,
    uint8_t[:, ::1] result_mask=None,
):
    """
    Compute index of minimum/maximum of columns of `values`, in row groups `labels`.

    This function only computes the row number where the minimum/maximum occurs, we'll
    take the corresponding index value after this function.

    Parameters
    ----------
    out : np.ndarray[intp, ndim=2]
        Array to store result in.
    counts : np.ndarray[int64]
        Input as a zeroed array, populated by group sizes during algorithm
    values : np.ndarray[numeric_object_t, ndim=2]
        Values to find column-wise min/max of.
    labels : np.ndarray[np.intp]
        Labels to group by.
    min_count : Py_ssize_t, default -1
        The minimum number of non-NA group elements, NA result if threshold
        is not met.
    is_datetimelike : bool
        True if `values` contains datetime-like entries.
    name : {"idxmin", "idxmax"}, default "idxmin"
        Whether to compute idxmin or idxmax.
    mask : ndarray[bool, ndim=2], optional
        If not None, indices represent missing values,
        otherwise the mask will not be used
    skipna : bool, default True
        Flag to ignore nan values during truth testing
    result_mask : ndarray[bool, ndim=2], optional
        If not None, these specify locations in the output that are NA.
        Modified in-place.

    Notes
    -----
    This method modifies the `out` parameter, rather than returning an object.
    `counts` is modified to hold group sizes
    """
    cdef:
        Py_ssize_t i, j, N, K, lab
        numeric_object_t val
        numeric_object_t[:, ::1] group_min_or_max
        uint8_t[:, ::1] seen
        bint uses_mask = mask is not None
        bint isna_entry
        bint compute_max = name == "idxmax"

    assert name == "idxmin" or name == "idxmax"

    if not len(values) == len(labels):
        raise AssertionError("len(index) != len(labels)")

    N, K = (<object>values).shape

    if numeric_object_t is object:
        group_min_or_max = np.empty((<object>out).shape, dtype=object)
        seen = np.zeros((<object>out).shape, dtype=np.uint8)
    else:
        group_min_or_max = np.empty_like(out, dtype=values.dtype)
        seen = np.zeros_like(out, dtype=np.uint8)

    # Sentinel for no valid values.
    out[:] = -1

    with nogil(numeric_object_t is not object):
        for i in range(N):
            lab = labels[i]
            if lab < 0:
                continue

            for j in range(K):
                if not skipna and seen[lab, j] and out[lab, j] == -1:
                    # Once we've hit an NA in this group there is no going back.
                    # seen[lab, j] distinguishes this locked state from the
                    # initial out[lab, j] == -1 sentinel that holds before any
                    # row of the group has been visited (GH#56903).
                    continue

                val = values[i, j]

                if uses_mask:
                    isna_entry = mask[i, j]
                else:
                    isna_entry = _treat_as_na(val, is_datetimelike)

                if isna_entry:
                    if not skipna:
                        # Lock the group to the NA sentinel; the guard above
                        # then keeps later non-NA values from overwriting it.
                        out[lab, j] = -1
                        seen[lab, j] = True
                    elif not seen[lab, j]:
                        out[lab, j] = -1
                else:
                    if not seen[lab, j]:
                        seen[lab, j] = True
                        group_min_or_max[lab, j] = val
                        out[lab, j] = i
                    elif compute_max:
                        if val > group_min_or_max[lab, j]:
                            group_min_or_max[lab, j] = val
                            out[lab, j] = i
                    else:
                        if val < group_min_or_max[lab, j]:
                            group_min_or_max[lab, j] = val
                            out[lab, j] = i


@cython.wraparound(False)
@cython.boundscheck(False)
cdef _group_max(
    numeric_t[:, ::1] out,
    int64_t[::1] counts,
    ndarray[numeric_t, ndim=2] values,
    const intp_t[::1] labels,
    Py_ssize_t min_count=-1,
    bint is_datetimelike=False,
    const uint8_t[:, :] mask=None,
    uint8_t[:, ::1] result_mask=None,
    bint skipna=True,
):
    """See group_min_max.__doc__"""
    group_min_max(
        out,
        counts,
        values,
        labels,
        min_count=min_count,
        is_datetimelike=is_datetimelike,
        compute_max=True,
        mask=mask,
        result_mask=result_mask,
        skipna=skipna,
    )


@cython.wraparound(False)
@cython.boundscheck(False)
cdef _group_min(
    numeric_t[:, ::1] out,
    int64_t[::1] counts,
    ndarray[numeric_t, ndim=2] values,
    const intp_t[::1] labels,
    Py_ssize_t min_count=-1,
    bint is_datetimelike=False,
    const uint8_t[:, :] mask=None,
    uint8_t[:, ::1] result_mask=None,
    bint skipna=True,
):
    """See group_min_max.__doc__"""
    group_min_max(
        out,
        counts,
        values,
        labels,
        min_count=min_count,
        is_datetimelike=is_datetimelike,
        compute_max=False,
        mask=mask,
        result_mask=result_mask,
        skipna=skipna,
    )


def group_last(
    ndarray out,
    int64_t[::1] counts,
    ndarray values,
    const intp_t[::1] labels,
    const uint8_t[:, :] mask,
    uint8_t[:, ::1] result_mask=None,
    Py_ssize_t min_count=-1,
    bint is_datetimelike=False,
    bint skipna=True,
) -> None:
    cdef int kind = dispatch_type_num(out)
    if kind == cnp.NPY_INT8:
        _group_last[int8_t](
            out, counts, values, labels, mask, result_mask, min_count, is_datetimelike,
            skipna,
        )
    elif kind == cnp.NPY_INT16:
        _group_last[int16_t](
            out, counts, values, labels, mask, result_mask, min_count, is_datetimelike,
            skipna,
        )
    elif kind == cnp.NPY_INT32:
        _group_last[int32_t](
            out, counts, values, labels, mask, result_mask, min_count, is_datetimelike,
            skipna,
        )
    elif kind == cnp.NPY_INT64:
        _group_last[int64_t](
            out, counts, values, labels, mask, result_mask, min_count, is_datetimelike,
            skipna,
        )
    elif kind == cnp.NPY_UINT8:
        _group_last[uint8_t](
            out, counts, values, labels, mask, result_mask, min_count, is_datetimelike,
            skipna,
        )
    elif kind == cnp.NPY_UINT16:
        _group_last[uint16_t](
            out, counts, values, labels, mask, result_mask, min_count, is_datetimelike,
            skipna,
        )
    elif kind == cnp.NPY_UINT32:
        _group_last[uint32_t](
            out, counts, values, labels, mask, result_mask, min_count, is_datetimelike,
            skipna,
        )
    elif kind == cnp.NPY_UINT64:
        _group_last[uint64_t](
            out, counts, values, labels, mask, result_mask, min_count, is_datetimelike,
            skipna,
        )
    elif kind == cnp.NPY_FLOAT32:
        _group_last[float32_t](
            out, counts, values, labels, mask, result_mask, min_count, is_datetimelike,
            skipna,
        )
    elif kind == cnp.NPY_FLOAT64:
        _group_last[float64_t](
            out, counts, values, labels, mask, result_mask, min_count, is_datetimelike,
            skipna,
        )
    elif kind == cnp.NPY_OBJECT:
        _group_last[object](
            out, counts, values, labels, mask, result_mask, min_count, is_datetimelike,
            skipna,
        )
    else:
        raise TypeError("No matching signature found")


def group_nth(
    ndarray out,
    int64_t[::1] counts,
    ndarray values,
    const intp_t[::1] labels,
    const uint8_t[:, :] mask,
    uint8_t[:, ::1] result_mask=None,
    int64_t min_count=-1,
    int64_t rank=1,
    bint is_datetimelike=False,
    bint skipna=True,
) -> None:
    cdef int kind = dispatch_type_num(out)
    if kind == cnp.NPY_INT8:
        _group_nth[int8_t](
            out, counts, values, labels, mask, result_mask, min_count, rank,
            is_datetimelike, skipna,
        )
    elif kind == cnp.NPY_INT16:
        _group_nth[int16_t](
            out, counts, values, labels, mask, result_mask, min_count, rank,
            is_datetimelike, skipna,
        )
    elif kind == cnp.NPY_INT32:
        _group_nth[int32_t](
            out, counts, values, labels, mask, result_mask, min_count, rank,
            is_datetimelike, skipna,
        )
    elif kind == cnp.NPY_INT64:
        _group_nth[int64_t](
            out, counts, values, labels, mask, result_mask, min_count, rank,
            is_datetimelike, skipna,
        )
    elif kind == cnp.NPY_UINT8:
        _group_nth[uint8_t](
            out, counts, values, labels, mask, result_mask, min_count, rank,
            is_datetimelike, skipna,
        )
    elif kind == cnp.NPY_UINT16:
        _group_nth[uint16_t](
            out, counts, values, labels, mask, result_mask, min_count, rank,
            is_datetimelike, skipna,
        )
    elif kind == cnp.NPY_UINT32:
        _group_nth[uint32_t](
            out, counts, values, labels, mask, result_mask, min_count, rank,
            is_datetimelike, skipna,
        )
    elif kind == cnp.NPY_UINT64:
        _group_nth[uint64_t](
            out, counts, values, labels, mask, result_mask, min_count, rank,
            is_datetimelike, skipna,
        )
    elif kind == cnp.NPY_FLOAT32:
        _group_nth[float32_t](
            out, counts, values, labels, mask, result_mask, min_count, rank,
            is_datetimelike, skipna,
        )
    elif kind == cnp.NPY_FLOAT64:
        _group_nth[float64_t](
            out, counts, values, labels, mask, result_mask, min_count, rank,
            is_datetimelike, skipna,
        )
    elif kind == cnp.NPY_OBJECT:
        _group_nth[object](
            out, counts, values, labels, mask, result_mask, min_count, rank,
            is_datetimelike, skipna,
        )
    else:
        raise TypeError("No matching signature found")


def group_idxmin_idxmax(
    intp_t[:, ::1] out,
    int64_t[::1] counts,
    ndarray values,
    const intp_t[::1] labels,
    Py_ssize_t min_count=-1,
    bint is_datetimelike=False,
    const uint8_t[:, :] mask=None,
    str name="idxmin",
    bint skipna=True,
    uint8_t[:, ::1] result_mask=None,
):
    cdef int kind = dispatch_type_num(values)
    if kind == cnp.NPY_INT8:
        _group_idxmin_idxmax[int8_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, name, skipna,
            result_mask,
        )
    elif kind == cnp.NPY_INT16:
        _group_idxmin_idxmax[int16_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, name, skipna,
            result_mask,
        )
    elif kind == cnp.NPY_INT32:
        _group_idxmin_idxmax[int32_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, name, skipna,
            result_mask,
        )
    elif kind == cnp.NPY_INT64:
        _group_idxmin_idxmax[int64_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, name, skipna,
            result_mask,
        )
    elif kind == cnp.NPY_UINT8:
        _group_idxmin_idxmax[uint8_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, name, skipna,
            result_mask,
        )
    elif kind == cnp.NPY_UINT16:
        _group_idxmin_idxmax[uint16_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, name, skipna,
            result_mask,
        )
    elif kind == cnp.NPY_UINT32:
        _group_idxmin_idxmax[uint32_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, name, skipna,
            result_mask,
        )
    elif kind == cnp.NPY_UINT64:
        _group_idxmin_idxmax[uint64_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, name, skipna,
            result_mask,
        )
    elif kind == cnp.NPY_FLOAT32:
        _group_idxmin_idxmax[float32_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, name, skipna,
            result_mask,
        )
    elif kind == cnp.NPY_FLOAT64:
        _group_idxmin_idxmax[float64_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, name, skipna,
            result_mask,
        )
    elif kind == cnp.NPY_OBJECT:
        _group_idxmin_idxmax[object](
            out, counts, values, labels, min_count, is_datetimelike, mask, name, skipna,
            result_mask,
        )
    else:
        raise TypeError("No matching signature found")


def group_max(
    ndarray out,
    int64_t[::1] counts,
    ndarray values,
    const intp_t[::1] labels,
    Py_ssize_t min_count=-1,
    bint is_datetimelike=False,
    const uint8_t[:, :] mask=None,
    uint8_t[:, ::1] result_mask=None,
    bint skipna=True,
) -> None:
    cdef int kind = dispatch_type_num(out)
    if kind == cnp.NPY_INT8:
        _group_max[int8_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, result_mask,
            skipna,
        )
    elif kind == cnp.NPY_INT16:
        _group_max[int16_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, result_mask,
            skipna,
        )
    elif kind == cnp.NPY_INT32:
        _group_max[int32_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, result_mask,
            skipna,
        )
    elif kind == cnp.NPY_INT64:
        _group_max[int64_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, result_mask,
            skipna,
        )
    elif kind == cnp.NPY_UINT8:
        _group_max[uint8_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, result_mask,
            skipna,
        )
    elif kind == cnp.NPY_UINT16:
        _group_max[uint16_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, result_mask,
            skipna,
        )
    elif kind == cnp.NPY_UINT32:
        _group_max[uint32_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, result_mask,
            skipna,
        )
    elif kind == cnp.NPY_UINT64:
        _group_max[uint64_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, result_mask,
            skipna,
        )
    elif kind == cnp.NPY_FLOAT32:
        _group_max[float32_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, result_mask,
            skipna,
        )
    elif kind == cnp.NPY_FLOAT64:
        _group_max[float64_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, result_mask,
            skipna,
        )
    else:
        raise TypeError("No matching signature found")


def group_min(
    ndarray out,
    int64_t[::1] counts,
    ndarray values,
    const intp_t[::1] labels,
    Py_ssize_t min_count=-1,
    bint is_datetimelike=False,
    const uint8_t[:, :] mask=None,
    uint8_t[:, ::1] result_mask=None,
    bint skipna=True,
) -> None:
    cdef int kind = dispatch_type_num(out)
    if kind == cnp.NPY_INT8:
        _group_min[int8_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, result_mask,
            skipna,
        )
    elif kind == cnp.NPY_INT16:
        _group_min[int16_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, result_mask,
            skipna,
        )
    elif kind == cnp.NPY_INT32:
        _group_min[int32_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, result_mask,
            skipna,
        )
    elif kind == cnp.NPY_INT64:
        _group_min[int64_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, result_mask,
            skipna,
        )
    elif kind == cnp.NPY_UINT8:
        _group_min[uint8_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, result_mask,
            skipna,
        )
    elif kind == cnp.NPY_UINT16:
        _group_min[uint16_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, result_mask,
            skipna,
        )
    elif kind == cnp.NPY_UINT32:
        _group_min[uint32_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, result_mask,
            skipna,
        )
    elif kind == cnp.NPY_UINT64:
        _group_min[uint64_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, result_mask,
            skipna,
        )
    elif kind == cnp.NPY_FLOAT32:
        _group_min[float32_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, result_mask,
            skipna,
        )
    elif kind == cnp.NPY_FLOAT64:
        _group_min[float64_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, result_mask,
            skipna,
        )
    else:
        raise TypeError("No matching signature found")
