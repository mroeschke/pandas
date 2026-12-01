cimport cython
from cython cimport (
    Py_ssize_t,
)
from libc.math cimport (
    NAN,
)
from libc.stdlib cimport (
    free,
    malloc,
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
    kth_smallest_c,
)

from pandas._libs.algos import (
    rank_1d,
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


@cython.boundscheck(False)
@cython.wraparound(False)
cdef _group_cumprod(
    int64float_t[:, ::1] out,
    ndarray[int64float_t, ndim=2] values,
    const intp_t[::1] labels,
    int ngroups,
    bint is_datetimelike,
    bint skipna=True,
    const uint8_t[:, :] mask=None,
    uint8_t[:, ::1] result_mask=None,
):
    """
    Cumulative product of columns of `values`, in row groups `labels`.

    Parameters
    ----------
    out : np.ndarray[np.float64, ndim=2]
        Array to store cumprod in.
    values : np.ndarray[np.float64, ndim=2]
        Values to take cumprod of.
    labels : np.ndarray[np.intp]
        Labels to group by.
    ngroups : int
        Number of groups, larger than all entries of `labels`.
    is_datetimelike : bool
        Always false, `values` is never datetime-like.
    skipna : bool
        If true, ignore nans in `values`.
    mask : np.ndarray[uint8], optional
        Mask of values
    result_mask : np.ndarray[int8], optional
        Mask of out array

    Notes
    -----
    This method modifies the `out` parameter, rather than returning an object.
    """
    cdef:
        Py_ssize_t i, j, N, K
        int64float_t val, na_val
        int64float_t[:, ::1] accum
        intp_t lab
        uint8_t[:, ::1] accum_mask
        bint isna_entry, isna_prev = False
        bint uses_mask = mask is not None

    N, K = (<object>values).shape
    accum = np.ones((ngroups, K), dtype=(<object>values).dtype)
    na_val = _get_na_val(<int64float_t>0, is_datetimelike)
    accum_mask = np.zeros((ngroups, K), dtype="uint8")

    with nogil:
        for i in range(N):
            lab = labels[i]

            if uses_mask and lab < 0:
                result_mask[i, :] = True
                out[i, :] = 0
                continue
            elif lab < 0:
                continue
            for j in range(K):
                val = values[i, j]

                if uses_mask:
                    isna_entry = mask[i, j]
                else:
                    isna_entry = _treat_as_na(val, False)

                if not isna_entry:
                    isna_prev = accum_mask[lab, j]
                    if isna_prev:
                        out[i, j] = na_val
                        if uses_mask:
                            result_mask[i, j] = True

                    else:
                        if int64float_t is int64_t:
                            # Use uint64_t to avoid UB on signed integer overflow.
                            accum[lab, j] = <int64_t>(<uint64_t>accum[lab, j] *
                                                      <uint64_t>val)
                        else:
                            accum[lab, j] *= val
                        out[i, j] = accum[lab, j]

                else:
                    if uses_mask:
                        result_mask[i, j] = True
                        out[i, j] = 0
                    else:
                        out[i, j] = na_val

                    if not skipna:
                        accum[lab, j] = na_val
                        accum_mask[lab, j] = True


@cython.boundscheck(False)
@cython.wraparound(False)
cdef _group_cumsum(
    int64float_t[:, ::1] out,
    ndarray[int64float_t, ndim=2] values,
    const intp_t[::1] labels,
    int ngroups,
    bint is_datetimelike,
    bint skipna=True,
    const uint8_t[:, :] mask=None,
    uint8_t[:, ::1] result_mask=None,
):
    """
    Cumulative sum of columns of `values`, in row groups `labels`.

    Parameters
    ----------
    out : np.ndarray[ndim=2]
        Array to store cumsum in.
    values : np.ndarray[ndim=2]
        Values to take cumsum of.
    labels : np.ndarray[np.intp]
        Labels to group by.
    ngroups : int
        Number of groups, larger than all entries of `labels`.
    is_datetimelike : bool
        True if `values` contains datetime-like entries.
    skipna : bool
        If true, ignore nans in `values`.
    mask : np.ndarray[uint8], optional
        Mask of values
    result_mask : np.ndarray[int8], optional
        Mask of out array

    Notes
    -----
    This method modifies the `out` parameter, rather than returning an object.
    """
    cdef:
        Py_ssize_t i, j, N, K
        int64float_t val, y, t, na_val
        int64float_t[:, ::1] accum, compensation
        uint8_t[:, ::1] accum_mask
        intp_t lab
        bint isna_entry, isna_prev = False
        bint uses_mask = mask is not None

    N, K = (<object>values).shape

    if uses_mask:
        accum_mask = np.zeros((ngroups, K), dtype="uint8")

    accum = np.zeros((ngroups, K), dtype=np.asarray(values).dtype)
    compensation = np.zeros((ngroups, K), dtype=np.asarray(values).dtype)

    na_val = _get_na_val(<int64float_t>0, is_datetimelike)

    with nogil:
        for i in range(N):
            lab = labels[i]

            if uses_mask and lab < 0:
                # GH#58811
                result_mask[i, :] = True
                out[i, :] = 0
                continue
            elif lab < 0:
                continue

            for j in range(K):
                val = values[i, j]

                if uses_mask:
                    isna_entry = mask[i, j]
                else:
                    isna_entry = _treat_as_na(val, is_datetimelike)

                if not skipna:
                    if uses_mask:
                        isna_prev = accum_mask[lab, j]
                    else:
                        isna_prev = _treat_as_na(accum[lab, j], is_datetimelike)

                    if isna_prev:
                        if uses_mask:
                            result_mask[i, j] = True
                            # Be deterministic, out was initialized as empty
                            out[i, j] = 0
                        else:
                            out[i, j] = na_val
                        continue

                if isna_entry:

                    if uses_mask:
                        result_mask[i, j] = True
                        # Be deterministic, out was initialized as empty
                        out[i, j] = 0
                    else:
                        out[i, j] = na_val

                    if not skipna:
                        if uses_mask:
                            accum_mask[lab, j] = True
                        else:
                            accum[lab, j] = na_val

                else:
                    # For floats, use Kahan summation to reduce floating-point
                    # error (https://en.wikipedia.org/wiki/Kahan_summation_algorithm)
                    if int64float_t == float32_t or int64float_t == float64_t:
                        y = val - compensation[lab, j]
                        t = accum[lab, j] + y
                        compensation[lab, j] = t - accum[lab, j] - y
                    else:
                        t = val + accum[lab, j]

                    accum[lab, j] = t
                    out[i, j] = t


@cython.boundscheck(False)
@cython.wraparound(False)
def group_shift_indexer(
    int64_t[::1] out,
    const intp_t[::1] labels,
    int ngroups,
    int periods,
) -> None:
    cdef:
        Py_ssize_t N, i, ii, lab
        int offset = 0, sign
        int64_t idxer, idxer_slot
        int64_t[::1] label_seen = np.zeros(ngroups, dtype=np.int64)
        int64_t[:, ::1] label_indexer

    N, = (<object>labels).shape

    if periods < 0:
        periods = -periods
        offset = N - 1
        sign = -1
    elif periods > 0:
        offset = 0
        sign = 1

    if periods == 0:
        with nogil:
            for i in range(N):
                if labels[i] == -1:
                    out[i] = -1
                else:
                    out[i] = i
    else:
        # array of each previous indexer seen
        label_indexer = np.zeros((ngroups, periods), dtype=np.int64)
        with nogil:
            for i in range(N):
                # reverse iterator if shifting backwards
                ii = offset + sign * i
                lab = labels[ii]

                # Skip null keys
                if lab == -1:
                    out[ii] = -1
                    continue

                label_seen[lab] += 1

                idxer_slot = label_seen[lab] % periods
                idxer = label_indexer[lab, idxer_slot]

                if label_seen[lab] > periods:
                    out[ii] = idxer
                else:
                    out[ii] = -1

                label_indexer[lab, idxer_slot] = ii


@cython.wraparound(False)
@cython.boundscheck(False)
def group_fillna_indexer(
    Py_ssize_t[::1] out,
    const intp_t[::1] labels,
    const uint8_t[:] mask,
    int64_t limit,
    bint compute_ffill,
    int ngroups,
) -> None:
    """
    Indexes how to fill values forwards or backwards within a group.

    Parameters
    ----------
    out : np.ndarray[np.intp]
        Values into which this method will write its results.
    labels : np.ndarray[np.intp]
        Array containing unique label for each group, with its ordering
        matching up to the corresponding record in `values`.
    mask : np.ndarray[np.uint8]
        Indicating whether a value is na or not.
    limit : int64_t
        Consecutive values to fill before stopping, or -1 for no limit.
    compute_ffill : bint
        Whether to compute ffill or bfill.
    ngroups : int
        Number of groups, larger than all entries of `labels`.

    Notes
    -----
    This method modifies the `out` parameter rather than returning an object
    """
    cdef:
        Py_ssize_t idx, N = len(out)
        intp_t label
        intp_t[::1] last = -1 * np.ones(ngroups, dtype=np.intp)
        intp_t[::1] fill_count = np.zeros(ngroups, dtype=np.intp)

    # Make sure all arrays are the same size
    assert N == len(labels) == len(mask)

    with nogil:
        # Can't use for loop with +/- step
        # https://github.com/cython/cython/issues/1106
        idx = 0 if compute_ffill else N-1
        for _ in range(N):
            label = labels[idx]
            if label == -1:  # na-group gets na-values
                out[idx] = -1
            elif mask[idx] == 1:  # is missing
                # Stop filling once we've hit the limit
                if limit != -1 and fill_count[label] >= limit:
                    out[idx] = -1
                else:
                    out[idx] = last[label]
                    fill_count[label] += 1
            else:
                fill_count[label] = 0  # reset items when not missing
                last[label] = idx
                out[idx] = idx

            if compute_ffill:
                idx += 1
            else:
                idx -= 1


@cython.boundscheck(False)
@cython.wraparound(False)
cdef _group_quantile(
    float64_t[:, ::1] out,
    ndarray[numeric_t, ndim=1] values,
    const intp_t[::1] labels,
    const uint8_t[:] mask,
    const float64_t[:] qs,
    const int64_t[::1] starts,
    const int64_t[::1] ends,
    str interpolation,
    uint8_t[:, ::1] result_mask,
    bint is_datetimelike,
):
    """
    Calculate the quantile per group.

    Parameters
    ----------
    out : np.ndarray[np.float64, ndim=2]
        Array of aggregated values that will be written to.
    values : np.ndarray
        Array containing the values to apply the function against.
    labels : ndarray[np.intp]
        Array containing the unique group labels.
    qs : ndarray[float64_t]
        The quantile values to search for.
    starts : ndarray[int64]
        Positions at which each group begins.
    ends : ndarray[int64]
        Positions at which each group ends.
    interpolation : {'linear', 'lower', 'highest', 'nearest', 'midpoint'}
    result_mask : ndarray[bool, ndim=2] or None
    is_datetimelike : bool
        Whether int64 values represent datetime64-like values.

    Notes
    -----
    Rather than explicitly returning a value, this function modifies the
    provided `out` parameter.

    Uses kth_smallest_c (an O(n) quickselect) rather than a full O(n log n)
    argsort. NAs are pre-filtered into a temporary buffer so datetimelike
    NaT-ordering and float NaN comparisons are never an issue.
    """
    cdef:
        Py_ssize_t i, N = len(labels), ngroups, non_na_sz, k, nqs
        Py_ssize_t idx = 0
        Py_ssize_t grp_size
        InterpolationEnumType interp
        float64_t q_val, q_idx, frac, val, next_val
        bint uses_result_mask = result_mask is not None
        Py_ssize_t start, end
        numeric_t* tmp
        Py_ssize_t j

    assert values.shape[0] == N
    assert starts is not None
    assert ends is not None
    assert len(starts) == len(ends)

    inter_methods = {
        "linear": INTERPOLATION_LINEAR,
        "lower": INTERPOLATION_LOWER,
        "higher": INTERPOLATION_HIGHER,
        "nearest": INTERPOLATION_NEAREST,
        "midpoint": INTERPOLATION_MIDPOINT,
    }
    interp = inter_methods[interpolation]

    nqs = len(qs)
    ngroups = len(out)

    with nogil:
        for i in range(ngroups):
            start = starts[i]
            end = ends[i]

            # Count non-NA elements in this group using direct indexing
            # (avoids memoryview slicing, which is not nogil-safe). A float
            # NaN that is not flagged by ``mask`` (e.g. a non-null NaN in a
            # pyarrow/masked float array, GH#64330) must be treated as NA too:
            # it would corrupt kth_smallest_c's ordering comparisons below.
            grp_size = end - start
            non_na_sz = 0
            for j in range(grp_size):
                if mask[start + j] == 0:
                    if numeric_t is float32_t or numeric_t is float64_t:
                        if values[start + j] != values[start + j]:
                            continue
                    non_na_sz += 1

            if non_na_sz == 0:
                for k in range(nqs):
                    if uses_result_mask:
                        result_mask[i, k] = 1
                    else:
                        out[i, k] = NaN
            else:
                # Copy non-NA values into a temporary mutable buffer. NAs are
                # pre-filtered (using the same condition as the count above) so
                # that kth_smallest_c's comparisons are always valid (no NaN/NaT
                # values), meaning is_datetimelike needs no special handling.
                tmp = <numeric_t*>malloc(non_na_sz * sizeof(numeric_t))
                if tmp is NULL:
                    raise MemoryError()

                j = 0
                for k in range(grp_size):
                    if mask[start + k] == 0:
                        if numeric_t is float32_t or numeric_t is float64_t:
                            if values[start + k] != values[start + k]:
                                continue
                        tmp[j] = values[start + k]
                        j += 1

                for k in range(nqs):
                    q_val = qs[k]

                    # Calculate where to retrieve the desired value.
                    # Casting to int will intentionally truncate result.
                    idx = <int64_t>(q_val * <float64_t>(non_na_sz - 1))

                    # kth_smallest_c is an in-place O(n) quickselect: it
                    # rearranges tmp so that tmp[idx] holds the idx-th
                    # smallest element. Calling it again for a different
                    # index on the same (now partially-sorted) buffer is
                    # always correct because quickselect is correct on any
                    # permutation of the values.
                    val = kth_smallest_c(tmp, idx, non_na_sz)

                    # If requested quantile falls evenly on a particular
                    # index then write that index's value out. Otherwise
                    # interpolate.
                    q_idx = q_val * (non_na_sz - 1)
                    frac = q_idx % 1

                    if frac == 0.0 or interp == INTERPOLATION_LOWER:
                        out[i, k] = val
                    else:
                        # After the previous partition,
                        # tmp[idx+1..non_na_sz-1] are all >= tmp[idx], so
                        # kth_smallest_c correctly finds their minimum (the
                        # (idx+1)-th order statistic).
                        next_val = kth_smallest_c(tmp, idx + 1, non_na_sz)
                        if interp == INTERPOLATION_LINEAR:
                            out[i, k] = val + (next_val - val) * frac
                        elif interp == INTERPOLATION_HIGHER:
                            out[i, k] = next_val
                        elif interp == INTERPOLATION_MIDPOINT:
                            out[i, k] = (val + next_val) / 2.0
                        elif interp == INTERPOLATION_NEAREST:
                            if frac > .5 or (frac == .5 and idx % 2 == 1):
                                # If quantile lies in the middle of two
                                # indexes, take the even index, as np.quantile
                                out[i, k] = next_val
                            else:
                                out[i, k] = val

                free(tmp)


@cython.boundscheck(False)
@cython.wraparound(False)
cdef _group_rank(
    float64_t[:, ::1] out,
    ndarray[numeric_object_t, ndim=2] values,
    const intp_t[::1] labels,
    int ngroups,
    bint is_datetimelike,
    str ties_method="average",
    bint ascending=True,
    bint pct=False,
    str na_option="keep",
    const uint8_t[:, :] mask=None,
):
    """
    Provides the rank of values within each group.

    Parameters
    ----------
    out : np.ndarray[np.float64, ndim=2]
        Values to which this method will write its results.
    values : np.ndarray of numeric_object_t values to be ranked
    labels : np.ndarray[np.intp]
        Array containing unique label for each group, with its ordering
        matching up to the corresponding record in `values`
    ngroups : int
        This parameter is not used, is needed to match signatures of other
        groupby functions.
    is_datetimelike : bool
        True if `values` contains datetime-like entries.
    ties_method : {'average', 'min', 'max', 'first', 'dense'}, default 'average'
        * average: average rank of group
        * min: lowest rank in group
        * max: highest rank in group
        * first: ranks assigned in order they appear in the array
        * dense: like 'min', but rank always increases by 1 between groups
    ascending : bool, default True
        False for ranks by high (1) to low (N)
        na_option : {'keep', 'top', 'bottom'}, default 'keep'
    pct : bool, default False
        Compute percentage rank of data within each group
    na_option : {'keep', 'top', 'bottom'}, default 'keep'
        * keep: leave NA values where they are
        * top: smallest rank if ascending
        * bottom: smallest rank if descending
    mask : np.ndarray[bool] or None, default None

    Notes
    -----
    This method modifies the `out` parameter rather than returning an object
    """
    cdef:
        Py_ssize_t i, k, N
        ndarray[float64_t, ndim=1] result
        const uint8_t[:] sub_mask

    N = values.shape[1]

    for k in range(N):
        if mask is None:
            sub_mask = None
        else:
            sub_mask = mask[:, k]

        result = rank_1d(
            values=values[:, k],
            labels=labels,
            is_datetimelike=is_datetimelike,
            ties_method=ties_method,
            ascending=ascending,
            pct=pct,
            na_option=na_option,
            mask=sub_mask,
        )
        for i in range(len(result)):
            if labels[i] >= 0:
                out[i, k] = result[i]


@cython.boundscheck(False)
@cython.wraparound(False)
cdef group_cummin_max(
    numeric_t[:, ::1] out,
    ndarray[numeric_t, ndim=2] values,
    const uint8_t[:, :] mask,
    uint8_t[:, ::1] result_mask,
    const intp_t[::1] labels,
    int ngroups,
    bint is_datetimelike,
    bint skipna,
    bint compute_max,
):
    """
    Cumulative minimum/maximum of columns of `values`, in row groups `labels`.

    Parameters
    ----------
    out : np.ndarray[numeric_t, ndim=2]
        Array to store cummin/max in.
    values : np.ndarray[numeric_t, ndim=2]
        Values to take cummin/max of.
    mask : np.ndarray[bool] or None
        If not None, indices represent missing values,
        otherwise the mask will not be used
    result_mask : ndarray[bool, ndim=2], optional
        If not None, these specify locations in the output that are NA.
        Modified in-place.
    labels : np.ndarray[np.intp]
        Labels to group by.
    ngroups : int
        Number of groups, larger than all entries of `labels`.
    is_datetimelike : bool
        True if `values` contains datetime-like entries.
    skipna : bool
        If True, ignore nans in `values`.
    compute_max : bool
        True if cumulative maximum should be computed, False
        if cumulative minimum should be computed

    Notes
    -----
    This method modifies the `out` parameter, rather than returning an object.
    """
    cdef:
        numeric_t[:, ::1] accum
        Py_ssize_t i, j, N, K
        numeric_t val, mval, na_val
        uint8_t[:, ::1] seen_na
        intp_t lab
        bint na_possible
        bint uses_mask = mask is not None
        bint isna_entry

    accum = np.empty((ngroups, (<object>values).shape[1]), dtype=values.dtype)
    accum[:] = _get_min_or_max(<numeric_t>0, compute_max, is_datetimelike)

    na_val = _get_na_val(<numeric_t>0, is_datetimelike)

    if uses_mask:
        na_possible = True
        # Will never be used, just to avoid uninitialized warning
        na_val = 0
    elif numeric_t is float64_t or numeric_t is float32_t:
        na_possible = True
    elif is_datetimelike:
        na_possible = True
    else:
        # Will never be used, just to avoid uninitialized warning
        na_possible = False

    if na_possible:
        seen_na = np.zeros((<object>accum).shape, dtype=np.uint8)

    N, K = (<object>values).shape
    with nogil:
        for i in range(N):
            lab = labels[i]
            if uses_mask and lab < 0:
                result_mask[i, :] = True
                out[i, :] = 0
                continue
            elif lab < 0:
                continue
            for j in range(K):

                if not skipna and na_possible and seen_na[lab, j]:
                    if uses_mask:
                        result_mask[i, j] = 1
                        # Set to 0 ensures that we are deterministic and can
                        #  downcast if appropriate
                        out[i, j] = 0

                    else:
                        out[i, j] = na_val
                else:
                    val = values[i, j]

                    if uses_mask:
                        isna_entry = mask[i, j]
                    else:
                        isna_entry = _treat_as_na(val, is_datetimelike)

                    if not isna_entry:
                        mval = accum[lab, j]
                        if (
                            numeric_t is float32_t or numeric_t is float64_t
                        ) and val != val:
                            # unmasked NaN propagates like numpy, GH#59106
                            accum[lab, j] = mval = val
                        elif compute_max:
                            if val > mval:
                                accum[lab, j] = mval = val
                        else:
                            if val < mval:
                                accum[lab, j] = mval = val
                        out[i, j] = mval
                    else:
                        seen_na[lab, j] = 1
                        out[i, j] = val


@cython.boundscheck(False)
@cython.wraparound(False)
cdef _group_cummin(
    numeric_t[:, ::1] out,
    ndarray[numeric_t, ndim=2] values,
    const intp_t[::1] labels,
    int ngroups,
    bint is_datetimelike,
    const uint8_t[:, :] mask=None,
    uint8_t[:, ::1] result_mask=None,
    bint skipna=True,
):
    """See group_cummin_max.__doc__"""
    group_cummin_max(
        out=out,
        values=values,
        mask=mask,
        result_mask=result_mask,
        labels=labels,
        ngroups=ngroups,
        is_datetimelike=is_datetimelike,
        skipna=skipna,
        compute_max=False,
    )


@cython.boundscheck(False)
@cython.wraparound(False)
cdef _group_cummax(
    numeric_t[:, ::1] out,
    ndarray[numeric_t, ndim=2] values,
    const intp_t[::1] labels,
    int ngroups,
    bint is_datetimelike,
    const uint8_t[:, :] mask=None,
    uint8_t[:, ::1] result_mask=None,
    bint skipna=True,
):
    """See group_cummin_max.__doc__"""
    group_cummin_max(
        out=out,
        values=values,
        mask=mask,
        result_mask=result_mask,
        labels=labels,
        ngroups=ngroups,
        is_datetimelike=is_datetimelike,
        skipna=skipna,
        compute_max=True,
    )


def group_cumprod(
    ndarray out,
    ndarray values,
    const intp_t[::1] labels,
    int ngroups,
    bint is_datetimelike,
    bint skipna=True,
    const uint8_t[:, :] mask=None,
    uint8_t[:, ::1] result_mask=None,
) -> None:
    cdef int kind = dispatch_type_num(out)
    if kind == cnp.NPY_INT64:
        _group_cumprod[int64_t](
            out, values, labels, ngroups, is_datetimelike, skipna, mask, result_mask,
        )
    elif kind == cnp.NPY_UINT64:
        _group_cumprod[uint64_t](
            out, values, labels, ngroups, is_datetimelike, skipna, mask, result_mask,
        )
    elif kind == cnp.NPY_FLOAT32:
        _group_cumprod[float32_t](
            out, values, labels, ngroups, is_datetimelike, skipna, mask, result_mask,
        )
    elif kind == cnp.NPY_FLOAT64:
        _group_cumprod[float64_t](
            out, values, labels, ngroups, is_datetimelike, skipna, mask, result_mask,
        )
    else:
        raise TypeError("No matching signature found")


def group_cumsum(
    ndarray out,
    ndarray values,
    const intp_t[::1] labels,
    int ngroups,
    bint is_datetimelike,
    bint skipna=True,
    const uint8_t[:, :] mask=None,
    uint8_t[:, ::1] result_mask=None,
) -> None:
    cdef int kind = dispatch_type_num(out)
    if kind == cnp.NPY_INT64:
        _group_cumsum[int64_t](
            out, values, labels, ngroups, is_datetimelike, skipna, mask, result_mask,
        )
    elif kind == cnp.NPY_UINT64:
        _group_cumsum[uint64_t](
            out, values, labels, ngroups, is_datetimelike, skipna, mask, result_mask,
        )
    elif kind == cnp.NPY_FLOAT32:
        _group_cumsum[float32_t](
            out, values, labels, ngroups, is_datetimelike, skipna, mask, result_mask,
        )
    elif kind == cnp.NPY_FLOAT64:
        _group_cumsum[float64_t](
            out, values, labels, ngroups, is_datetimelike, skipna, mask, result_mask,
        )
    else:
        raise TypeError("No matching signature found")


def group_quantile(
    float64_t[:, ::1] out,
    ndarray values,
    const intp_t[::1] labels,
    const uint8_t[:] mask,
    const float64_t[:] qs,
    const int64_t[::1] starts,
    const int64_t[::1] ends,
    str interpolation,
    uint8_t[:, ::1] result_mask,
    bint is_datetimelike,
) -> None:
    if any(not (0 <= q <= 1) for q in qs):
        wrong = [x for x in qs if not (0 <= x <= 1)][0]
        raise ValueError(
            f"Each 'q' must be between 0 and 1. Got '{wrong}' instead"
        )
    cdef int kind = dispatch_type_num(values)
    if kind == cnp.NPY_INT8:
        _group_quantile[int8_t](
            out, values, labels, mask, qs, starts, ends, interpolation, result_mask,
            is_datetimelike,
        )
    elif kind == cnp.NPY_INT16:
        _group_quantile[int16_t](
            out, values, labels, mask, qs, starts, ends, interpolation, result_mask,
            is_datetimelike,
        )
    elif kind == cnp.NPY_INT32:
        _group_quantile[int32_t](
            out, values, labels, mask, qs, starts, ends, interpolation, result_mask,
            is_datetimelike,
        )
    elif kind == cnp.NPY_INT64:
        _group_quantile[int64_t](
            out, values, labels, mask, qs, starts, ends, interpolation, result_mask,
            is_datetimelike,
        )
    elif kind == cnp.NPY_UINT8:
        _group_quantile[uint8_t](
            out, values, labels, mask, qs, starts, ends, interpolation, result_mask,
            is_datetimelike,
        )
    elif kind == cnp.NPY_UINT16:
        _group_quantile[uint16_t](
            out, values, labels, mask, qs, starts, ends, interpolation, result_mask,
            is_datetimelike,
        )
    elif kind == cnp.NPY_UINT32:
        _group_quantile[uint32_t](
            out, values, labels, mask, qs, starts, ends, interpolation, result_mask,
            is_datetimelike,
        )
    elif kind == cnp.NPY_UINT64:
        _group_quantile[uint64_t](
            out, values, labels, mask, qs, starts, ends, interpolation, result_mask,
            is_datetimelike,
        )
    elif kind == cnp.NPY_FLOAT32:
        _group_quantile[float32_t](
            out, values, labels, mask, qs, starts, ends, interpolation, result_mask,
            is_datetimelike,
        )
    elif kind == cnp.NPY_FLOAT64:
        _group_quantile[float64_t](
            out, values, labels, mask, qs, starts, ends, interpolation, result_mask,
            is_datetimelike,
        )
    else:
        raise TypeError("No matching signature found")


def group_rank(
    float64_t[:, ::1] out,
    ndarray values,
    const intp_t[::1] labels,
    int ngroups,
    bint is_datetimelike,
    str ties_method="average",
    bint ascending=True,
    bint pct=False,
    str na_option="keep",
    const uint8_t[:, :] mask=None,
) -> None:
    cdef int kind = dispatch_type_num(values)
    if kind == cnp.NPY_INT8:
        _group_rank[int8_t](
            out, values, labels, ngroups, is_datetimelike, ties_method, ascending, pct,
            na_option, mask,
        )
    elif kind == cnp.NPY_INT16:
        _group_rank[int16_t](
            out, values, labels, ngroups, is_datetimelike, ties_method, ascending, pct,
            na_option, mask,
        )
    elif kind == cnp.NPY_INT32:
        _group_rank[int32_t](
            out, values, labels, ngroups, is_datetimelike, ties_method, ascending, pct,
            na_option, mask,
        )
    elif kind == cnp.NPY_INT64:
        _group_rank[int64_t](
            out, values, labels, ngroups, is_datetimelike, ties_method, ascending, pct,
            na_option, mask,
        )
    elif kind == cnp.NPY_UINT8:
        _group_rank[uint8_t](
            out, values, labels, ngroups, is_datetimelike, ties_method, ascending, pct,
            na_option, mask,
        )
    elif kind == cnp.NPY_UINT16:
        _group_rank[uint16_t](
            out, values, labels, ngroups, is_datetimelike, ties_method, ascending, pct,
            na_option, mask,
        )
    elif kind == cnp.NPY_UINT32:
        _group_rank[uint32_t](
            out, values, labels, ngroups, is_datetimelike, ties_method, ascending, pct,
            na_option, mask,
        )
    elif kind == cnp.NPY_UINT64:
        _group_rank[uint64_t](
            out, values, labels, ngroups, is_datetimelike, ties_method, ascending, pct,
            na_option, mask,
        )
    elif kind == cnp.NPY_FLOAT32:
        _group_rank[float32_t](
            out, values, labels, ngroups, is_datetimelike, ties_method, ascending, pct,
            na_option, mask,
        )
    elif kind == cnp.NPY_FLOAT64:
        _group_rank[float64_t](
            out, values, labels, ngroups, is_datetimelike, ties_method, ascending, pct,
            na_option, mask,
        )
    elif kind == cnp.NPY_OBJECT:
        _group_rank[object](
            out, values, labels, ngroups, is_datetimelike, ties_method, ascending, pct,
            na_option, mask,
        )
    else:
        raise TypeError("No matching signature found")


def group_cummin(
    ndarray out,
    ndarray values,
    const intp_t[::1] labels,
    int ngroups,
    bint is_datetimelike,
    const uint8_t[:, :] mask=None,
    uint8_t[:, ::1] result_mask=None,
    bint skipna=True,
) -> None:
    cdef int kind = dispatch_type_num(out)
    if kind == cnp.NPY_INT8:
        _group_cummin[int8_t](
            out, values, labels, ngroups, is_datetimelike, mask, result_mask, skipna,
        )
    elif kind == cnp.NPY_INT16:
        _group_cummin[int16_t](
            out, values, labels, ngroups, is_datetimelike, mask, result_mask, skipna,
        )
    elif kind == cnp.NPY_INT32:
        _group_cummin[int32_t](
            out, values, labels, ngroups, is_datetimelike, mask, result_mask, skipna,
        )
    elif kind == cnp.NPY_INT64:
        _group_cummin[int64_t](
            out, values, labels, ngroups, is_datetimelike, mask, result_mask, skipna,
        )
    elif kind == cnp.NPY_UINT8:
        _group_cummin[uint8_t](
            out, values, labels, ngroups, is_datetimelike, mask, result_mask, skipna,
        )
    elif kind == cnp.NPY_UINT16:
        _group_cummin[uint16_t](
            out, values, labels, ngroups, is_datetimelike, mask, result_mask, skipna,
        )
    elif kind == cnp.NPY_UINT32:
        _group_cummin[uint32_t](
            out, values, labels, ngroups, is_datetimelike, mask, result_mask, skipna,
        )
    elif kind == cnp.NPY_UINT64:
        _group_cummin[uint64_t](
            out, values, labels, ngroups, is_datetimelike, mask, result_mask, skipna,
        )
    elif kind == cnp.NPY_FLOAT32:
        _group_cummin[float32_t](
            out, values, labels, ngroups, is_datetimelike, mask, result_mask, skipna,
        )
    elif kind == cnp.NPY_FLOAT64:
        _group_cummin[float64_t](
            out, values, labels, ngroups, is_datetimelike, mask, result_mask, skipna,
        )
    else:
        raise TypeError("No matching signature found")


def group_cummax(
    ndarray out,
    ndarray values,
    const intp_t[::1] labels,
    int ngroups,
    bint is_datetimelike,
    const uint8_t[:, :] mask=None,
    uint8_t[:, ::1] result_mask=None,
    bint skipna=True,
) -> None:
    cdef int kind = dispatch_type_num(out)
    if kind == cnp.NPY_INT8:
        _group_cummax[int8_t](
            out, values, labels, ngroups, is_datetimelike, mask, result_mask, skipna,
        )
    elif kind == cnp.NPY_INT16:
        _group_cummax[int16_t](
            out, values, labels, ngroups, is_datetimelike, mask, result_mask, skipna,
        )
    elif kind == cnp.NPY_INT32:
        _group_cummax[int32_t](
            out, values, labels, ngroups, is_datetimelike, mask, result_mask, skipna,
        )
    elif kind == cnp.NPY_INT64:
        _group_cummax[int64_t](
            out, values, labels, ngroups, is_datetimelike, mask, result_mask, skipna,
        )
    elif kind == cnp.NPY_UINT8:
        _group_cummax[uint8_t](
            out, values, labels, ngroups, is_datetimelike, mask, result_mask, skipna,
        )
    elif kind == cnp.NPY_UINT16:
        _group_cummax[uint16_t](
            out, values, labels, ngroups, is_datetimelike, mask, result_mask, skipna,
        )
    elif kind == cnp.NPY_UINT32:
        _group_cummax[uint32_t](
            out, values, labels, ngroups, is_datetimelike, mask, result_mask, skipna,
        )
    elif kind == cnp.NPY_UINT64:
        _group_cummax[uint64_t](
            out, values, labels, ngroups, is_datetimelike, mask, result_mask, skipna,
        )
    elif kind == cnp.NPY_FLOAT32:
        _group_cummax[float32_t](
            out, values, labels, ngroups, is_datetimelike, mask, result_mask, skipna,
        )
    elif kind == cnp.NPY_FLOAT64:
        _group_cummax[float64_t](
            out, values, labels, ngroups, is_datetimelike, mask, result_mask, skipna,
        )
    else:
        raise TypeError("No matching signature found")
