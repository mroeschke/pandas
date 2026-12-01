cimport cython
from cython cimport (
    Py_ssize_t,
    floating,
)
from libc.math cimport (
    NAN,
    isfinite,
    sqrt,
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
    int64_t,
    intp_t,
    ndarray,
    uint8_t,
    uint64_t,
)

cnp.import_array()

from pandas._libs cimport util
from pandas._libs.algos cimport (
    calc_kurt,
    calc_skew,
    calc_var,
    get_rank_nan_fill_val,
    kth_smallest_c,
    moments_add_value,
)

from pandas._libs.algos import (
    groupsort_indexer,
)
from pandas._libs.algos_take import (
    take_2d_axis1_bool_bool,
    take_2d_axis1_float64_float64,
)

from pandas._libs.dtypes cimport (
    numeric_object_complex_t,
    numeric_object_t,
    numeric_t,
)
from pandas._libs.missing cimport checknull
from pandas._libs.portable cimport checked_add
from pandas._libs.util cimport dispatch_type_num

from pandas._libs.tslibs.np_datetime import OutOfBoundsTimedelta


cdef int64_t NPY_NAT = util.get_nat()

cdef float64_t NaN = <float64_t>np.nan

cdef enum InterpolationEnumType:
    INTERPOLATION_LINEAR,
    INTERPOLATION_LOWER,
    INTERPOLATION_HIGHER,
    INTERPOLATION_NEAREST,
    INTERPOLATION_MIDPOINT

include "groupby_common.pxi"


cdef float64_t median_linear_mask(
    float64_t* a,
    int n,
    uint8_t* mask,
    bint skipna=True
) noexcept nogil:
    cdef:
        int i, j, na_count = 0
        float64_t* tmp
        float64_t result

    if n == 0:
        return NaN

    # count NAs
    for i in range(n):
        if mask[i]:
            na_count += 1

    if na_count:
        if na_count == n or not skipna:
            return NaN

        tmp = <float64_t*>malloc((n - na_count) * sizeof(float64_t))
        if tmp is NULL:
            raise MemoryError()

        j = 0
        for i in range(n):
            if not mask[i]:
                tmp[j] = a[i]
                j += 1

        a = tmp
        n -= na_count

    result = calc_median_linear(a, n)

    if na_count:
        free(a)

    return result


cdef float64_t median_linear(
    float64_t* a,
    int n,
    bint is_datetimelike=False,
    bint skipna=True,
) noexcept nogil:
    cdef:
        int i, j, na_count = 0
        float64_t* tmp
        float64_t result

    if n == 0:
        return NaN

    # count NAs
    if is_datetimelike:
        for i in range(n):
            if a[i] == NPY_NAT:
                na_count += 1
    else:
        for i in range(n):
            if a[i] != a[i]:
                na_count += 1

    if na_count:
        if na_count == n or not skipna:
            return NaN

        tmp = <float64_t*>malloc((n - na_count) * sizeof(float64_t))
        if tmp is NULL:
            raise MemoryError()

        j = 0
        if is_datetimelike:
            for i in range(n):
                if a[i] != NPY_NAT:
                    tmp[j] = a[i]
                    j += 1
        else:
            for i in range(n):
                if a[i] == a[i]:
                    tmp[j] = a[i]
                    j += 1

        a = tmp
        n -= na_count

    result = calc_median_linear(a, n)

    if na_count:
        free(a)

    return result


cdef float64_t calc_median_linear(float64_t* a, int n) noexcept nogil:
    cdef:
        float64_t result

    if n % 2:
        result = kth_smallest_c(a, n // 2, n)
    else:
        result = (kth_smallest_c(a, n // 2, n) +
                  kth_smallest_c(a, n // 2 - 1, n)) / 2

    return result


@cython.boundscheck(False)
@cython.wraparound(False)
def group_median_float64(
    ndarray[float64_t, ndim=2] out,
    ndarray[int64_t] counts,
    ndarray[float64_t, ndim=2] values,
    ndarray[intp_t] labels,
    Py_ssize_t min_count=-1,
    const uint8_t[:, :] mask=None,
    uint8_t[:, ::1] result_mask=None,
    bint is_datetimelike=False,
    bint skipna=True,
) -> None:
    """
    Only aggregates on axis=0
    """
    cdef:
        Py_ssize_t i, j, N, K, ngroups, size
        ndarray[intp_t] _counts
        ndarray[float64_t, ndim=2] data
        ndarray[uint8_t, ndim=2] data_mask
        ndarray[intp_t] indexer
        float64_t* ptr
        uint8_t* ptr_mask
        float64_t result
        bint uses_mask = mask is not None

    assert min_count == -1, "'min_count' only used in sum and prod"

    ngroups = len(counts)
    N, K = (<object>values).shape

    indexer, _counts = groupsort_indexer(labels, ngroups)
    counts[:] = _counts[1:]

    data = np.empty((K, N), dtype=np.float64)
    ptr = <float64_t*>cnp.PyArray_DATA(data)

    take_2d_axis1_float64_float64(values.T, indexer, out=data)

    if uses_mask:
        data_mask = np.empty((K, N), dtype=np.uint8)
        ptr_mask = <uint8_t *>cnp.PyArray_DATA(data_mask)

        take_2d_axis1_bool_bool(mask.T, indexer, out=data_mask, fill_value=1)

        with nogil:

            for i in range(K):
                # exclude NA group
                ptr += _counts[0]
                ptr_mask += _counts[0]

                for j in range(ngroups):
                    size = _counts[j + 1]
                    result = median_linear_mask(ptr, size, ptr_mask, skipna)
                    out[j, i] = result

                    if result != result:
                        result_mask[j, i] = 1
                    ptr += size
                    ptr_mask += size

    else:
        with nogil:
            for i in range(K):
                # exclude NA group
                ptr += _counts[0]
                for j in range(ngroups):
                    size = _counts[j + 1]
                    out[j, i] = median_linear(ptr, size, is_datetimelike, skipna)
                    ptr += size


@cython.boundscheck(False)
@cython.wraparound(False)
def group_any_all(
    int8_t[:, ::1] out,
    const int8_t[:, :] values,
    const intp_t[::1] labels,
    const uint8_t[:, :] mask,
    str val_test,
    bint skipna,
    uint8_t[:, ::1] result_mask,
) -> None:
    """
    Aggregated boolean values to show truthfulness of group elements. If the
    input is a nullable type (result_mask is not None), the result will be computed
    using Kleene logic.

    Parameters
    ----------
    out : np.ndarray[np.int8]
        Values into which this method will write its results.
    labels : np.ndarray[np.intp]
        Array containing unique label for each group, with its
        ordering matching up to the corresponding record in `values`
    values : np.ndarray[np.int8]
        Containing the truth value of each element.
    mask : np.ndarray[np.uint8]
        Indicating whether a value is na or not.
    val_test : {'any', 'all'}
        String object dictating whether to use any or all truth testing
    skipna : bool
        Flag to ignore nan values during truth testing
    result_mask : ndarray[bool, ndim=2], optional
        If not None, these specify locations in the output that are NA.
        Modified in-place.

    Notes
    -----
    This method modifies the `out` parameter rather than returning an object.
    The returned values will either be 0, 1 (False or True, respectively), or
    -1 to signify a masked position in the case of a nullable input.
    """
    cdef:
        Py_ssize_t i, j, N = len(labels), K = out.shape[1]
        intp_t lab
        int8_t flag_val, val
        bint uses_mask = result_mask is not None

    if val_test == "all":
        # Because the 'all' value of an empty iterable in Python is True we can
        # start with an array full of ones and set to zero when a False value
        # is encountered
        flag_val = 0
    elif val_test == "any":
        # Because the 'any' value of an empty iterable in Python is False we
        # can start with an array full of zeros and set to one only if any
        # value encountered is True
        flag_val = 1
    else:
        raise ValueError("'val_test' must be either 'any' or 'all'!")

    out[:] = 1 - flag_val

    with nogil:
        for i in range(N):
            lab = labels[i]
            if lab < 0:
                continue

            for j in range(K):
                if skipna and mask[i, j]:
                    continue

                if uses_mask and mask[i, j]:
                    # Set the position as masked if `out[lab] != flag_val`, which
                    # would indicate True/False has not yet been seen for any/all,
                    # so by Kleene logic the result is currently unknown
                    if out[lab, j] != flag_val:
                        result_mask[lab, j] = 1
                    continue

                val = values[i, j]

                # If True and 'any' or False and 'all', the result is
                # already determined
                if val == flag_val:
                    out[lab, j] = flag_val
                    if uses_mask:
                        result_mask[lab, j] = 0


@cython.wraparound(False)
@cython.boundscheck(False)
cdef _group_sum(
    sum_t[:, ::1] out,
    int64_t[::1] counts,
    ndarray[sum_t, ndim=2] values,
    const intp_t[::1] labels,
    const uint8_t[:, :] mask,
    uint8_t[:, ::1] result_mask=None,
    Py_ssize_t min_count=0,
    bint is_datetimelike=False,
    object initial=0,
    bint skipna=True,
):
    """
    Only aggregates on axis=0 using Kahan summation
    """
    cdef:
        Py_ssize_t i, j, N, K, lab, ncounts = len(counts)
        sum_t val, t, y, nan_val
        sum_t[:, ::1] sumx, compensation
        int64_t[:, ::1] nobs
        int64_t[:, ::1] carry
        uint8_t[:, ::1] na_result
        Py_ssize_t len_values = len(values), len_labels = len(labels)
        bint uses_mask = mask is not None
        bint isna_entry, isna_result

    if len_values != len_labels:
        raise ValueError("len(index) != len(labels)")

    nobs = np.zeros((<object>out).shape, dtype=np.int64)
    if initial == 0:
        # the below is equivalent to `np.zeros_like(out)` but faster
        sumx = np.zeros((<object>out).shape, dtype=(<object>out).base.dtype)
        compensation = np.zeros((<object>out).shape, dtype=(<object>out).base.dtype)
    else:
        # in practice this path is only taken for strings to use empty string as initial
        assert sum_t is object
        sumx = np.full((<object>out).shape, initial, dtype=object)
        # object code path does not use `compensation`

    if sum_t is int64_t:
        carry = np.zeros((<object>out).shape, dtype=np.int64)
        na_result = np.zeros((<object>out).shape, dtype=np.uint8)

    N, K = (<object>values).shape
    if uses_mask:
        nan_val = 0
    elif is_datetimelike:
        nan_val = NPY_NAT
    elif sum_t is int64_t or sum_t is uint64_t:
        # This has no effect as int64 can't be nan. Setting to 0 to avoid type error
        nan_val = 0
    else:
        nan_val = NAN

    with nogil(sum_t is not object):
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
                    elif sum_t is int64_t and is_datetimelike:
                        # GH#66551: track NA-ness explicitly rather than reading
                        #  it back off sumx, which cannot tell a group holding a
                        #  real NaT from one whose running total merely landed on
                        #  NPY_NAT.  The latter must keep accumulating.
                        isna_result = na_result[lab, j]
                        if isna_entry:
                            # marked after the read so this entry still falls
                            #  through to set sumx to nan_val
                            na_result[lab, j] = 1
                    else:
                        isna_result = _treat_as_na(sumx[lab, j], is_datetimelike)

                    if isna_result:
                        # If sum is already NA, don't add to it. This is important for
                        # datetimelikebecause adding a value to NPY_NAT may not result
                        # in a NPY_NAT
                        continue

                if not isna_entry:
                    nobs[lab, j] += 1

                    if sum_t is object or sum_t is int64_t or sum_t is uint64_t:
                        # NB: this does not use 'compensation' like the non-object
                        #  and non-integer track does.
                        if nobs[lab, j] == 1:
                            # i.e. we haven't added anything yet; avoid TypeError
                            #  if e.g. val is a str and sumx[lab, j] is 0
                            t = val
                        elif sum_t is int64_t and is_datetimelike:
                            # GH#66551: int64 addition is modular, so a wrapped
                            #  intermediate does not corrupt the total; keep the
                            #  wrapped value and track the net carry instead.  The
                            #  total is representable iff the carry is back to zero
                            #  at the end, which makes this independent of the
                            #  order values arrive in.
                            if checked_add(sumx[lab, j], val, &t):
                                t = <int64_t>(<uint64_t>sumx[lab, j] +
                                              <uint64_t>val)
                                carry[lab, j] += 1 if val > 0 else -1
                        else:
                            t = sumx[lab, j] + val
                        sumx[lab, j] = t

                    else:
                        y = val - compensation[lab, j]
                        t = sumx[lab, j] + y
                        compensation[lab, j] = t - sumx[lab, j] - y

                        # Handle float overflow
                        if (
                            sum_t is float32_t or sum_t is float64_t
                        ) and not isfinite(compensation[lab, j]):
                            # GH#53606; GH#60303
                            # If val is +/- infinity compensation is NaN
                            # which would lead to results being NaN instead
                            # of +/- infinity. We cannot use util.is_nan
                            # because of no gil
                            compensation[lab, j] = 0

                        # Handle complex overflow
                        if (
                            sum_t is complex64_t or sum_t is complex128_t
                        ) and not isfinite(compensation[lab, j].real):
                            compensation[lab, j].real = 0

                        if (
                            sum_t is complex64_t or sum_t is complex128_t
                        ) and not isfinite(compensation[lab, j].imag):
                            compensation[lab, j].imag = 0

                        sumx[lab, j] = t
                elif not skipna:
                    if uses_mask:
                        result_mask[lab, j] = True
                    else:
                        sumx[lab, j] = nan_val

    if sum_t is int64_t:
        if is_datetimelike:
            for i in range(ncounts):
                for j in range(K):
                    if na_result[i, j] or nobs[i, j] < min_count:
                        # discarded downstream, so exempt from the bounds check
                        continue
                    # representable totals are (NPY_NAT, i8max]
                    if carry[i, j] != 0 or sumx[i, j] == NPY_NAT:
                        raise OutOfBoundsTimedelta(
                            "overflow in timedelta operation"
                        )

    _check_below_mincount(
        out, uses_mask, result_mask, ncounts, K, nobs, min_count, sumx
    )


@cython.wraparound(False)
@cython.boundscheck(False)
cdef _group_prod(
    int64float_t[:, ::1] out,
    int64_t[::1] counts,
    ndarray[int64float_t, ndim=2] values,
    const intp_t[::1] labels,
    const uint8_t[:, :] mask,
    uint8_t[:, ::1] result_mask=None,
    Py_ssize_t min_count=0,
    bint skipna=True,
):
    """
    Only aggregates on axis=0
    """
    cdef:
        Py_ssize_t i, j, N, K, lab, ncounts = len(counts)
        int64float_t val, nan_val
        int64float_t[:, ::1] prodx
        int64_t[:, ::1] nobs
        Py_ssize_t len_values = len(values), len_labels = len(labels)
        bint isna_entry, isna_result, uses_mask = mask is not None

    if len_values != len_labels:
        raise ValueError("len(index) != len(labels)")

    nobs = np.zeros((<object>out).shape, dtype=np.int64)
    prodx = np.ones((<object>out).shape, dtype=(<object>out).base.dtype)

    N, K = (<object>values).shape
    nan_val = _get_na_val(<int64float_t>0, False)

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
                    isna_entry = _treat_as_na(val, False)

                if not skipna:
                    if uses_mask:
                        isna_result = result_mask[lab, j]
                    else:
                        isna_result = _treat_as_na(prodx[lab, j], False)

                    if isna_result:
                        # If prod is already NA, no need to update it
                        continue

                if not isna_entry:
                    nobs[lab, j] += 1
                    prodx[lab, j] *= val
                elif not skipna:
                    if uses_mask:
                        result_mask[lab, j] = True
                    else:
                        prodx[lab, j] = nan_val

    _check_below_mincount(
        out, uses_mask, result_mask, ncounts, K, nobs, min_count, prodx
    )


@cython.wraparound(False)
@cython.boundscheck(False)
@cython.cdivision(True)
cdef _group_var(
    floating[:, ::1] out,
    int64_t[::1] counts,
    ndarray[floating, ndim=2] values,
    const intp_t[::1] labels,
    Py_ssize_t min_count=-1,
    int64_t ddof=1,
    const uint8_t[:, :] mask=None,
    uint8_t[:, ::1] result_mask=None,
    bint is_datetimelike=False,
    str name="var",
    bint skipna=True,
):
    cdef:
        Py_ssize_t i, j, N, K, lab, ncounts = len(counts)
        float64_t val
        float64_t[:, ::1] mean, M2
        int64_t[:, ::1] nobs
        Py_ssize_t len_values = len(values), len_labels = len(labels)
        bint isna_entry, isna_result, uses_mask = mask is not None
        bint is_std = name == "std"
        bint is_sem = name == "sem"

    assert min_count == -1, "'min_count' only used in sum and prod"

    if len_values != len_labels:
        raise ValueError("len(index) != len(labels)")

    nobs = np.zeros((<object>out).shape, dtype=np.int64)
    mean = np.zeros((<object>out).shape, dtype=np.float64)
    if floating is double:
        # this avoids memory allocation
        out[:, :] = 0.0
        M2 = out
    else:
        M2 = np.zeros((<object>out).shape, dtype=np.float64)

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
                elif is_datetimelike:
                    # With group_var, we cannot just use _treat_as_na bc
                    #  datetimelike dtypes get cast to float64 instead of
                    #  to int64.
                    isna_entry = val == NPY_NAT
                else:
                    isna_entry = _treat_as_na(val, is_datetimelike)

                if not skipna:
                    if uses_mask:
                        isna_result = result_mask[lab, j]
                    elif is_datetimelike:
                        # With group_var, we cannot just use _treat_as_na bc
                        #  datetimelike dtypes get cast to float64 instead of
                        #  to int64.
                        isna_result = M2[lab, j] != M2[lab, j]
                    else:
                        isna_result = _treat_as_na(M2[lab, j], is_datetimelike)

                    if isna_result:
                        # If aggregate is already NA, don't add to it. This is
                        # important for datetimelike because adding a value to NPY_NAT
                        # may not result in a NPY_NAT
                        continue

                if not isna_entry:
                    moments_add_value(val, &nobs[lab, j], &mean[lab, j], &M2[lab, j],
                                      NULL, NULL, 2)
                elif not skipna:
                    nobs[lab, j] = 0
                    if uses_mask:
                        result_mask[lab, j] = True
                    else:
                        M2[lab, j] = NAN

        for i in range(ncounts):
            for j in range(K):
                if nobs[i, j] <= ddof or nobs[i, j] == 0:
                    if uses_mask:
                        result_mask[i, j] = True
                    else:
                        out[i, j] = NAN
                else:
                    out[i, j] = calc_var(nobs[i, j], M2[i, j], ddof)
                    if is_std:
                        out[i, j] = sqrt(out[i, j])
                    elif is_sem:
                        out[i, j] = sqrt(out[i, j] / <float64_t>nobs[i, j])


@cython.wraparound(False)
@cython.boundscheck(False)
def group_skew(
    float64_t[:, ::1] out,
    int64_t[::1] counts,
    ndarray[float64_t, ndim=2] values,
    const intp_t[::1] labels,
    const uint8_t[:, :] mask=None,
    uint8_t[:, ::1] result_mask=None,
    bint skipna=True,
) -> None:
    cdef:
        Py_ssize_t i, j, N, K, lab, ngroups = len(counts)
        int64_t[:, ::1] nobs
        Py_ssize_t len_values = len(values), len_labels = len(labels)
        bint isna_entry, uses_mask = mask is not None
        float64_t[:, ::1] mean, M2, M3
        float64_t val

    if len_values != len_labels:
        raise ValueError("len(index) != len(labels)")

    nobs = np.zeros((<object>out).shape, dtype=np.int64)

    mean = np.zeros((<object>out).shape, dtype=np.float64)
    # M2, and M3 correspond to 2nd and 3rd central moments
    M2 = np.zeros((<object>out).shape, dtype=np.float64)
    M3 = np.zeros((<object>out).shape, dtype=np.float64)

    N, K = (<object>values).shape

    out[:, :] = 0.0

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
                    isna_entry = _treat_as_na(val, False)

                if isna_entry:
                    if not skipna:
                        if result_mask is not None:
                            result_mask[lab, j] = 1
                        mean[lab, j] = NaN
                        M2[lab, j] = NaN
                        M3[lab, j] = NaN
                    continue

                moments_add_value(val, &nobs[lab, j], &mean[lab, j], &M2[lab, j],
                                  &M3[lab, j], NULL, 3)

        for i in range(ngroups):
            for j in range(K):
                out[i, j] = calc_skew(nobs[i, j], M2[i, j], M3[i, j])
                if result_mask is not None and nobs[i, j] < 3:
                    result_mask[i, j] = 1


@cython.wraparound(False)
@cython.boundscheck(False)
@cython.cdivision(True)
@cython.cpow(True)
def group_kurt(
    float64_t[:, ::1] out,
    int64_t[::1] counts,
    ndarray[float64_t, ndim=2] values,
    const intp_t[::1] labels,
    const uint8_t[:, :] mask=None,
    uint8_t[:, ::1] result_mask=None,
    bint skipna=True,
) -> None:
    cdef:
        Py_ssize_t i, j, N, K, lab, ngroups = len(counts)
        int64_t[:, ::1] nobs
        Py_ssize_t len_values = len(values), len_labels = len(labels)
        bint isna_entry, uses_mask = mask is not None
        float64_t[:, ::1] mean, M2, M3, M4
        float64_t val

    if len_values != len_labels:
        raise ValueError("len(index) != len(labels)")

    nobs = np.zeros((<object>out).shape, dtype=np.int64)

    mean = np.zeros((<object>out).shape, dtype=np.float64)
    # M2, M3 and M4 correspond to 2nd, 3rd and 4th Central Moments
    M2 = np.zeros((<object>out).shape, dtype=np.float64)
    M3 = np.zeros((<object>out).shape, dtype=np.float64)
    M4 = np.zeros((<object>out).shape, dtype=np.float64)

    N, K = (<object>values).shape

    out[:, :] = 0.0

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
                    isna_entry = _treat_as_na(val, False)

                if isna_entry:
                    if not skipna:
                        if result_mask is not None:
                            result_mask[lab, j] = 1
                        mean[lab, j] = NaN
                        M2[lab, j] = NaN
                        M3[lab, j] = NaN
                        M4[lab, j] = NaN
                    continue

                moments_add_value(val, &nobs[lab, j], &mean[lab, j], &M2[lab, j],
                                  &M3[lab, j], &M4[lab, j], 4)

        for i in range(ngroups):
            for j in range(K):
                out[i, j] = calc_kurt(nobs[i, j], M2[i, j], M4[i, j])
                if result_mask is not None and nobs[i, j] < 4:
                    result_mask[i, j] = 1


@cython.wraparound(False)
@cython.boundscheck(False)
cdef _group_mean(
    mean_t[:, ::1] out,
    int64_t[::1] counts,
    ndarray[mean_t, ndim=2] values,
    const intp_t[::1] labels,
    Py_ssize_t min_count=-1,
    bint is_datetimelike=False,
    const uint8_t[:, :] mask=None,
    uint8_t[:, ::1] result_mask=None,
    bint skipna=True,
):
    """
    Compute the mean per label given a label assignment for each value.
    NaN values are ignored.

    Parameters
    ----------
    out : np.ndarray[floating]
        Values into which this method will write its results.
    counts : np.ndarray[int64]
        A zeroed array of the same shape as labels,
        populated by group sizes during algorithm.
    values : np.ndarray[floating]
        2-d array of the values to find the mean of.
    labels : np.ndarray[np.intp]
        Array containing unique label for each group, with its
        ordering matching up to the corresponding record in `values`.
    min_count : Py_ssize_t
        Only used in sum and prod. Always -1.
    is_datetimelike : bool
        True if `values` contains datetime-like entries.
    mask : ndarray[bool, ndim=2], optional
        Mask of the input values.
    result_mask : ndarray[bool, ndim=2], optional
        Mask of the out array
    skipna : bool, optional
        If True, ignore nans in `values`.

    Notes
    -----
    This method modifies the `out` parameter rather than returning an object.
    `counts` is modified to hold group sizes
    """

    cdef:
        Py_ssize_t i, j, N, K, lab, ncounts = len(counts)
        mean_t val, count, y, t, nan_val
        mean_t[:, ::1] sumx, compensation
        int64_t[:, ::1] nobs
        Py_ssize_t len_values = len(values), len_labels = len(labels)
        bint isna_entry, isna_result, uses_mask = mask is not None

    assert min_count == -1, "'min_count' only used in sum and prod"

    if len_values != len_labels:
        raise ValueError("len(index) != len(labels)")

    # the below is equivalent to `np.zeros_like(out)` but faster
    nobs = np.zeros((<object>out).shape, dtype=np.int64)
    sumx = np.zeros((<object>out).shape, dtype=(<object>out).base.dtype)
    compensation = np.zeros((<object>out).shape, dtype=(<object>out).base.dtype)

    N, K = (<object>values).shape
    if uses_mask:
        nan_val = 0
    elif is_datetimelike:
        nan_val = NPY_NAT
    else:
        nan_val = NAN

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
                elif is_datetimelike:
                    # With group_mean, we cannot just use _treat_as_na bc
                    #  datetimelike dtypes get cast to float64 instead of
                    #  to int64.
                    isna_entry = val == NPY_NAT
                else:
                    isna_entry = _treat_as_na(val, is_datetimelike)

                if not skipna:
                    if uses_mask:
                        isna_result = result_mask[lab, j]
                    elif is_datetimelike:
                        # With group_mean, we cannot just use _treat_as_na bc
                        #  datetimelike dtypes get cast to float64 instead of
                        #  to int64.
                        isna_result = sumx[lab, j] == NPY_NAT
                    else:
                        isna_result = _treat_as_na(sumx[lab, j], is_datetimelike)

                    if isna_result:
                        # If sum is already NA, don't add to it. This is important for
                        # datetimelike because adding a value to NPY_NAT may not result
                        # in NPY_NAT
                        continue

                if not isna_entry:
                    nobs[lab, j] += 1
                    y = val - compensation[lab, j]
                    t = sumx[lab, j] + y
                    compensation[lab, j] = t - sumx[lab, j] - y
                    if compensation[lab, j] != compensation[lab, j]:
                        # GH#50367
                        # If val is +/- infinity, compensation is NaN
                        # which would lead to results being NaN instead
                        # of +/-infinity. We cannot use util.is_nan
                        # because of no gil
                        compensation[lab, j] = 0.
                    sumx[lab, j] = t
                elif not skipna:
                    # Set the nobs to 0 so that in case of datetimelike,
                    # dividing NPY_NAT by nobs may not result in a NPY_NAT
                    nobs[lab, j] = 0
                    if uses_mask:
                        result_mask[lab, j] = True
                    else:
                        sumx[lab, j] = nan_val

        for i in range(ncounts):
            for j in range(K):
                count = nobs[i, j]
                if nobs[i, j] == 0:

                    if uses_mask:
                        result_mask[i, j] = True
                    else:
                        out[i, j] = nan_val

                else:
                    out[i, j] = sumx[i, j] / count


@cython.wraparound(False)
@cython.boundscheck(False)
cdef _group_ohlc(
    int64float_t[:, ::1] out,
    int64_t[::1] counts,
    ndarray[int64float_t, ndim=2] values,
    const intp_t[::1] labels,
    Py_ssize_t min_count=-1,
    const uint8_t[:, :] mask=None,
    uint8_t[:, ::1] result_mask=None,
):
    """
    Only aggregates on axis=0
    """
    cdef:
        Py_ssize_t i, N, K, lab
        int64float_t val
        uint8_t[::1] first_element_set
        bint isna_entry, uses_mask = mask is not None

    assert min_count == -1, "'min_count' only used in sum and prod"

    if len(labels) == 0:
        return

    N, K = (<object>values).shape

    if out.shape[1] != 4:
        raise ValueError("Output array must have 4 columns")

    if K > 1:
        raise NotImplementedError("Argument 'values' must have only one dimension")

    if int64float_t is float32_t or int64float_t is float64_t:
        out[:] = NAN
    else:
        out[:] = 0

    first_element_set = np.zeros((<object>counts).shape, dtype=np.uint8)
    if uses_mask:
        result_mask[:] = True

    with nogil:
        for i in range(N):
            lab = labels[i]
            if lab == -1:
                continue

            counts[lab] += 1
            val = values[i, 0]

            if uses_mask:
                isna_entry = mask[i, 0]
            else:
                isna_entry = _treat_as_na(val, False)

            if isna_entry:
                continue

            if not first_element_set[lab]:
                out[lab, 0] = out[lab, 1] = out[lab, 2] = out[lab, 3] = val
                first_element_set[lab] = True
                if uses_mask:
                    result_mask[lab] = False
            else:
                out[lab, 1] = max(out[lab, 1], val)
                out[lab, 2] = min(out[lab, 2], val)
                out[lab, 3] = val


from pandas._libs import (
    groupby_cumulative as _cumulative,
    groupby_select as _select,
)

group_cumprod = _cumulative.group_cumprod
group_cumsum = _cumulative.group_cumsum
group_shift_indexer = _cumulative.group_shift_indexer
group_fillna_indexer = _cumulative.group_fillna_indexer
group_quantile = _cumulative.group_quantile
group_rank = _cumulative.group_rank
group_cummin = _cumulative.group_cummin
group_cummax = _cumulative.group_cummax
group_last = _select.group_last
group_nth = _select.group_nth
group_first_last_indexer = _select.group_first_last_indexer
group_idxmin_idxmax = _select.group_idxmin_idxmax
group_max = _select.group_max
group_min = _select.group_min


def group_sum(
    ndarray out,
    int64_t[::1] counts,
    ndarray values,
    const intp_t[::1] labels,
    const uint8_t[:, :] mask,
    uint8_t[:, ::1] result_mask=None,
    Py_ssize_t min_count=0,
    bint is_datetimelike=False,
    object initial=0,
    bint skipna=True,
) -> None:
    cdef int kind = dispatch_type_num(out)
    if kind == cnp.NPY_FLOAT64:
        _group_sum[float64_t](
            out, counts, values, labels, mask, result_mask, min_count, is_datetimelike,
            initial, skipna,
        )
    elif kind == cnp.NPY_FLOAT32:
        _group_sum[float32_t](
            out, counts, values, labels, mask, result_mask, min_count, is_datetimelike,
            initial, skipna,
        )
    elif kind == cnp.NPY_COMPLEX64:
        _group_sum[complex64_t](
            out, counts, values, labels, mask, result_mask, min_count, is_datetimelike,
            initial, skipna,
        )
    elif kind == cnp.NPY_COMPLEX128:
        _group_sum[complex128_t](
            out, counts, values, labels, mask, result_mask, min_count, is_datetimelike,
            initial, skipna,
        )
    elif kind == cnp.NPY_INT64:
        _group_sum[int64_t](
            out, counts, values, labels, mask, result_mask, min_count, is_datetimelike,
            initial, skipna,
        )
    elif kind == cnp.NPY_UINT64:
        _group_sum[uint64_t](
            out, counts, values, labels, mask, result_mask, min_count, is_datetimelike,
            initial, skipna,
        )
    elif kind == cnp.NPY_OBJECT:
        _group_sum[object](
            out, counts, values, labels, mask, result_mask, min_count, is_datetimelike,
            initial, skipna,
        )
    else:
        raise TypeError("No matching signature found")


def group_prod(
    ndarray out,
    int64_t[::1] counts,
    ndarray values,
    const intp_t[::1] labels,
    const uint8_t[:, :] mask,
    uint8_t[:, ::1] result_mask=None,
    Py_ssize_t min_count=0,
    bint skipna=True,
) -> None:
    cdef int kind = dispatch_type_num(out)
    if kind == cnp.NPY_INT64:
        _group_prod[int64_t](
            out, counts, values, labels, mask, result_mask, min_count, skipna,
        )
    elif kind == cnp.NPY_UINT64:
        _group_prod[uint64_t](
            out, counts, values, labels, mask, result_mask, min_count, skipna,
        )
    elif kind == cnp.NPY_FLOAT32:
        _group_prod[float32_t](
            out, counts, values, labels, mask, result_mask, min_count, skipna,
        )
    elif kind == cnp.NPY_FLOAT64:
        _group_prod[float64_t](
            out, counts, values, labels, mask, result_mask, min_count, skipna,
        )
    else:
        raise TypeError("No matching signature found")


def group_var(
    ndarray out,
    int64_t[::1] counts,
    ndarray values,
    const intp_t[::1] labels,
    Py_ssize_t min_count=-1,
    int64_t ddof=1,
    const uint8_t[:, :] mask=None,
    uint8_t[:, ::1] result_mask=None,
    bint is_datetimelike=False,
    str name="var",
    bint skipna=True,
) -> None:
    cdef int kind = dispatch_type_num(out)
    if kind == cnp.NPY_FLOAT32:
        _group_var[float32_t](
            out, counts, values, labels, min_count, ddof, mask, result_mask,
            is_datetimelike, name, skipna,
        )
    elif kind == cnp.NPY_FLOAT64:
        _group_var[float64_t](
            out, counts, values, labels, min_count, ddof, mask, result_mask,
            is_datetimelike, name, skipna,
        )
    else:
        raise TypeError("No matching signature found")


def group_mean(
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
    if kind == cnp.NPY_FLOAT64:
        _group_mean[float64_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, result_mask,
            skipna,
        )
    elif kind == cnp.NPY_FLOAT32:
        _group_mean[float32_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, result_mask,
            skipna,
        )
    elif kind == cnp.NPY_COMPLEX64:
        _group_mean[complex64_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, result_mask,
            skipna,
        )
    elif kind == cnp.NPY_COMPLEX128:
        _group_mean[complex128_t](
            out, counts, values, labels, min_count, is_datetimelike, mask, result_mask,
            skipna,
        )
    else:
        raise TypeError("No matching signature found")


def group_ohlc(
    ndarray out,
    int64_t[::1] counts,
    ndarray values,
    const intp_t[::1] labels,
    Py_ssize_t min_count=-1,
    const uint8_t[:, :] mask=None,
    uint8_t[:, ::1] result_mask=None,
) -> None:
    cdef int kind = dispatch_type_num(out)
    if kind == cnp.NPY_INT64:
        _group_ohlc[int64_t](
            out, counts, values, labels, min_count, mask, result_mask,
        )
    elif kind == cnp.NPY_UINT64:
        _group_ohlc[uint64_t](
            out, counts, values, labels, min_count, mask, result_mask,
        )
    elif kind == cnp.NPY_FLOAT32:
        _group_ohlc[float32_t](
            out, counts, values, labels, min_count, mask, result_mask,
        )
    elif kind == cnp.NPY_FLOAT64:
        _group_ohlc[float64_t](
            out, counts, values, labels, min_count, mask, result_mask,
        )
    else:
        raise TypeError("No matching signature found")
