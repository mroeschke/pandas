cimport cython
from cpython.ref cimport PyObject

import numpy as np

cimport numpy as cnp
from numpy cimport (
    intp_t,
    ndarray,
)

cnp.import_array()


from pandas._libs.dtypes cimport numeric_object_t
from pandas._libs.hashtable cimport (
    Complex64Vector,
    Complex128Vector,
    Float32Vector,
    Float64Vector,
    Int8Vector,
    Int16Vector,
    Int32Vector,
    Int64Vector,
    ObjectVector,
    UInt8Vector,
    UInt16Vector,
    UInt32Vector,
    UInt64Vector,
)
from pandas._libs.khash cimport *
from pandas._libs.missing cimport checknull
from pandas._libs.util cimport dispatch_type_num


def _set_khash_alloc_fail_countdown(int countdown) -> int:
    # for tests: fail the khash allocation in this module that takes this to 0
    return khash_set_alloc_fail_countdown(countdown)


SIZE_HINT_LIMIT = (1 << 20) + 7


cdef khcomplex64_t to_khcomplex64_t(complex64_t val) noexcept nogil:
    cdef khcomplex64_t res
    res.real = val.real
    res.imag = val.imag
    return res


cdef khcomplex128_t to_khcomplex128_t(complex128_t val) noexcept nogil:
    cdef khcomplex128_t res
    res.real = val.real
    res.imag = val.imag
    return res


cdef bint is_nan_khcomplex128_t(khcomplex128_t val) noexcept nogil:
    return val.real != val.real or val.imag != val.imag


cdef bint is_nan_khcomplex64_t(khcomplex64_t val) noexcept nogil:
    return val.real != val.real or val.imag != val.imag


cdef bint is_nan_float64_t(float64_t val) noexcept nogil:
    return val != val


cdef bint is_nan_float32_t(float32_t val) noexcept nogil:
    return val != val


cdef bint is_nan_int64_t(int64_t val) noexcept nogil:
    return False


cdef bint is_nan_int32_t(int32_t val) noexcept nogil:
    return False


cdef bint is_nan_int16_t(int16_t val) noexcept nogil:
    return False


cdef bint is_nan_int8_t(int8_t val) noexcept nogil:
    return False


cdef bint is_nan_uint64_t(uint64_t val) noexcept nogil:
    return False


cdef bint is_nan_uint32_t(uint32_t val) noexcept nogil:
    return False


cdef bint is_nan_uint16_t(uint16_t val) noexcept nogil:
    return False


cdef bint is_nan_uint8_t(uint8_t val) noexcept nogil:
    return False


include "hashtable_func_helper.pxi"
