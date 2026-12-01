cimport numpy as cnp
from libc.stdint cimport (
    INT8_MAX,
    INT8_MIN,
    INT16_MAX,
    INT16_MIN,
    INT32_MAX,
    INT32_MIN,
    INT64_MAX,
    INT64_MIN,
    UINT8_MAX,
    UINT16_MAX,
    UINT32_MAX,
    UINT64_MAX,
)

from pandas._libs.tslibs.util cimport *


cdef inline int dispatch_type_num(cnp.ndarray arr) noexcept:
    # the numpy type number of the specialization that the fused-function
    # dispatcher would pick for arr, or -1 if there is none
    cdef:
        cnp.dtype descr = arr.descr
        char kind = descr.kind
        Py_ssize_t itemsize = descr.itemsize

    if kind == b"f":
        if itemsize == 8:
            return cnp.NPY_FLOAT64
        if itemsize == 4:
            return cnp.NPY_FLOAT32
    elif kind == b"i":
        if itemsize == 8:
            return cnp.NPY_INT64
        if itemsize == 4:
            return cnp.NPY_INT32
        if itemsize == 2:
            return cnp.NPY_INT16
        if itemsize == 1:
            return cnp.NPY_INT8
    elif kind == b"u":
        if itemsize == 8:
            return cnp.NPY_UINT64
        if itemsize == 4:
            return cnp.NPY_UINT32
        if itemsize == 2:
            return cnp.NPY_UINT16
        if itemsize == 1:
            return cnp.NPY_UINT8
    elif kind == b"b":
        return cnp.NPY_UINT8
    elif kind == b"O":
        return cnp.NPY_OBJECT
    elif kind == b"c":
        if itemsize == 16:
            return cnp.NPY_COMPLEX128
        if itemsize == 8:
            return cnp.NPY_COMPLEX64
    return -1
