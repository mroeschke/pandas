from cpython.object cimport PyObject
from numpy cimport (
    intp_t,
    ndarray,
)

from pandas._libs.khash cimport (
    complex64_t,
    complex128_t,
    float32_t,
    float64_t,
    int8_t,
    int16_t,
    int32_t,
    int64_t,
    kh_complex64_t,
    kh_complex128_t,
    kh_float32_t,
    kh_float64_t,
    kh_int8_t,
    kh_int16_t,
    kh_int32_t,
    kh_int64_t,
    kh_pymap_t,
    kh_str_t,
    kh_strview_t,
    kh_uint8_t,
    kh_uint16_t,
    kh_uint32_t,
    kh_uint64_t,
    khcomplex64_t,
    khcomplex128_t,
    uint8_t,
    uint16_t,
    uint32_t,
    uint64_t,
)

# prototypes for sharing

cdef struct Complex128VectorData:
    khcomplex128_t *data
    Py_ssize_t size, capacity

cdef struct Complex64VectorData:
    khcomplex64_t *data
    Py_ssize_t size, capacity

cdef struct Float64VectorData:
    float64_t *data
    Py_ssize_t size, capacity

cdef struct UInt64VectorData:
    uint64_t *data
    Py_ssize_t size, capacity

cdef struct Int64VectorData:
    int64_t *data
    Py_ssize_t size, capacity

cdef struct Float32VectorData:
    float32_t *data
    Py_ssize_t size, capacity

cdef struct UInt32VectorData:
    uint32_t *data
    Py_ssize_t size, capacity

cdef struct Int32VectorData:
    int32_t *data
    Py_ssize_t size, capacity

cdef struct UInt16VectorData:
    uint16_t *data
    Py_ssize_t size, capacity

cdef struct Int16VectorData:
    int16_t *data
    Py_ssize_t size, capacity

cdef struct UInt8VectorData:
    uint8_t *data
    Py_ssize_t size, capacity

cdef struct Int8VectorData:
    int8_t *data
    Py_ssize_t size, capacity

cdef class Vector:
    cdef bint external_view_exists

cdef class Complex128Vector(Vector):
    cdef Complex128VectorData data
    cdef ndarray ao

    cdef resize(self, Py_ssize_t new_size)
    cpdef ndarray to_array(self)
    cdef void append(self, khcomplex128_t x) noexcept
    cdef extend(self, const khcomplex128_t[:] x)

cdef class Complex64Vector(Vector):
    cdef Complex64VectorData data
    cdef ndarray ao

    cdef resize(self, Py_ssize_t new_size)
    cpdef ndarray to_array(self)
    cdef void append(self, khcomplex64_t x) noexcept
    cdef extend(self, const khcomplex64_t[:] x)

cdef class Float64Vector(Vector):
    cdef Float64VectorData data
    cdef ndarray ao

    cdef resize(self, Py_ssize_t new_size)
    cpdef ndarray to_array(self)
    cdef void append(self, float64_t x) noexcept
    cdef extend(self, const float64_t[:] x)

cdef class UInt64Vector(Vector):
    cdef UInt64VectorData data
    cdef ndarray ao

    cdef resize(self, Py_ssize_t new_size)
    cpdef ndarray to_array(self)
    cdef void append(self, uint64_t x) noexcept
    cdef extend(self, const uint64_t[:] x)

cdef class Int64Vector(Vector):
    cdef Int64VectorData data
    cdef ndarray ao

    cdef resize(self, Py_ssize_t new_size)
    cpdef ndarray to_array(self)
    cdef void append(self, int64_t x) noexcept
    cdef extend(self, const int64_t[:] x)

cdef class Float32Vector(Vector):
    cdef Float32VectorData data
    cdef ndarray ao

    cdef resize(self, Py_ssize_t new_size)
    cpdef ndarray to_array(self)
    cdef void append(self, float32_t x) noexcept
    cdef extend(self, const float32_t[:] x)

cdef class UInt32Vector(Vector):
    cdef UInt32VectorData data
    cdef ndarray ao

    cdef resize(self, Py_ssize_t new_size)
    cpdef ndarray to_array(self)
    cdef void append(self, uint32_t x) noexcept
    cdef extend(self, const uint32_t[:] x)

cdef class Int32Vector(Vector):
    cdef Int32VectorData data
    cdef ndarray ao

    cdef resize(self, Py_ssize_t new_size)
    cpdef ndarray to_array(self)
    cdef void append(self, int32_t x) noexcept
    cdef extend(self, const int32_t[:] x)

cdef class UInt16Vector(Vector):
    cdef UInt16VectorData data
    cdef ndarray ao

    cdef resize(self, Py_ssize_t new_size)
    cpdef ndarray to_array(self)
    cdef void append(self, uint16_t x) noexcept
    cdef extend(self, const uint16_t[:] x)

cdef class Int16Vector(Vector):
    cdef Int16VectorData data
    cdef ndarray ao

    cdef resize(self, Py_ssize_t new_size)
    cpdef ndarray to_array(self)
    cdef void append(self, int16_t x) noexcept
    cdef extend(self, const int16_t[:] x)

cdef class UInt8Vector(Vector):
    cdef UInt8VectorData data
    cdef ndarray ao

    cdef resize(self, Py_ssize_t new_size)
    cpdef ndarray to_array(self)
    cdef void append(self, uint8_t x) noexcept
    cdef extend(self, const uint8_t[:] x)

cdef class Int8Vector(Vector):
    cdef Int8VectorData data
    cdef ndarray ao

    cdef resize(self, Py_ssize_t new_size)
    cpdef ndarray to_array(self)
    cdef void append(self, int8_t x) noexcept
    cdef extend(self, const int8_t[:] x)

cdef class ObjectVector(Vector):
    cdef PyObject **data
    cdef Py_ssize_t size, capacity
    cdef ndarray ao

    cdef append(self, object obj)
    cpdef ndarray[object, ndim=1] to_array(self)
    cdef extend(self, ndarray[object] x)


cdef class HashTable:
    pass

cdef class UInt64HashTable(HashTable):
    cdef kh_uint64_t *table
    cdef Py_ssize_t na_position
    cdef bint uses_mask
    cdef _unique(self, const uint64_t[:] values, UInt64Vector uniques,
                 Py_ssize_t count_prior=*, Py_ssize_t na_sentinel=*,
                 object na_value=*, bint ignore_na=*,
                 object mask=*, bint return_inverse=*,
                 bint use_result_mask=*)

    cpdef get_item(self, uint64_t val)
    cpdef set_item(self, uint64_t key, Py_ssize_t val)
    cpdef get_na(self)
    cpdef set_na(self, Py_ssize_t val)

cdef class Int64HashTable(HashTable):
    cdef kh_int64_t *table
    cdef Py_ssize_t na_position
    cdef bint uses_mask
    cdef _unique(self, const int64_t[:] values, Int64Vector uniques,
                 Py_ssize_t count_prior=*, Py_ssize_t na_sentinel=*,
                 object na_value=*, bint ignore_na=*,
                 object mask=*, bint return_inverse=*,
                 bint use_result_mask=*)

    cpdef get_item(self, int64_t val)
    cpdef set_item(self, int64_t key, Py_ssize_t val)
    cpdef get_na(self)
    cpdef set_na(self, Py_ssize_t val)

cdef class UInt32HashTable(HashTable):
    cdef kh_uint32_t *table
    cdef Py_ssize_t na_position
    cdef bint uses_mask
    cdef _unique(self, const uint32_t[:] values, UInt32Vector uniques,
                 Py_ssize_t count_prior=*, Py_ssize_t na_sentinel=*,
                 object na_value=*, bint ignore_na=*,
                 object mask=*, bint return_inverse=*,
                 bint use_result_mask=*)

    cpdef get_item(self, uint32_t val)
    cpdef set_item(self, uint32_t key, Py_ssize_t val)
    cpdef get_na(self)
    cpdef set_na(self, Py_ssize_t val)

cdef class Int32HashTable(HashTable):
    cdef kh_int32_t *table
    cdef Py_ssize_t na_position
    cdef bint uses_mask
    cdef _unique(self, const int32_t[:] values, Int32Vector uniques,
                 Py_ssize_t count_prior=*, Py_ssize_t na_sentinel=*,
                 object na_value=*, bint ignore_na=*,
                 object mask=*, bint return_inverse=*,
                 bint use_result_mask=*)

    cpdef get_item(self, int32_t val)
    cpdef set_item(self, int32_t key, Py_ssize_t val)
    cpdef get_na(self)
    cpdef set_na(self, Py_ssize_t val)

cdef class UInt16HashTable(HashTable):
    cdef kh_uint16_t *table
    cdef Py_ssize_t na_position
    cdef bint uses_mask
    cdef _unique(self, const uint16_t[:] values, UInt16Vector uniques,
                 Py_ssize_t count_prior=*, Py_ssize_t na_sentinel=*,
                 object na_value=*, bint ignore_na=*,
                 object mask=*, bint return_inverse=*,
                 bint use_result_mask=*)

    cpdef get_item(self, uint16_t val)
    cpdef set_item(self, uint16_t key, Py_ssize_t val)
    cpdef get_na(self)
    cpdef set_na(self, Py_ssize_t val)

cdef class Int16HashTable(HashTable):
    cdef kh_int16_t *table
    cdef Py_ssize_t na_position
    cdef bint uses_mask
    cdef _unique(self, const int16_t[:] values, Int16Vector uniques,
                 Py_ssize_t count_prior=*, Py_ssize_t na_sentinel=*,
                 object na_value=*, bint ignore_na=*,
                 object mask=*, bint return_inverse=*,
                 bint use_result_mask=*)

    cpdef get_item(self, int16_t val)
    cpdef set_item(self, int16_t key, Py_ssize_t val)
    cpdef get_na(self)
    cpdef set_na(self, Py_ssize_t val)

cdef class UInt8HashTable(HashTable):
    cdef kh_uint8_t *table
    cdef Py_ssize_t na_position
    cdef bint uses_mask
    cdef _unique(self, const uint8_t[:] values, UInt8Vector uniques,
                 Py_ssize_t count_prior=*, Py_ssize_t na_sentinel=*,
                 object na_value=*, bint ignore_na=*,
                 object mask=*, bint return_inverse=*,
                 bint use_result_mask=*)

    cpdef get_item(self, uint8_t val)
    cpdef set_item(self, uint8_t key, Py_ssize_t val)
    cpdef get_na(self)
    cpdef set_na(self, Py_ssize_t val)

cdef class Int8HashTable(HashTable):
    cdef kh_int8_t *table
    cdef Py_ssize_t na_position
    cdef bint uses_mask
    cdef _unique(self, const int8_t[:] values, Int8Vector uniques,
                 Py_ssize_t count_prior=*, Py_ssize_t na_sentinel=*,
                 object na_value=*, bint ignore_na=*,
                 object mask=*, bint return_inverse=*,
                 bint use_result_mask=*)

    cpdef get_item(self, int8_t val)
    cpdef set_item(self, int8_t key, Py_ssize_t val)
    cpdef get_na(self)
    cpdef set_na(self, Py_ssize_t val)

cdef class Float64HashTable(HashTable):
    cdef kh_float64_t *table
    cdef Py_ssize_t na_position
    cdef bint uses_mask
    cdef _unique(self, const float64_t[:] values, Float64Vector uniques,
                 Py_ssize_t count_prior=*, Py_ssize_t na_sentinel=*,
                 object na_value=*, bint ignore_na=*,
                 object mask=*, bint return_inverse=*,
                 bint use_result_mask=*)

    cpdef get_item(self, float64_t val)
    cpdef set_item(self, float64_t key, Py_ssize_t val)
    cpdef get_na(self)
    cpdef set_na(self, Py_ssize_t val)

cdef class Float32HashTable(HashTable):
    cdef kh_float32_t *table
    cdef Py_ssize_t na_position
    cdef bint uses_mask
    cdef _unique(self, const float32_t[:] values, Float32Vector uniques,
                 Py_ssize_t count_prior=*, Py_ssize_t na_sentinel=*,
                 object na_value=*, bint ignore_na=*,
                 object mask=*, bint return_inverse=*,
                 bint use_result_mask=*)

    cpdef get_item(self, float32_t val)
    cpdef set_item(self, float32_t key, Py_ssize_t val)
    cpdef get_na(self)
    cpdef set_na(self, Py_ssize_t val)

cdef class Complex64HashTable(HashTable):
    cdef kh_complex64_t *table
    cdef Py_ssize_t na_position
    cdef bint uses_mask
    cdef _unique(self, const complex64_t[:] values, Complex64Vector uniques,
                 Py_ssize_t count_prior=*, Py_ssize_t na_sentinel=*,
                 object na_value=*, bint ignore_na=*,
                 object mask=*, bint return_inverse=*,
                 bint use_result_mask=*)

    cpdef get_item(self, complex64_t val)
    cpdef set_item(self, complex64_t key, Py_ssize_t val)
    cpdef get_na(self)
    cpdef set_na(self, Py_ssize_t val)

cdef class Complex128HashTable(HashTable):
    cdef kh_complex128_t *table
    cdef Py_ssize_t na_position
    cdef bint uses_mask
    cdef _unique(self, const complex128_t[:] values, Complex128Vector uniques,
                 Py_ssize_t count_prior=*, Py_ssize_t na_sentinel=*,
                 object na_value=*, bint ignore_na=*,
                 object mask=*, bint return_inverse=*,
                 bint use_result_mask=*)

    cpdef get_item(self, complex128_t val)
    cpdef set_item(self, complex128_t key, Py_ssize_t val)
    cpdef get_na(self)
    cpdef set_na(self, Py_ssize_t val)

cdef class PyObjectHashTable(HashTable):
    cdef kh_pymap_t *table
    cdef _unique(self, ndarray[object] values, ObjectVector uniques,
                 Py_ssize_t count_prior=*, Py_ssize_t na_sentinel=*,
                 object na_value=*, bint ignore_na=*,
                 bint return_inverse=*)

    cpdef get_item(self, object val)
    cpdef set_item(self, object key, Py_ssize_t val)


cdef class StringHashTable(HashTable):
    cdef kh_str_t *table
    cdef _unique(self, ndarray[object] values, ObjectVector uniques,
                 Py_ssize_t count_prior=*, Py_ssize_t na_sentinel=*,
                 object na_value=*, bint ignore_na=*,
                 bint return_inverse=*)

    cpdef get_item(self, str val)
    cpdef set_item(self, str key, Py_ssize_t val)
