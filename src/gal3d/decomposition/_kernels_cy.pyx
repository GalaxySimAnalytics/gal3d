# distutils: language = c++
# cython: language_level=3
"""Native operations for continuous, nested density components."""

from libc.math cimport isfinite
from libc.stdint cimport int32_t
from libc.limits cimport INT_MAX
import numpy as np

cdef extern from "density_kernels.hpp" namespace "gal3d::decomposition" nogil:
    void cpp_evaluate "gal3d::decomposition::evaluate"(
        const double*, size_t, const double*, int, double, double, double*, double*
    ) except +
    void cpp_normal "gal3d::decomposition::normal"(
        const double*, const int32_t*, size_t, size_t, double*
    ) except +
    void cpp_certify "gal3d::decomposition::certify"(
        const double*, int, double, int, int, unsigned char*
    ) except +
    size_t cpp_witness "gal3d::decomposition::witness"(
        const double*, int, double, double, int, int, double*
    ) except +


cdef int check_coeff(const double[:, :, ::1] coeff, double dt) except -1:
    if (coeff.shape[0] < 1 or coeff.shape[0] > INT_MAX or
            coeff.shape[1] != 13 or coeff.shape[2] != 4):
        raise ValueError("expected a nonempty (spans, 13, 4) coefficient array")
    if not isfinite(dt) or dt <= 0 or not np.isfinite(coeff).all():
        raise ValueError("expected finite coefficients and positive finite knot spacing")
    return <int>coeff.shape[0]


def evaluate(const double[:, ::1] points not None, const double[:, :, ::1] coeff not None,
             double start, double dt, double[::1] ts not None):
    """Update log-radius guesses in place and return density and d log density / d parameters."""
    cdef int spans = check_coeff(coeff, dt)
    cdef Py_ssize_t n = points.shape[0]
    if points.shape[1] != 5 or ts.shape[0] != n or not isfinite(start):
        raise ValueError("expected (N, 5) points, N log radii and a finite start")
    if np.shares_memory(ts, points) or np.shares_memory(ts, coeff):
        raise ValueError("log radii cannot alias the input data or coefficients")
    out = np.empty((n, 14), dtype=np.float64)
    cdef double[:, ::1] view = out
    if n:
        with nogil:
            cpp_evaluate(&points[0, 0], n, &coeff[0, 0, 0], spans, start, dt, &ts[0], &view[0, 0])
    return out


def normal(const double[:, ::1] rows not None, const int32_t[:, ::1] indices not None, int dim):
    """Accumulate twice the Gram matrix of a sparse Jacobian with 48 entries per row."""
    cdef Py_ssize_t n = rows.shape[0]
    if rows.shape[1] != 48 or indices.shape[0] != n or indices.shape[1] != 48 or dim < 1:
        raise ValueError("expected matching (N, 48) arrays and a positive matrix size")
    out = np.zeros((dim, dim), dtype=np.float64)
    cdef double[:, ::1] view = out
    if n:
        with nogil:
            cpp_normal(&rows[0, 0], &indices[0, 0], n, dim, &view[0, 0])
    return out


def certify(const double[:, :, ::1] coeff not None, double dt, int depth, int budget):
    """Return per-span strict nesting flags. An exhausted subdivision budget fails closed."""
    cdef int spans = check_coeff(coeff, dt)
    if depth < 0 or depth > 15 or budget < 1:
        raise ValueError("expected depth in [0, 15] and a positive per-span budget")
    out = np.empty(spans, dtype=np.uint8)
    cdef unsigned char[::1] view = out
    with nogil:
        cpp_certify(&coeff[0, 0, 0], spans, dt, depth, budget, &view[0])
    return out.view(np.bool_)


def witness(const double[:, :, ::1] coeff not None, double dt, double limit,
            int resolution, int divisions):
    """Locate small outward speeds, returning span coordinate, speed, weights and signs."""
    cdef int spans = check_coeff(coeff, dt)
    if (not isfinite(limit) or resolution < 1 or divisions < 1 or
            spans > (INT_MAX - 1) // resolution or divisions >= INT_MAX):
        raise ValueError("invalid witness grid or speed threshold")
    out = np.empty((8 * (<Py_ssize_t>spans * resolution + 1), 8), dtype=np.float64)
    cdef double[:, ::1] view = out
    cdef size_t count
    with nogil:
        count = cpp_witness(&coeff[0, 0, 0], spans, dt, limit, resolution, divisions, &view[0, 0])
    return out[:count].copy()
