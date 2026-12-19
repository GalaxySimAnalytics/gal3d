# Read the active configuration under the GIL before entering an OpenMP region.
from gal3d.configuration import config


cdef inline int checked_thread_count(int count) except -1:
    if count < 1:
        raise ValueError("OpenMP thread count must be positive")
    return count


cdef inline int get_num_threads() except -1:
    return checked_thread_count(config.general.number_of_threads)
