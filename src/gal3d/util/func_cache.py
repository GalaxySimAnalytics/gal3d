from collections import OrderedDict
from typing import Any, TypeVar

K = TypeVar("K")
V = TypeVar("V")


# https://gist.github.com/davesteele/44793cd0348f59f8fadd49d7799bd306
class CacheDict(OrderedDict[K, V]):
    """Dict with a limited length, ejecting LRUs as needed."""

    def __init__(self, *args: Any, cache_len: int = 10, **kwargs: Any):
        super().__init__()
        self.set_cache_len(cache_len)
        self.update(*args, **kwargs)

    def __setitem__(self, key: K, value: V) -> None:
        super().__setitem__(key, value)
        super().move_to_end(key)
        self._trim()

    def __getitem__(self, key: K) -> V:
        val = super().__getitem__(key)
        super().move_to_end(key)

        return val

    def set_cache_len(self, new_len: int) -> None:
        """Change the cache length. If new_len is smaller, evict excess LRU items."""
        if new_len <= 0:
            raise AssertionError("Cache length must be positive")
        self.cache_len = new_len
        self._trim()

    def _trim(self) -> None:
        while len(self) > self.cache_len:
            # Python 3.10 OrderedDict.popitem calls our order-changing
            # __getitem__ after unlinking the key. Eviction needs no lookup.
            del self[next(iter(self))]
