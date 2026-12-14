"""Old names kept until 1.0: each still works and raises a DeprecationWarning
that names its replacement."""
import functools
import warnings

REMOVED_IN = "1.0"


def warn_renamed(old: str, new: str, stacklevel: int = 3) -> None:
    warnings.warn(f"{old} is deprecated and will be removed in {REMOVED_IN}; use {new}",
                  DeprecationWarning, stacklevel=stacklevel)


def renamed_method(old: str, new: str):
    """A method ``old`` that warns and calls the method ``new`` of the same object."""
    def method(self, *args, **kwargs):
        warn_renamed(f"{type(self).__name__}.{old}()", f"{new}()")
        return getattr(self, new)(*args, **kwargs)
    method.__name__ = old
    method.__doc__ = f"Deprecated name of :meth:`{new}`; removed in {REMOVED_IN}."
    return method


def renamed_argument(old: str, new: str):
    """Decorator: the keyword argument ``old`` is accepted as ``new``, with a warning."""
    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if old in kwargs:
                if new in kwargs:
                    raise TypeError(f"{fn.__name__}() got both {new}= and its old name {old}=")
                warn_renamed(f"{fn.__name__}({old}=)", f"{new}=")
                kwargs[new] = kwargs.pop(old)
            return fn(*args, **kwargs)
        return wrapper
    return decorate
