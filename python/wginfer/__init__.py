import importlib

from . import core

__all__ = [
    "core",
    "models",
]


def __getattr__(name: str):
    if name == "models":
        module = importlib.import_module(".models", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
