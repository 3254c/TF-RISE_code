"""Shared TF-RISE model for seed-0 prediction and R100 attribution."""

__all__ = ["TFRISE", "HadamardTFRISE"]


def __getattr__(name):
    if name in __all__:
        from . import modules
        return getattr(modules, name)
    raise AttributeError(name)
