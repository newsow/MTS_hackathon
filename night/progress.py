"""Visible tqdm bars in terminal and persistent logs; JSON status remains authoritative."""
from tqdm import tqdm as _tqdm


def progress(iterable=None, **kwargs):
    defaults=dict(mininterval=5,ascii=True,ncols=110,disable=False)
    defaults.update(kwargs)
    return _tqdm(iterable,**defaults)
