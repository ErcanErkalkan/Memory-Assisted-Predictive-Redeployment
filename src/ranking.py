"""Strict Pareto sorting for two objectives, both minimized."""

from bisect import bisect_right

import numpy as np


def front_ranks_2d(F):
    """Return zero-based front indices, retaining all labeled copies.
    Lexicographic order processes strict dominators first. Equal pairs are
    assigned together. Equal second coordinates with a worse first coordinate
    still increase the rank. No epsilon is applied to dominance.
    """
    F = np.asarray(F)
    if F.ndim != 2 or F.shape[1] != 2 or not np.isfinite(F).all():
        raise ValueError("Expected a finite n by 2 objective array")
    order = np.lexsort((F[:, 1], F[:, 0]))
    out = np.empty(len(F), dtype=np.int64)
    tails = []
    prev = None
    for i in order:
        x, y = F[i]
        if (x, y) != prev:
            rank = bisect_right(tails, y)
            if rank == len(tails):
                tails.append(y)
            else:
                tails[rank] = y
            prev = (x, y)
        out[i] = rank
    return out
