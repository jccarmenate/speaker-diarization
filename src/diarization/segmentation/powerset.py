"""Step 3 of the segmentation (#4): powerset classes -> per-speaker ``s`` and ``b``.

Reference: pyannote 3.4.0, ``pyannote/audio/utils/powerset.py``, ``Powerset.build_mapping`` and
``Powerset.to_multilabel``.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np


def powerset_mapping(num_speakers: int = 3, max_simultaneous: int = 2) -> np.ndarray:
    """(P, K) uint8 table: row p says which local speakers talk in powerset class p.

    With 3 speakers and at most 2 at a time, P = 7 classes, in pyannote's order:

        [0, 0, 0]  # nobody
        [1, 0, 0]  # only A
        [0, 1, 0]  # only B
        [0, 0, 1]  # only C
        [1, 1, 0]  # A and B
        [1, 0, 1]  # A and C
        [0, 1, 1]  # B and C

    The order must be exactly pyannote's: column p of the network output is class p.
    """
    # every group of speakers that can talk at the same time, from the smallest to the largest:
    # size 0: ()    size 1: (0,) (1,) (2,)    size 2: (0, 1) (0, 2) (1, 2)
    groups = [
        group
        for size in range(max_simultaneous + 1)
        for group in combinations(range(num_speakers), size)
    ]

    # one row per group, with a 1 in the column of each speaker of the group
    mapping = np.zeros((len(groups), num_speakers), dtype=np.uint8)
    for row, group in enumerate(groups):
        mapping[row, list(group)] = 1
    return mapping


def to_s_and_b(log_probs: np.ndarray, mapping: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert the network output (C, F, P) log-probabilities into ``(s, b)``, each (C, F, K).

    - ``s``: probability that each local speaker talks = ``exp(log_probs) @ mapping``
      (sum of the probabilities of every class where the speaker appears);
    - ``b``: 0/1 = row of ``mapping`` of the most probable class (argmax).

    Same as pyannote's ``Powerset.to_multilabel`` with ``soft=True`` (``s``) and ``soft=False``
    (``b``). ``s`` is float32 and ``b`` uint8, as the ``Segmentation`` contract stores them.
    """
    # s: exp undoes the logarithm (probabilities of the P classes, adding up to 1 per frame);
    # multiplying by mapping adds, for each speaker, the classes with a 1 in its column
    s = (np.exp(log_probs) @ mapping).astype(np.float32, copy=False)

    # b: the most probable class of every frame, searched directly on the logarithms
    # (the logarithm keeps the order, so the winner is the same), and its row of mapping
    winner = log_probs.argmax(axis=-1)  # (C, F): class number 0..P-1
    b = mapping[winner].astype(np.uint8, copy=False)  # (C, F, K)

    return s, b
