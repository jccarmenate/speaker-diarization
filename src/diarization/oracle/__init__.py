"""P1 — Oracle reductions R2, R3 and R4 (owner: Bazan49). Issue #6.

Each oracle replaces one part of the system with the truth of the reference (RTTM), to measure how
much of the error comes from that part (design doc §7.2, Table 4). Only for the experiments (#21):
the normal pipeline does not use them.

- R2 ``oracle_speech`` (:mod:`.speech`): when somebody talks;
- R3 ``oracle_segmentation`` (:mod:`.segmentation`): who talks when, inside each window;
- R4 ``oracle_identity`` (:mod:`.identity`): which person each local speaker is.

None of them needs a model.
"""

from .identity import oracle_identity
from .segmentation import oracle_segmentation
from .speech import oracle_speech

__all__ = ["oracle_identity", "oracle_segmentation", "oracle_speech"]
