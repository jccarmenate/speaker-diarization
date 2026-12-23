"""Unit tests for R4, the oracle identity (#6). No model.

Small example: one window of 6 frames, where Ana talks the whole time and Beto in frames 3 and 4.
"""

import numpy as np

from src.core.contracts import Segmentation, SpeakerEmbeddings, Turns
from src.core.testing import diarization_error
from src.diarization.oracle import oracle_identity, oracle_segmentation
from src.diarization.oracle.identity import match_people, person_centroids
from src.diarization.oracle.reference_activity import reference_activity
from src.diarization.reconstruction.global_reconstruction import reconstruct

# activity of the people in the window of the example, (C, F, P) = (1, 6, 2)
ACTIVITY = np.array(
    [
        [1, 1, 1, 1, 1, 1],  # Ana
        [0, 0, 0, 1, 1, 0],  # Beto
    ]
).T[None]


def window_with(*local_speakers):
    """``b`` of one window with the given local speakers, (1, 6, K)."""
    return np.array(local_speakers, dtype=np.uint8).T[None]


def test_each_local_speaker_gets_the_person_it_talks_most_with():
    """A local speaker gets the person it shares the most frames with; a silent one gets -1.

    Two local speakers may get the same person: here both are Ana (the network split her in two).
    """
    b = window_with(
        [1, 1, 1, 0, 0, 0],  # shares 3 frames with Ana, 0 with Beto
        [0, 0, 1, 1, 1, 0],  # 3 with Ana (ratio 3/6) and 2 with Beto (ratio 2/3): Ana
        [0, 0, 0, 0, 0, 0],  # silent
    )
    assert match_people(b, ACTIVITY).tolist() == [[0, 0, -1]]


def test_a_tie_goes_to_the_larger_overlap_ratio():
    """Ana talks the whole window, so she ties with Beto: the overlap ratio gives Beto."""
    b = window_with([0, 0, 0, 1, 1, 0])  # 2 frames with Ana (ratio 2/6) and with Beto (ratio 2/2)
    assert match_people(b, ACTIVITY).tolist() == [[1]]


def test_centroid_is_the_mean_embedding_of_each_person():
    """Local speakers without embedding are left out, and a person without any gets NaN."""
    e = np.array(
        [
            [[1.0, 0.0], [np.nan, np.nan]],  # window 0: local 0 has no embedding
            [[3.0, 2.0], [5.0, 5.0]],  # window 1
        ],
        dtype=np.float32,
    )
    pi_w = np.array([[0, 0], [0, -1]])  # nobody is person 1; local 1 of window 1 is silent

    centroids = person_centroids(e, pi_w, num_people=2)

    np.testing.assert_array_equal(centroids[0], [2.0, 1.0])  # mean of (1, 0) and (3, 2)
    assert np.isnan(centroids[1]).all()


def test_every_person_of_the_reference_gets_a_cluster():
    """Cluster i is ``reference.speakers[i]``, even for a person that no local speaker matches.

    Carla only talks together with Beto, so no local speaker is her: her centroid is NaN, but she
    keeps her row. A local speaker that matches nobody (it talks where nobody does) still gets a
    person: its frames are false alarm with any person, and removing them is not R4's job.
    """
    reference = Turns("x", [(0.0, 3.0, "Ana"), (3.0, 5.0, "Beto"), (4.0, 5.0, "Carla")])
    b = window_with(
        [1, 1, 1, 0, 0, 0],  # Ana
        [0, 0, 0, 1, 1, 0],  # Beto: 2 frames with him, 1 with Carla
        [0, 0, 0, 0, 0, 1],  # talks where nobody does
    )
    segmentation = Segmentation(
        s=b.astype(np.float32),
        b=b,
        window_starts=np.array([0.0]),
        window_duration=6.0,
        window_step=1.0,
        frame_duration=1.0,
        frame_step=1.0,
    )
    embeddings = SpeakerEmbeddings(
        e=np.array([[[1.0, 0.0], [0.0, 1.0], [np.nan, np.nan]]], dtype=np.float32),
        n_wk=np.array([[3, 2, 0]]),  # the last one is too short to have an embedding
    )

    oracle = oracle_identity(segmentation, embeddings, reference)
    oracle.validate()
    assert oracle.pi_w[0, :2].tolist() == [0, 1]  # Ana, Beto
    assert oracle.pi_w[0, 2] != -1  # some person; which one does not matter
    assert oracle.mu_c.shape == (3, 2)  # Ana, Beto, Carla
    np.testing.assert_array_equal(oracle.mu_c[:2], [[1.0, 0.0], [0.0, 1.0]])
    assert np.isnan(oracle.mu_c[2]).all()  # Carla


def test_sample_with_the_network_keeps_the_embeddings(sample):
    """On the network's ``b``: valid, one cluster per real person, ``e`` and ``n_wk`` unchanged."""
    oracle = oracle_identity(sample.segmentation, sample.embeddings, sample.reference_turns)
    oracle.validate()
    assert oracle.num_clusters == len(sample.reference_turns.speakers)
    np.testing.assert_array_equal(oracle.e, sample.embeddings.e)
    np.testing.assert_array_equal(oracle.n_wk, sample.embeddings.n_wk)

    talks = sample.segmentation.b.any(axis=1)  # (C, K)
    assert (oracle.pi_w[talks] >= 0).all()
    assert (oracle.pi_w[~talks] == -1).all()


def test_sample_r3_and_r4_recover_every_person(sample):
    """On R3's ``b``, every local speaker gets the person it was copied from: no confusion is left.

    Where at most 2 people talk, R3 cuts nothing, so there a local speaker is an exact copy of
    one person: the right answer.

    The embeddings of the sample belong to the network's local speakers, not to R3's (that would
    need the embedding model), so ``mu_c`` means nothing here; ``pi_w`` and the turns do not use
    them.
    """
    r3 = oracle_segmentation(sample.segmentation, sample.reference_turns, {"seed": 0})
    oracle = oracle_identity(r3, sample.embeddings, sample.reference_turns)
    activity = reference_activity(r3, sample.reference_turns)

    num_windows, _, num_local = r3.b.shape
    checked = 0
    for c in range(num_windows):
        uncut = activity[c].sum(axis=1) <= 2  # frames of the window where R3 cuts nothing, (F,)
        for k in range(num_local):
            local = r3.b[c, :, k]
            if not local.any():
                continue
            # people who talk exactly where this local speaker does, in those frames
            copied_from = np.flatnonzero((activity[c][uncut] == local[uncut, None]).all(axis=0))
            assert copied_from.tolist() == [oracle.pi_w[c, k]]
            checked += 1
    assert checked == 122

    turns = reconstruct(r3, oracle, {})
    assert diarization_error(sample.reference_turns, turns)["confusion"] == 0.0
