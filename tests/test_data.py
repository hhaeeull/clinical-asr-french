import numpy as np
import pytest

from clinical_asr.data import split_rows, to_16k_mono
from clinical_asr.segment import group_words

ROWS = [{"speaker": f"P{i % 10}", "text": str(i)} for i in range(100)]


def test_speaker_split_has_no_overlap_and_keeps_all_rows():
    parts = split_rows(ROWS, "speaker")
    speakers = [{r["speaker"] for r in rows} for rows in parts.values()]
    assert not (speakers[0] & speakers[1] or speakers[0] & speakers[2] or speakers[1] & speakers[2])
    assert sum(map(len, parts.values())) == 100


def test_segment_split_ratio_and_determinism():
    parts = split_rows(ROWS, "segment")
    assert {k: len(v) for k, v in parts.items()} == {"train": 80, "validation": 10, "test": 10}
    assert parts == split_rows(ROWS, "segment")


def test_too_few_speakers_is_an_error():
    with pytest.raises(ValueError):
        split_rows([{"speaker": "P1"}, {"speaker": "P2"}], "speaker")


def test_resample_stereo():
    audio = to_16k_mono(np.zeros((44_100, 2)), 44_100)
    assert audio.shape == (16_000,) and audio.dtype == np.float32


def test_segments_cover_every_word_and_respect_the_maximum():
    words = [(i * 0.5, i * 0.5 + 0.4, f"w{i}") for i in range(130)]
    segments = group_words(words)
    assert [w for s in segments for w in s] == words
    assert all(s[-1][1] - s[0][0] <= 20 for s in segments)
    assert all(s[-1][1] - s[0][0] >= 10 for s in segments[:-1])


def test_segment_is_cut_at_the_longest_pause():
    words = [(float(i), i + 0.9, "w") for i in range(15)] + [(i + 1.0, i + 1.9, "w") for i in range(15, 30)]
    assert len(group_words(words)[0]) == 15
