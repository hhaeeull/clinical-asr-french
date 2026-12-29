import pytest

from clinical_asr.metrics import (error_counts, filled_pause_errors, has_loop,
                                  is_hallucination_candidate, report)
from clinical_asr.normalize import filtered, normalized, raw


def test_views():
    text = "[Bon] euh, c'est la douleur à #Paris# !"
    assert raw(text) == "Bon euh, c'est la douleur à Paris !"
    assert normalized(text) == "bon euh c est la douleur à paris"
    assert "euh" not in filtered(text).split() and "douleur" in filtered(text).split()


def test_error_counts():
    result = error_counts(["a b c d"], ["a x c d e"])
    assert (result["substitutions"], result["deletions"], result["insertions"]) == (1, 0, 1)
    assert result["wer"] == 0.5


def test_wer_is_weighted_by_length():
    assert error_counts(["a", "a b c d e f g h i"], ["x", "a b c d e f g h i"])["wer"] == 0.1


def test_empty_reference_counts_insertions():
    result = error_counts(["", "a"], ["b c", "a"])
    assert result["insertions"] == 2 and result["wer"] == 2.0


def test_empty_hypothesis_is_all_deletions():
    assert error_counts(["a b"], [""])["deletions"] == 2


def test_filled_pauses():
    result = filled_pause_errors(["euh je euh vais bien"], ["je euh vais euh bien"])
    assert (result["filled_pauses"], result["deleted"], result["inserted"]) == (2, 1, 1)
    assert result["deletion_rate"] == 0.5


def test_no_filled_pauses_has_no_rate():
    assert filled_pause_errors(["je vais"], ["je vais"])["deletion_rate"] is None


@pytest.mark.parametrize("text,expected", [
    ("oui oui oui", False),
    ("oui oui oui oui oui", True),
    ("je ne sais pas je ne sais pas", False),
    ("bon je ne sais pas je ne sais pas je ne sais pas", True),
    ("", False),
])
def test_loops(text, expected):
    assert has_loop(text) is expected


def test_hallucination_candidates():
    assert is_hallucination_candidate("merci", "merci d avoir regardé cette vidéo")
    assert not is_hallucination_candidate("je vais bien", "je vais très bien")


def test_loop_spoken_by_the_patient_is_not_flagged():
    said = "non non non non non"
    assert not is_hallucination_candidate(said, said)


def test_perfect_report():
    result = report(["Euh, bonjour docteur."], ["Euh, bonjour docteur."])
    assert result["normalized"]["wer"] == 0 and result["hallucination_candidates"]["rate"] == 0
