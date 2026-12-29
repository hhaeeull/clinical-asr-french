"""WER, filled-pause errors and hallucination candidates."""
from collections import Counter

import jiwer

from clinical_asr.normalize import FILLED_PAUSES, VIEWS, apply, normalized


def _align(reference, hypothesis):
    """Yield (operation, reference word or None, hypothesis word or None)."""
    ref, hyp = reference.split(), hypothesis.split()
    if not ref:
        yield from (("insert", None, word) for word in hyp)
        return
    for chunk in jiwer.process_words(" ".join(ref), " ".join(hyp)).alignments[0]:
        r = ref[chunk.ref_start_idx:chunk.ref_end_idx]
        h = hyp[chunk.hyp_start_idx:chunk.hyp_end_idx]
        for i in range(max(len(r), len(h))):
            yield chunk.type, r[i] if i < len(r) else None, h[i] if i < len(h) else None


def error_counts(references, hypotheses):
    """Corpus-level counts, so long segments weigh more than short ones."""
    counts = Counter()
    for reference, hypothesis in zip(references, hypotheses, strict=True):
        counts["words"] += len(reference.split())
        counts.update(op for op, _, _ in _align(reference, hypothesis))
    errors = counts["substitute"] + counts["delete"] + counts["insert"]
    return {
        "words": counts["words"],
        "substitutions": counts["substitute"],
        "deletions": counts["delete"],
        "insertions": counts["insert"],
        "wer": errors / counts["words"] if counts["words"] else None,
    }


def filled_pause_errors(references, hypotheses, pauses=FILLED_PAUSES):
    """What happens to hesitations. Inputs must already be normalized.

    Rates are relative to the number of filled pauses in the reference.
    """
    counts = Counter()
    for reference, hypothesis in zip(references, hypotheses, strict=True):
        for op, ref_word, hyp_word in _align(reference, hypothesis):
            if ref_word in pauses:
                counts["total"] += 1
                counts[op] += 1
            elif op == "insert" and hyp_word in pauses:
                counts["insert"] += 1
    total = counts["total"]
    return {
        "filled_pauses": total,
        "deleted": counts["delete"],
        "substituted": counts["substitute"],
        "inserted": counts["insert"],
        "deletion_rate": counts["delete"] / total if total else None,
    }


def has_loop(text, max_ngram=6, min_repeats=3):
    """True when a word group repeats back to back, a typical Whisper failure.

    One-word loops need five repeats because speakers do say "oui oui oui".
    """
    words = text.split()
    for n in range(1, max_ngram + 1):
        needed = max(min_repeats, 5) if n == 1 else min_repeats
        matches = 0  # consecutive words equal to the word n positions earlier
        for i in range(n, len(words)):
            matches = matches + 1 if words[i] == words[i - n] else 0
            if matches >= n * (needed - 1):
                return True
    return False


def longest_insertion_run(reference, hypothesis):
    longest = current = 0
    for op, _, _ in _align(reference, hypothesis):
        current = current + 1 if op == "insert" else 0
        longest = max(longest, current)
    return longest


def is_hallucination_candidate(reference, hypothesis, min_inserted=5):
    """Flag a segment for listening. This is a filter, not a verdict."""
    if has_loop(hypothesis) and not has_loop(reference):
        return True
    return longest_insertion_run(reference, hypothesis) >= min_inserted


def report(references, hypotheses):
    result = {"segments": len(references)}
    for view in VIEWS:
        result[view] = error_counts([apply(t, view) for t in references],
                                    [apply(t, view) for t in hypotheses])
    ref, hyp = [normalized(t) for t in references], [normalized(t) for t in hypotheses]
    result["filled_pauses"] = filled_pause_errors(ref, hyp)
    flags = [is_hallucination_candidate(r, h) for r, h in zip(ref, hyp)]
    result["hallucination_candidates"] = {"segments": sum(flags), "rate": sum(flags) / len(flags)}
    return result
