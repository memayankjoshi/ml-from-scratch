from pathlib import Path

from bpe import BPETokenizer, merge

TEXT = (Path(__file__).parent / "the-verdict.txt").read_text(encoding="utf-8")


def test_merge_does_not_overlap():
    assert merge([1, 1, 1], (1, 1), 9) == [9, 1]


def test_first_merge_is_most_frequent_pair():
    t = BPETokenizer()
    t.train("aaabdaaabac", 257)
    assert t.vocab[256] == b"aa"


def test_round_trip_including_unseen_text():
    t = BPETokenizer()
    t.train(TEXT, 400)
    for s in ["", "a", TEXT[:2000], "नमस्ते 🎬", "never seen before!\n\n"]:
        assert t.decode(t.encode(s)) == s


def test_encode_matches_training_and_compresses():
    t = BPETokenizer()
    ids = t.train(TEXT[:5000], 350)
    assert t.encode(TEXT[:5000]) == ids
    assert len(ids) < len(TEXT[:5000].encode("utf-8"))
