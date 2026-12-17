"""kgkit.textcap: a list printed into context keeps the lines that fit its byte budget and says what it left out."""

from kgkit import textcap as T


def test_cut_keeps_short_text_and_cuts_long_text_on_a_word():
    assert T.cut("  two\nlines  ") == "two lines"
    s = T.cut("word " * 60, 40)
    assert len(s) <= 40 and s.endswith("...") and "wor..." not in s
    assert T.cut("x" * 200, 20) == "x" * 17 + "..."  # no space near the end: a hard cut
    assert T.cut(None) == ""


def test_fit_keeps_order_and_names_what_it_left_out():
    lines = [f"line {i} " + "x" * 40 for i in range(100)]
    out = T.fit(lines, 500, more="kgkit findings list -n 200")
    assert out[0] == lines[0] and out[-1].startswith("... ") and "kgkit findings list -n 200" in out[-1]
    kept = out[:-1]
    assert kept == lines[: len(kept)]
    assert f"{100 - len(kept)} more" in out[-1]
    assert T.size(kept) <= 500


def test_fit_keeps_everything_that_fits_and_at_least_one_line():
    assert T.fit(["a", "b"], 100) == ["a", "b"]
    assert T.fit(["y" * 50, "z"], 10)[0] == "y" * 50  # one line is always shown
    assert T.fit(["a"] * 1000, None) == ["a"] * 1000


def test_fit_counts_bytes_not_characters():
    out = T.fit(["é" * 30] * 10, 100)  # 61 bytes a line
    assert len(out) == 2 and out[1].startswith("... 9 more")
