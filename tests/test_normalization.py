from app.normalization import normalize_prompt


def test_canonical_form_is_lowercased_and_trimmed():
    result = normalize_prompt("  What Is  THE capital of France?  ")
    assert result.canonical == "what is the capital of france?"


def test_identical_meaning_different_casing_hashes_equal():
    a = normalize_prompt("Hello World")
    b = normalize_prompt("  hello   world  ")
    assert a.exact_hash == b.exact_hash


def test_control_chars_stripped():
    result = normalize_prompt("hello\x00\x01 world")
    assert "\x00" not in result.canonical
