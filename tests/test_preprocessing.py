from src.preprocessing import clean_text


def test_clean_text_lowercases_and_strips():
    assert clean_text("  HELLO   World  ") == "hello world"


def test_clean_text_keeps_digits_and_negation():
    result = clean_text("I do NOT want 2 offers")
    assert "not" in result
    assert "2" in result
