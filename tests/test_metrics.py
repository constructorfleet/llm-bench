from benches.metrics import exact_match, token_f1, mc_accuracy


def test_exact_match_basic():
    assert exact_match("Paris", "Paris", None) == 1.0
    assert exact_match("paris", "Paris", None) == 0.0
    assert exact_match("paris", "Paris", "lower_strip") == 1.0


def test_token_f1():
    assert token_f1("hello world", "hello world", None) == 1.0
    assert token_f1("hello", "hello world", None) < 1.0
    assert token_f1("", "", None) == 1.0


def test_mc_accuracy():
    choices = ["Paris", "Lyon", "Marseille"]
    assert mc_accuracy("Paris", "Paris", choices, None) == 1.0
    assert mc_accuracy("paris", "Paris", choices, "lower_strip") == 1.0
    # fuzzy contains when candidate is a substring
    assert mc_accuracy("Paris is the capital.", "Paris", choices, "lower_strip") == 1.0
