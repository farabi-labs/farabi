from pathlib import Path

import pytest

from farabi.eval.reasoning import EXTRACTOR_VERSION, load_reasoning, run_reasoning, score_answer
from farabi.models.fake import FakeGenerator

FIXTURE = Path(__file__).parent / "fixtures" / "tiny" / "reasoning.jsonl"


def test_score_answer_takes_last_number():
    assert score_answer("First 12, so the answer is 42.", "42") == 1.0
    assert score_answer("The answer is 42, not 12.", "42") == 0.0
    assert score_answer("That makes 1,250 in total.", "1250") == 1.0
    assert score_answer("So x = -3.", "-3") == 1.0
    assert score_answer("It comes to 42.0", "42") == 1.0


def test_score_answer_option_letter():
    assert score_answer("A is wrong because 4 = 2*2, so the answer is (C).", "C") == 1.0
    assert score_answer("The answer is C.", "c") == 1.0
    assert score_answer("Not C; the answer is B", "C") == 0.0


def test_score_answer_ignores_the_pronoun_i():
    assert score_answer("The answer is (B). I hope this helps!", "B") == 1.0
    assert score_answer("The answer is B, I think.", "B") == 1.0
    assert score_answer("The answer is (B). I'm confident.", "B") == 1.0
    assert score_answer("The answer is (B). I’d say so.", "B") == 1.0
    assert score_answer("The answer is (B).\nI hope this helps!", "B") == 1.0
    # "I" is still an option letter where it is one.
    assert score_answer("The answer is (I).", "I") == 1.0
    assert score_answer("The answer is (I). I hope this helps!", "I") == 1.0


def test_score_answer_no_answer_is_zero():
    assert score_answer("I am not sure.", "42") == 0.0
    assert score_answer("", "C") == 0.0
    assert score_answer("The answer is 7.", "C") == 0.0


def test_score_answer_rejects_gold_that_is_neither_number_nor_letter():
    with pytest.raises(ValueError, match="Paris"):
        score_answer("Paris", "Paris")


def test_load_reasoning_filters_by_split():
    assert [i["id"] for i in load_reasoning(FIXTURE, "dev")] == ["dev-sum", "dev-prime"]
    assert [i["id"] for i in load_reasoning(FIXTURE, "heldout")] == ["heldout-sum"]


def test_run_reasoning_scores_each_item_in_order():
    items = load_reasoning(FIXTURE, "dev")
    gen = FakeGenerator(["So the box holds 42", "I pick (B)."])
    assert run_reasoning(gen, items, seed=0) == [1.0, 0.0]


def test_marker_answer_beats_trailing_percent():
    assert EXTRACTOR_VERSION == "v3-signed-scientific"
    assert score_answer("Final answer: 42\n(Wait, I am 100% confident)", "42") == 1.0
    assert score_answer("#### 1,234\nconfidence 99%", "1234") == 1.0
    assert score_answer("Final answer - (C)\nI hope this helps! Option B was wrong.", "C") == 1.0
    assert score_answer("Final answer: see above.\nSo the total is 42.", "42") == 1.0
