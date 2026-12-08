import pytest

from submission.stretch.variants import fixed_length_loss, verify_json


@pytest.mark.parametrize("text,score", [
    ('{"net_quantity":1}', 1.0),
    ('{"net_quantity":2,"net_quantity":1}', 0.0),
    ('{"net_quantity":true}', 0.0),
    ('{"net_quantity":2}', 0.0),
    ('{"net_quantity":1.0}', 0.0),
    ('{"net_quantity":"1"}', 0.0),
    ('{"net_quantity":1,"unit":"box"}', 0.0),
    ('not json', 0.0),
])
def test_json_contract(text, score):
    assert verify_json(text, "1") == score


def test_fixed_length_example():
    # Three active tokens sum to 3. Two completions each have a budget of four.
    assert fixed_length_loss([[-1, 9], [2, 2]], [[1, 0], [1, 1]], 4) == 3 / 8


def test_empty_loss():
    assert fixed_length_loss([], [], 4) == 0.0
