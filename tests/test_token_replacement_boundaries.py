import pytest

from ajet.context_tracker.base_tracker import replace_token_ids


@pytest.mark.parametrize("tokens", [[7, 2], [1, 7], [2, 7, 1]])
def test_missing_or_reversed_boundaries_cannot_create_a_training_mask(tokens):
    with pytest.raises(ValueError):
        replace_token_ids(tokens, [9, 2], [-0.5, -0.3], [1], [2])


def test_truncated_generation_still_uses_the_template_end_marker():
    tokens, logprobs, mask, truncated = replace_token_ids([1, 7, 2, 8], [9], [-0.5], [1], [2])
    assert tokens == [1, 9, 2, 8]
    assert mask == [0, 1, 0, 0]
    assert len(logprobs) == len(tokens)
    assert truncated
