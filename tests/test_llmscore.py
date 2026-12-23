import numpy as np
import pytest

from qepred.llmprompt import Request
from qepred.llmscore import CONTEXT_TOKENS, END_OF_TEXT, grouped, tree


def test_tree_branches_see_only_prefix_and_their_own_tokens():
    layout = tree([10, 11], [([20, 21], [[30], [31, 32, 33]]), ([40], [[50, 51]])])
    # Inputs: EOS, prefix, stem 1, the second continuation without its last token,
    # stem 2, and the first token of its continuation.
    assert layout.ids == [END_OF_TEXT, 10, 11, 20, 21, 31, 32, 40, 50]
    assert layout.positions == [0, 1, 2, 3, 4, 5, 6, 3, 4]
    allowed = layout.allowed
    assert np.array_equal(allowed[:3, :3], np.tril(np.ones((3, 3), dtype=bool)))
    assert allowed[6].nonzero()[0].tolist() == [0, 1, 2, 3, 4, 5, 6]
    assert allowed[7].nonzero()[0].tolist() == [0, 1, 2, 7]  # stem 2 skips stem 1
    assert allowed[8].nonzero()[0].tolist() == [0, 1, 2, 7, 8]
    # Each token is predicted from the row of the token before it on its own branch.
    assert layout.targets == [
        [[(4, 30)], [(4, 31), (5, 32), (6, 33)]],
        [[(7, 50), (8, 51)]],
    ]


def test_tree_rejects_overlong_or_empty_inputs():
    with pytest.raises(ValueError, match="exceeds"):
        tree(list(range(CONTEXT_TOKENS)), [([1], [[2]])])
    with pytest.raises(ValueError, match="empty"):
        tree([1], [([2], [[]])])


def test_grouped_keeps_order_and_drops_repeats():
    a, b, c = Request("p", "s", " x"), Request("p", "s", " y"), Request("p", "t", " x")
    assert grouped([a, b, a, c]) == {"p": {"s": [a, b], "t": [c]}}
