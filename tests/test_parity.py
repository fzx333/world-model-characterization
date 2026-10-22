"""Harness output must match the upstream inference script bit-for-bit (same seed, native/full policy).

Run on a GPU node inside the model's env: pytest tests/test_parity.py --model lingbot
"""

import pytest


@pytest.mark.skip(reason="TODO: implement once the first adapter works")
def test_lingbot_matches_upstream():
    ...
