"""Optimizer trajectories must match the recorded references in ``tests/golden``.

The references were produced by the optimizers as they were before the interface
refactor (see ``tests/golden/README.md``), so these tests pin the numerical behaviour
of every optimizer configuration across internal changes.
"""

import pytest
import torch

from tests.golden.cases import CASES
from tests.golden.harness import compare, run_case



@pytest.fixture(scope="module")
def golden():
    from pathlib import Path
    return torch.load(Path(__file__).parent / "golden" / "golden_trajectories.pt")


@pytest.mark.parametrize("case", CASES, ids=[c.name for c in CASES])
def test_matches_golden_trajectory(case, golden):
    # Float64 parameters; the rotated and spectral geometries compute in float32.
    compare(golden[case.name], run_case(case), rtol=1e-5, atol=1e-6)
