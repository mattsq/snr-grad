# Golden trajectories

`golden_trajectories.pt` holds parameter trajectories, final statistics, freeze flags
and thresholds for every case in `cases.py`, run by `harness.run_case`. They were
produced by the optimizer implementations before the interface refactor, so
`tests/test_golden.py` checks that later internal changes keep every configuration's
numerical behaviour.

Regenerate them (`python -m tests.golden.make_golden` from the repository root) only
when a behaviour change is intended, and say so in the commit message.
