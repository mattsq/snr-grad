"""Regenerate ``golden_trajectories.pt`` from the cases (run from the repository root)."""

import torch

from tests.golden.cases import CASES
from tests.golden.harness import run_case

if __name__ == "__main__":
    results = {case.name: run_case(case) for case in CASES}
    for name, out in results.items():
        extra = {k: v for k, v in out.items() if k in ("frozen", "stats")}
        print(f"{name:34s} {sum(map(sum, extra.get('frozen', [])))} {out['thresholds'][0]}"
              f" mean_gate={extra.get('stats', {}).get('mean_gate')}")
    torch.save(results, "tests/golden/golden_trajectories.pt")
