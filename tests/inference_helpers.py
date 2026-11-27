"""Read exported frames and observe real rollout results in integration tests."""
from contextlib import contextmanager
from pathlib import Path
import shlex
from unittest.mock import patch

import numpy as np
from molrelay.atomic_flow import atomic_rollout


def read_xyz(path):
    lines = Path(path).read_text().splitlines()
    frames = []
    while lines:
        n = int(lines[0])
        meta = dict(part.split('=', 1) for part in shlex.split(lines[1]))
        q = np.array([[float(x) for x in line.split()[1:]] for line in lines[2:n+2]])
        frames.append((meta, q))
        lines = lines[n+2:]
    return frames


@contextmanager
def recorded_rollouts():
    results = []
    def run(*args, **kwargs):
        result = atomic_rollout(*args, **kwargs)
        results.append(result)
        return result
    with patch('molrelay.inference.atomic_rollout', side_effect=run):
        yield results
