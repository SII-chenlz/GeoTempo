"""Complete benchmark clips stay independent of model window settings."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from molrelay.atomic_data import AtomicTrajectories, RollingAtomicWindows
from scripts.prepare_md17 import benchmark_indices, prepare_molecule


class MD17PreparationTests(unittest.TestCase):
    def test_indices_match_reference_loader_for_all_splits(self):
        total = 211762
        indices, splits = benchmark_indices(total)
        # Independent reference: tensor slicing and per-sample integer starts.
        raw = torch.arange(total - 1)[::10]
        parts = (raw[:int(len(raw) * .6)], raw[int(len(raw) * .6):int(len(raw) * .8)],
                 raw[int(len(raw) * .8):int(len(raw) * 1.)])
        for split, (part, count) in enumerate(zip(parts, (5000, 1000, 1000))):
            interval = (len(part) - 30 + 1) // count
            expected = torch.stack([part[i * interval:i * interval + 30] for i in range(count)])
            np.testing.assert_array_equal(indices[splits == split], expected.numpy())
        self.assertEqual(indices.shape, (7000, 30))
        self.assertEqual(indices[0, 0], 0)
        self.assertEqual(indices[4999, -1], 100270)
        self.assertEqual(indices[6000, 0], 169410)
        self.assertEqual(indices[-1, -1], 209660)
        self.assertLess(indices[splits == 0].max(), indices[splits == 1].min())
        self.assertLess(indices[splits == 1].max(), indices[splits == 2].min())

    def test_export_preserves_coordinates_atoms_times_and_window_independence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source" / "molecule"
            source.mkdir(parents=True)
            total = 90001
            q = np.arange(total * 2 * 3, dtype=np.float32).reshape(total, 2, 3) / 100
            # Deliberately different cache boundaries: reassemble before applying benchmark splits.
            for name, start, end in (("train", 0, 63000), ("validation", 63000, 72000), ("test", 72000, total)):
                frames = np.arange(start, end)
                np.savez(source / f"{name}.npz", q=q[start:end], times=frames * .5,
                         frame_indices=frames, atomic_numbers=np.array([1, 8]), masses=np.array([1., 16.]))
            originals = {p: p.read_bytes() for p in source.iterdir()}
            report = prepare_molecule(root / "source", root / "output", "molecule")
            self.assertEqual(report["shape"], [7000, 30, 2, 3])
            data = AtomicTrajectories.load(root / "output" / "molecule.pt")
            saved = data.values
            indices, splits = benchmark_indices(total)
            np.testing.assert_array_equal(saved["q"].numpy(), q[indices])
            np.testing.assert_array_equal(saved["original_frame_indices"].numpy(), indices)
            np.testing.assert_array_equal(saved["times"].numpy(), indices * .5)
            np.testing.assert_array_equal(saved["splits"].numpy(), splits)
            self.assertEqual(saved["atomic_numbers"][0].tolist(), [1, 8])
            self.assertEqual(saved["metadata"]["centering"], "none")
            self.assertNotIn("model_history_frames", saved["metadata"])
            self.assertNotIn("training_lag_range", saved["metadata"])
            test = saved["q"][saved["splits"] == 2]
            self.assertEqual(tuple(test[:, :10].shape), (1000, 10, 2, 3))
            self.assertEqual(tuple(test[:, 10:].shape), (1000, 20, 2, 3))
            for length, lag in ((4, 7), (11, 2)):
                windows = RollingAtomicWindows(data, length, lag_range=[1, lag], max_windows=5)
                self.assertEqual(windows[0]["q"].shape[0], length)
            bounds = [1, 3]
            with self.assertRaisesRegex(ValueError, r"11-frame windows require 31 frames.*has 30"):
                RollingAtomicWindows(data, 11, lag_range=bounds)
            self.assertEqual(bounds, [1, 3])
            with self.assertRaisesRegex(ValueError, r"stride 3.*require 31 frames.*has 30"):
                RollingAtomicWindows(data, 11, stride=3, split=2)
            self.assertEqual(tuple(saved["q"].shape), (7000, 30, 2, 3))
            with self.assertRaises(FileExistsError):
                prepare_molecule(root / "source", root / "output", "molecule")
            for path, content in originals.items():
                self.assertEqual(path.read_bytes(), content)

    def test_short_sources_are_reported_instead_of_reducing_clip_count(self):
        with self.assertRaisesRegex(ValueError, "cannot supply 5000"):
            benchmark_indices(1000)


if __name__ == "__main__":
    unittest.main()
