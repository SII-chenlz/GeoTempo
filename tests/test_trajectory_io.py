import tempfile
import unittest
from pathlib import Path

import mdtraj as md
import numpy as np
import torch


class TrajectoryExportTests(unittest.TestCase):
    def test_xyz_preserves_atom_order_angstrom_coordinates_and_frame_count(self):
        from molrelay.trajectory_io import write_xyz
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'sample.xyz'
            q = torch.tensor([[[0., 0., 0.], [1., 2., 3.]],
                              [[.1, .2, .3], [1.1, 2.2, 3.3]]], dtype=torch.float64)
            write_xyz(path, q, torch.tensor([8, 1]), times=[10., 15.], time_unit='fs')
            text = path.read_text().splitlines()
            self.assertEqual(text[0], '2')
            self.assertIn('Time=10', text[1])
            self.assertEqual(text[2].split()[0], 'O')
            self.assertEqual(text[3].split()[0], 'H')
            loaded = md.load_xyz(str(path), top=self.topology())
            np.testing.assert_allclose(loaded.xyz*10, q.numpy(), atol=1e-6)
            with self.assertRaises(FileExistsError):
                write_xyz(path, q, [8, 1])

    @staticmethod
    def topology():
        top = md.Topology()
        residue = top.add_residue('MOL', top.add_chain())
        top.add_atom('O', md.element.oxygen, residue)
        top.add_atom('H', md.element.hydrogen, residue)
        return top

    def test_invalid_coordinates_and_padding_are_not_exported(self):
        from molrelay.trajectory_io import write_xyz
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'invalid.xyz'
            for q, z in ((torch.zeros(2, 2, 3), [8, 0]),
                         (torch.full((2, 2, 3), float('nan')), [8, 1]),
                         (torch.zeros(2, 2, 2), [8, 1])):
                with self.subTest(z=z), self.assertRaises(ValueError):
                    write_xyz(path, q, z)
                self.assertFalse(path.exists())
