"""The public interface accepts atomic coordinate generation only."""

from contextlib import redirect_stderr, redirect_stdout
import io
import unittest

from molrelay.cli import main
from molrelay.configuration import validate_causal_config
from molrelay.experiment import default_recipe


class InterfaceTests(unittest.TestCase):
    def test_default_history_capacity_and_single_frame_history(self):
        config = default_recipe()
        self.assertEqual(config["generation"]["history_frames"], 8)
        config["generation"]["history_frames"] = 1
        validate_causal_config(config)
        config["generation"]["history_frames"] = 0
        with self.assertRaisesRegex(ValueError, "history_frames"):
            validate_causal_config(config)

    def test_nonatomic_generation_is_rejected(self):
        config = dict(generation=dict(representation='residue_frames',
            history_frames=3, stride=1, time_unit='ps'))
        with self.assertRaisesRegex(ValueError, 'atomic_positions'):
            validate_causal_config(config)

    def test_retired_conversion_is_not_a_command(self):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                main(['convert-backbone', '--help'])
        self.assertEqual(caught.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
