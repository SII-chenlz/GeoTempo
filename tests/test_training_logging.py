"""Readable configuration and epoch reports with append-only file output."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from molrelay._training.logging import TrainingLog, dataset_description


class TrainingLoggingTests(unittest.TestCase):
    def test_epoch_events_share_one_line_and_resume_appends(self):
        summary = dict(settings=dict(batch_size=64, ema_decay=.999, device="cpu"),
                       recipe=dict(network=dict(width=128, heads=8),
                                   flow=dict(reference_scale=1.0)), parameters=1234)
        record = dict(epoch=2, step=8, train_loss=.125, validation=.25, ema_validation=.375,
                      best=.3, learning_rate=1e-4, next_learning_rate=8e-5,
                      early_stopping_bad_epochs=1, stopped_early=False)
        with tempfile.TemporaryDirectory() as directory:
            console = io.StringIO()
            with redirect_stdout(console), TrainingLog(directory) as log:
                log.configuration(summary)
                log.epoch(record, 1000, 2.5, ('best', 'last'))
                # Reports are readable before closing the active log.
                content = (Path(directory)/"loss.log").read_text()
                self.assertIn("parameters=1234", content)
                self.assertEqual({p.name for p in Path(directory).iterdir()}, {'loss.log', 'experiment.json'})
                saved = json.loads((Path(directory)/'experiment.json').read_text())
                self.assertEqual(saved['settings']['batch_size'], 64)
                self.assertEqual(saved['recipe']['network']['width'], 128)
                self.assertEqual(saved['parameters'], 1234)
                self.assertNotIn("[CONFIG]", console.getvalue())
                for field in ("epoch=2/1000", "train_loss=0.125", "val_loss=0.25",
                              "ema_val_loss=0.375", "lr=0.0001->8e-05", "time=2.5s", "save=best,last"):
                    self.assertIn(field, console.getvalue())
                self.assertEqual(len(console.getvalue().splitlines()), 1)
            with redirect_stdout(io.StringIO()), TrainingLog(directory) as log:
                log.status("Resume: epoch 2/1000")
            self.assertTrue((Path(directory)/"loss.log").read_text().startswith(content))

    def test_resume_preserves_original_experiment_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            summary = dict(parameters=1234, settings=dict(epochs=100, seed=2026),
                           recipe=dict(generation=dict(history_frames=4)), data='/data/aspirin.pt')
            with redirect_stdout(io.StringIO()), TrainingLog(directory) as log:
                log.configuration(summary)
            path = Path(directory)/'experiment.json'
            self.assertTrue(path.is_file())
            original = path.read_bytes()
            summary['settings']['epochs'] = 200
            with redirect_stdout(io.StringIO()), TrainingLog(directory) as log:
                log.configuration(summary)
            self.assertEqual(path.read_bytes(), original)
            saved = json.loads(original)
            self.assertEqual(saved['settings']['epochs'], 100)
            self.assertEqual(saved['recipe']['generation']['history_frames'], 4)
            self.assertEqual(saved['data'], '/data/aspirin.pt')

    def test_dataset_description_uses_stored_trajectory_counts(self):
        summary = dict(parameters=1234, training_windows=10000, validation_windows=2000,
                       dataset_counts=dict(train=5000, val=1000, test=1000))
        self.assertEqual(dataset_description(summary),
                         'dataset train=5000 val=1000 test=1000')

    def test_dataset_description_does_not_call_window_draws_dataset_size(self):
        self.assertEqual(dataset_description(dict(training_windows=10, validation_windows=2)),
                         'windows/epoch train=10 val=2')

    def test_component_report_labels_total_and_fm_without_duplicate_fields(self):
        record = dict(epoch=1, step=2, train_loss=.3, validation=.2, ema_validation=.25,
                      best=.25, learning_rate=1e-4, next_learning_rate=1e-4,
                      early_stopping_bad_epochs=0, stopped_early=False,
                      train_components=dict(fm_loss=.2, local_distance_loss=.2,
                                            weighted_local_distance_loss=.1, total_loss=.3))
        with tempfile.TemporaryDirectory() as directory:
            console = io.StringIO()
            with redirect_stdout(console), TrainingLog(directory) as log:
                log.epoch(record, 2000, 2.)
            text = console.getvalue()
            for field in ('train_loss=0.3 | fm_loss=0.2 | local_loss=0.2',
                          'val_loss=0.2 | ema_val_loss=0.25 | best_ema_val=0.25'):
                self.assertIn(field, text)
            self.assertNotIn('train_total_loss=', text)
            self.assertEqual(len(text.splitlines()), 1)
            self.assertNotIn('save=', text)


if __name__ == "__main__":
    unittest.main()
