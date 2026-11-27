"""Line-buffered training output with concise terminal status messages."""

from contextlib import ExitStack, redirect_stderr, redirect_stdout
from datetime import datetime
import json
from pathlib import Path
import sys
import traceback


def dataset_description(summary):
    """Describe stored trajectories separately from sampled window counts."""
    counts = summary.get('dataset_counts')
    if counts is not None:
        return 'dataset '+' '.join(f'{split}={counts[split]}' for split in ('train', 'val', 'test'))
    return (f"windows/epoch train={summary['training_windows']} "
            f"val={summary['validation_windows']}")


class TrainingLog:
    def __init__(self, output):
        self.path = Path(output)/"loss.log"

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.console = sys.stdout
        self.stack = ExitStack()
        self.stream = self.stack.enter_context(self.path.open("a", encoding="utf-8", buffering=1))
        self.stack.enter_context(redirect_stdout(self.stream))
        self.stack.enter_context(redirect_stderr(self.stream))
        return self

    def event(self, message):
        line = f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] {message}"
        print(line, file=self.stream, flush=True)
        return line

    def status(self, message):
        print(self.event(message), file=self.console, flush=True)

    def configuration(self, summary):
        path = self.path.with_name('experiment.json')
        if not path.exists():
            content = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)+'\n'
            temporary = path.with_suffix('.json.tmp')
            temporary.write_text(content, encoding='utf-8')
            temporary.replace(path)
        self.event(f"[CONFIG] parameters={summary['parameters']}")

    def epoch(self, record, total_epochs, duration_seconds, saved=()):
        parts = record.get('train_components', {})
        fields = [f"epoch={record['epoch']}/{total_epochs}", f"step={record['step']}",
                  f"train_loss={record['train_loss']:.6g}"]
        if 'fm_loss' in parts:
            fields.append(f"fm_loss={parts['fm_loss']:.6g}")
        if 'local_distance_loss' in parts:
            fields.append(f"local_loss={parts['local_distance_loss']:.6g}")
        learning_rate = f"lr={record['learning_rate']:.6g}"
        if record['next_learning_rate'] != record['learning_rate']:
            learning_rate += f"->{record['next_learning_rate']:.6g}"
        if 'validation' in record:
            fields.extend([f"val_loss={record['validation']:.6g}", f"ema_val_loss={record['ema_validation']:.6g}"])
        if 'ema_rollout_ade' in record:
            fields.extend([f"ema_rollout_ade={record['ema_rollout_ade']:.6g}",
                           f"ema_rollout_fde={record['ema_rollout_fde']:.6g}"])
        if record.get('rollout_validation_failed'):
            fields.append('rollout_validation=failed')
        best_label = 'best_rollout_ade' if record.get('checkpoint_metric') == 'rollout_ade' else 'best_ema_val'
        fields.extend([f"{best_label}={record['best']:.6g}", learning_rate,
                       f"bad_epochs={record['early_stopping_bad_epochs']}",
                       f"time={duration_seconds:.1f}s"])
        if saved:
            fields.append('save='+','.join(saved))
        if record['stopped_early']:
            fields.append('stop=patience')
        self.status("[EPOCH] "+" | ".join(fields))

    def __exit__(self, kind, value, tb):
        try:
            if kind is not None:
                traceback.print_exception(kind, value, tb, file=self.stream)
                self.status(f"Stopped: {kind.__name__}: {value}; details: {self.path}")
        finally:
            self.stack.close()
        return False
