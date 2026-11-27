"""Train or resume complete epochs from one compact configuration."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
from molrelay.checkpoint import restore_recipe
from molrelay.experiment import Experiment
from molrelay._training.engine import main

if __name__ == "__main__":
    main(Experiment, restore_recipe=restore_recipe)
