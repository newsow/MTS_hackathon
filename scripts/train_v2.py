"""Train the corrected SFT data on GPU 1 by default."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.train_lora import main

if __name__ == "__main__":
    main("v2")
