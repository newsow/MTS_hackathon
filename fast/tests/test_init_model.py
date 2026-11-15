"""--init-model (continue full fine-tuning from saved weights): argument checks fail fast, before any loading."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from fast.train import main


def rejected(argv):
    with contextlib.redirect_stderr(io.StringIO()) as err:
        try:
            main(argv)
        except SystemExit as e:
            return e.code != 0, err.getvalue()
    return False, ""


class InitModelArgs(unittest.TestCase):
    def test_needs_full_method(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "model.safetensors").write_bytes(b"x")
            bad, msg = rejected(["--output", d, "--method", "lora", "--init-model", d])
        self.assertTrue(bad)
        self.assertIn("--init-model needs --method full", msg)

    def test_needs_saved_weights(self):
        with tempfile.TemporaryDirectory() as d:
            bad, msg = rejected(["--output", d, "--method", "full", "--init-model", d])
        self.assertTrue(bad)
        self.assertIn("no model.safetensors", msg)


if __name__ == "__main__":
    unittest.main()
