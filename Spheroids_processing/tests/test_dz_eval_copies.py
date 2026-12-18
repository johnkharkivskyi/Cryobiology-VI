import hashlib
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
COPIES = (
    REPO / "dead_zones_unet" / "dzseg" / "dz_eval.py",
    REPO / "dead_zones_instanseg" / "notebooks" / "dz_eval.py",
)


class DzEvalCopiesTest(unittest.TestCase):
    """dz_eval.py is the team's metric module. Its two copies must stay identical,
    otherwise the U-Net and InstanSeg metrics stop being comparable."""

    def test_copies_identical(self):
        # compare without line endings: a Windows checkout (core.autocrlf) may give the copies CRLF or LF
        digests = {
            p.relative_to(REPO).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in COPIES
        }
        self.assertEqual(len(set(digests.values())), 1, f"dz_eval.py copies differ: {digests}")


if __name__ == "__main__":
    unittest.main()
