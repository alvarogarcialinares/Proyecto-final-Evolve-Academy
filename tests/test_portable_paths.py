import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from portable_paths import model_relative_path, resolve_model_path


class PortablePathsTests(unittest.TestCase):
    def test_windows_and_posix_same_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / 'models' / 'candidate.joblib'
            model.parent.mkdir()
            model.write_bytes(b'example')
            for value in (r'models\candidate.joblib', 'models/candidate.joblib'):
                self.assertEqual(resolve_model_path(root, value), model.resolve())
                self.assertEqual(resolve_model_path(root, value).read_bytes(), b'example')

    def test_reject_absolute_and_escape(self):
        for value in (r'C:\models\x.joblib', '/models/x.joblib', r'models\..\x.joblib', '../models/x.joblib', 'data/x.joblib', r'\\server\models\x.joblib', 'models'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                model_relative_path(value)

    def test_reject_symlink_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'models').mkdir()
            (root/'outside.joblib').touch()
            try:
                (root/'models'/'bad.joblib').symlink_to(root/'outside.joblib')
            except OSError:
                self.skipTest('No se pueden crear enlaces simbólicos en este entorno')
            with self.assertRaises(ValueError):
                resolve_model_path(root, 'models/bad.joblib')
