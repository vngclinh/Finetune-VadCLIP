"""Tokenizer restore is checksum-pinned and independent of training code."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from VadCLIP.augment_topk.assets import ensure_external_assets


class AssetTests(unittest.TestCase):
    def manifest(self, root, data):
        name = 'src/clip/bpe_simple_vocab_16e6.txt.gz'
        (root / 'bundle_manifest.json').write_text(json.dumps(dict(external_assets={
            name: dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                       url='https://example.invalid/tokenizer')})))
        return name

    def test_attached_matching_asset_restores_without_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = self.manifest(root, b'tokenizer')
            attached = root / 'input'
            attached.mkdir()
            (attached / Path(name).name).write_bytes(b'tokenizer')
            with mock.patch('urllib.request.urlopen', side_effect=AssertionError('network')):
                self.assertEqual(ensure_external_assets(root, [attached], root / 'cache'), [name])
                self.assertEqual((root / name).read_bytes(), b'tokenizer')
                ensure_external_assets(root, cache_root=root / 'cache')

    def test_download_is_verified_and_cached(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = self.manifest(root, b'tokenizer')
            with mock.patch('urllib.request.urlopen', return_value=io.BytesIO(b'tokenizer')) as get:
                ensure_external_assets(root, cache_root=root / 'cache')
                get.assert_called_once()
            (root / name).unlink()
            with mock.patch('urllib.request.urlopen', side_effect=AssertionError('network')):
                ensure_external_assets(root, cache_root=root / 'cache')
            self.assertEqual((root / name).read_bytes(), b'tokenizer')

    def test_corrupt_download_is_rejected_without_installing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = self.manifest(root, b'tokenizer')
            with mock.patch('urllib.request.urlopen', return_value=io.BytesIO(b'corrupted')):
                with self.assertRaisesRegex(RuntimeError, 'Enable Internet'):
                    ensure_external_assets(root, cache_root=root / 'cache')
            self.assertFalse((root / name).exists())
            self.assertFalse(list((root / 'cache').rglob('*.download')))


if __name__ == '__main__':
    unittest.main()
