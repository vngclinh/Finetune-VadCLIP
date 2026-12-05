"""Restore checksum-pinned tokenizer data without embedding it in notebook source."""
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request


def _sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def ensure_external_assets(runtime_root, local_search_roots=(), cache_root=None):
    root = Path(runtime_root)
    manifest = json.loads((root / 'bundle_manifest.json').read_text(encoding='utf-8'))
    cache = Path(cache_root) if cache_root else Path.home() / '.cache' / 'vadclip_assets'
    restored = []
    for name, asset in manifest.get('external_assets', {}).items():
        target = root / name
        target.resolve().relative_to(root.resolve())
        expected = asset['sha256']
        if target.is_file() and _sha256(target) == expected:
            restored.append(name)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        cached = cache / expected / target.name
        source = cached if cached.is_file() and _sha256(cached) == expected else None
        for directory in local_search_roots:
            if source:
                break
            directory = Path(directory)
            if directory.exists():
                source = next((p for p in directory.rglob(target.name)
                               if p.is_file() and _sha256(p) == expected), None)
        if source is None:
            cached.parent.mkdir(parents=True, exist_ok=True)
            temporary = cached.with_suffix(cached.suffix + '.download')
            try:
                request = urllib.request.Request(asset['url'], headers={'User-Agent': 'VadCLIP-notebook'})
                with urllib.request.urlopen(request, timeout=90) as response, temporary.open('wb') as out:
                    size = 0
                    while True:
                        block = response.read(1024 * 1024)
                        if not block:
                            break
                        size += len(block)
                        if size > asset['bytes']:
                            raise ValueError('Downloaded asset exceeds its pinned size')
                        out.write(block)
                if size != asset['bytes'] or _sha256(temporary) != expected:
                    raise ValueError('Tokenizer asset checksum/size mismatch')
                temporary.replace(cached)
                source = cached
            except Exception as error:
                temporary.unlink(missing_ok=True)
                raise RuntimeError('Cannot obtain the pinned CLIP tokenizer. Enable Internet '
                    'in Kaggle Settings or attach bpe_simple_vocab_16e6.txt.gz as Input.') from error
        shutil.copy2(source, target)
        if _sha256(target) != expected:
            raise ValueError('Restored tokenizer checksum mismatch')
        restored.append(name)
    return restored
