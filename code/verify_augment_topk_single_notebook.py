"""Assemble and test the plain-source notebook without Kaggle or feature data."""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import nbformat

ROOT = Path(__file__).resolve().parents[1]


def main():
    path = ROOT / 'code/train_augment_topk_kaggle.ipynb'
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    for c in notebook.cells:
        if c.cell_type == 'code':
            ast.parse(c.source)
            assert not c.outputs
    assert path.stat().st_size < 500_000
    report = dict(notebook=path.name, bytes=path.stat().st_size,
                  cells=len(notebook.cells), packaging='plain_source_cells')
    with tempfile.TemporaryDirectory(prefix='vadclip_plain_notebook_') as tmp:
        root = Path(tmp)
        scope = {}
        exec(notebook.cells[2].source, scope)
        assert len(scope['RUN_CONFIGS']) == 6
        assert scope['RUNS_THIS_SESSION'] == ['tail26_temporal', 'repeat05_temporal']
        scope.update(CODE_OVERRIDE=ROOT / 'VadCLIP', WORK=root / 'working',
                     TEMP=root / 'temp', RESULT_ROOT=root / 'results')
        # Execute dependency checks and every embedded source-writing cell.
        for c in notebook.cells[4:]:
            if c.cell_type != 'code':
                continue
            tree = ast.parse(c.source)
            first = tree.body[0]
            if isinstance(first, ast.Assign):
                targets = first.targets
                if any(isinstance(t, ast.Name) and t.id in (
                        'EXPECTED_SUPPORT', 'MODULE_SOURCES', 'EXPECTED_MODULES')
                       or isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name)
                       and t.value.id == 'MODULE_SOURCES' for t in targets):
                    exec(c.source, scope)
        runtime = scope['RUNTIME_ROOT']
        manifest = json.loads((runtime / 'bundle_manifest.json').read_text())
        report['source_modules'] = len(scope['MODULE_SOURCES'])
        report['runtime_files_verified'] = len(manifest['files'])
        report['runtime_source_id'] = scope['SOURCE_ID']
        for name, expected in manifest['files'].items():
            assert scope['file_sha'](runtime / name) == expected
        for name, source in scope['MODULE_SOURCES'].items():
            assert (runtime / name).read_text(encoding='utf-8') == source
            if name.endswith('.py'):
                ast.parse(source)
        out = ROOT / 'results/results/augment_topk_single_notebook_verification'
        out.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, OMP_NUM_THREADS='1', PYTHONIOENCODING='utf-8')
        for name, command in [('unit_tests', [sys.executable, '-B', '-m', 'unittest',
                'discover', '-s', str(runtime / 'augment_topk/tests'), '-v']),
                ('cli_help', [sys.executable, '-B', str(runtime / 'augment_topk/train.py'), '--help'])]:
            with (out / f'{name}.log').open('w', encoding='utf-8') as log:
                result = subprocess.run(command, cwd=runtime.parent, env=env,
                    stdout=log, stderr=subprocess.STDOUT)
            report[name + '_exit_code'] = result.returncode
            if result.returncode:
                raise RuntimeError(f'{name} failed; see {out / (name + ".log")}')
    report['status'] = 'passed'
    (out / 'verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
