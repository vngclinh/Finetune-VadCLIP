"""Build one readable Kaggle notebook using the established pinned-source layout."""
import ast
import hashlib
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[1]
VAD = ROOT / 'VadCLIP'


def cell(kind, source):
    source = textwrap.dedent(source).strip() + '\n'
    item = dict(cell_type=kind, metadata={}, source=source.splitlines(keepends=True))
    if kind == 'code':
        ast.parse(source)
        item.update(execution_count=None, outputs=[])
    return item

COMMIT = 'e8aa5271a4ea2a2591a2f421c7074a59f01b3dcb'
SUPPORT = [
    'src/model.py', 'src/clip/__init__.py', 'src/clip/clip.py',
    'src/clip/model.py', 'src/clip/simple_tokenizer.py',
    'src/clip/bpe_simple_vocab_16e6.txt.gz', 'src/utils/tools.py',
    'src/utils/layers.py', 'src/utils/dataset_augment.py',
    'src/utils/ucf_detectionMAP.py', 'src/ucf_test_description.py',
    'src/ucf_train_augment.py', 'list/ucf_CLIP_rgb_relative.csv',
    'list/ucf_CLIP_rgbtest_relative.csv', 'list/Temporal_Anomaly_Annotation.txt',
    'list/make_gt_ucf_relative.py',
]


def normalized_bytes(path):
    data = Path(path).read_bytes()
    return data if str(path).endswith('.gz') else data.replace(b'\r\n', b'\n')


def source_cell(name, source):
    # Real, readable source text in the notebook; no compression or encoding.
    if "'''" in source or source.endswith('\\'):
        literal = repr(source)
    else:
        literal = "r'''" + source + "'''"
    return cell('code', f'MODULE_SOURCES[{name!r}] = {literal}')


def main():
    # Standalone manifest avoids depending on a locally archived notebook.
    provenance = json.loads((VAD / 'augment_topk/support_provenance.json').read_text(encoding='utf-8'))
    assert provenance['commit'] == COMMIT
    support_hashes = provenance['sha256_lf']
    assert set(support_hashes) == set(SUPPORT)
    for name, expected in support_hashes.items():
        assert hashlib.sha256(normalized_bytes(VAD / name)).hexdigest() == expected, name
    modules = {
        'temporal_frame_repeat/temporal_frame_repeat.py': (VAD / 'temporal_frame_repeat/temporal_frame_repeat.py').read_text(encoding='utf-8'),
    }
    for path in sorted((VAD / 'augment_topk').rglob('*')):
        if path.is_file() and '__pycache__' not in path.parts and (
                path.suffix == '.py' or path.name == 'upstream_provenance.json'):
            modules[path.relative_to(VAD).as_posix()] = path.read_text(encoding='utf-8')
    hashes = {name: hashlib.sha256(text.encode()).hexdigest() for name, text in modules.items()}
    cells = [
        cell('markdown', '''# VadCLIP augment kết hợp Temporal K, Soft Top K và Multi K

        Một notebook chứa sáu tổ hợp, theo cùng cấu trúc notebook frame-repeat trước đây:
        cấu hình → lấy dependency gốc từ commit khóa → ghi code thí nghiệm từ các cell
        văn bản → kiểm tra dữ liệu/test → train → tổng hợp. Không có base64, ZIP hoặc
        dataset chứa code. Chỉ Add Input feature UCF-Crime, bật GPU và Internet.

        Mặc định chạy **tail26 + Temporal-A** rồi **repeat 5%, g=4, cắt cuối + Temporal-A**.
        Đổi RUNS_THIS_SESSION để chạy Soft/Multi ở phiên khác. Không chạy baseline hoặc
        top-k đơn lẻ. Cả hai view chung model, loss C/A trung bình hai view; text loss
        một lần; consistency bằng 0.

        Temporal-A: C hard top-k; A segment/kernel 3 + TV 0.05 trên view gốc từ epoch 1.
        Soft: C/A nhiệt độ 1, không segment/TV. Multi: C/A ở 1%,5%,10%,20%, không segment/TV.
        Best chọn theo AUC C giữa epoch; cuối epoch rewind model best nhưng giữ optimizer.
        Lưu/chấm lại selected và final trước rewind. Đây là giao thức thăm dò trên test.
        '''),
        cell('markdown', '## 1. Cấu hình và danh sách run'),
        cell('code', f'''
from pathlib import Path
import hashlib, json, os, shutil, subprocess, sys

NOTEBOOK_RELEASE = 'augment_topk_single_plain_v1'
SEED = 234
MAX_EPOCH = 10
BATCH_SIZE = 64
NUM_WORKERS = 4
RUN_SMOKE_TEST = True
EXPERIMENT_LABEL = 'augment_topk_single_s234_v1'
RUN_CONFIGS = {{
    'tail26_temporal': {{'augmentation': 'tail26', 'pooling': 'temporal'}},
    'repeat05_temporal': {{'augmentation': 'repeat05', 'pooling': 'temporal'}},
    'tail26_soft': {{'augmentation': 'tail26', 'pooling': 'soft'}},
    'repeat05_soft': {{'augmentation': 'repeat05', 'pooling': 'soft'}},
    'tail26_multi': {{'augmentation': 'tail26', 'pooling': 'multi'}},
    'repeat05_multi': {{'augmentation': 'repeat05', 'pooling': 'multi'}},
}}
RUNS_THIS_SESSION = ['tail26_temporal', 'repeat05_temporal']
# Phiên Soft: ['tail26_soft', 'repeat05_soft']
# Phiên Multi: ['tail26_multi', 'repeat05_multi']
# Có thể giữ đúng một tên run nếu cần tách phiên.
CODE_OVERRIDE = None   # tùy chọn: thư mục VadCLIP có dependency đúng commit khóa
FEATURE_OVERRIDE = None # tùy chọn: thư mục gốc feature nếu không muốn tự tìm
INPUT_ROOT = Path('/kaggle/input')
WORK = Path('/kaggle/working')
TEMP = Path('/kaggle/temp') if Path('/kaggle/temp').exists() else Path('/tmp')
RESULT_ROOT = WORK / EXPERIMENT_LABEL
GITHUB_REPO = 'https://github.com/vngclinh/Finetune-VadCLIP.git'
CODE_COMMIT = {COMMIT!r}
if not RUNS_THIS_SESSION or len(set(RUNS_THIS_SESSION)) != len(RUNS_THIS_SESSION):
    raise ValueError('Danh sách run phải không rỗng và không trùng')
if set(RUNS_THIS_SESSION) - set(RUN_CONFIGS):
    raise ValueError('Tên run không có trong RUN_CONFIGS')
print(NOTEBOOK_RELEASE, '| runs:', RUNS_THIS_SESSION)
'''),
        cell('markdown', '## 2. Dependency VadCLIP gốc khóa commit như notebook trước'),
        cell('code', f'''
EXPECTED_SUPPORT = {json.dumps(support_hashes, indent=4)}

def file_sha(path, normalized=False):
    if normalized:
        return hashlib.sha256(Path(path).read_bytes().replace(b'\\r\\n', b'\\n')).hexdigest()
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

if CODE_OVERRIDE is None:
    clone = TEMP / ('vadclip_augment_topk_source_' + CODE_COMMIT[:12])
    if not (clone / '.git').exists():
        clone.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'init', str(clone)], check=True)
        subprocess.run(['git', '-C', str(clone), 'remote', 'add', 'origin', GITHUB_REPO], check=True)
        subprocess.run(['git', '-C', str(clone), 'fetch', '--depth', '1', 'origin', CODE_COMMIT], check=True)
        subprocess.run(['git', '-C', str(clone), 'checkout', '--detach', 'FETCH_HEAD'], check=True)
    actual = subprocess.check_output(['git', '-C', str(clone), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != CODE_COMMIT:
        raise RuntimeError('Git cache khác commit khóa; chọn cache khác hoặc CODE_OVERRIDE đúng')
    CODE_ROOT = clone / 'VadCLIP'
else:
    CODE_ROOT = Path(CODE_OVERRIDE)
bad = [name for name, expected in EXPECTED_SUPPORT.items()
       if not (CODE_ROOT / name).is_file()
       or file_sha(CODE_ROOT / name, normalized=not name.endswith('.gz')) != expected]
if bad:
    raise RuntimeError('Dependency sai checksum: ' + str(bad))
print('Dependency verified:', CODE_COMMIT)
'''),
        cell('markdown', '''## 3. Code thí nghiệm trực tiếp trong notebook

        Các cell sau chứa mã Python nguyên văn theo module. Cell ghi file ở cuối phần
        này tạo runtime trong /kaggle/working, tương tự ADDON_FILES ở notebook cũ.
        Không cần upload hay push các module mới lên GitHub.
        '''),
        cell('code', 'MODULE_SOURCES = {}'),
    ]
    for name, text in modules.items():
        cells.append(cell('markdown', '### ' + name))
        cells.append(source_cell(name, text))
    cells += [
        cell('markdown', '## 4. Ghi module và kiểm tra bản runtime'),
        cell('code', f'''
EXPECTED_MODULES = {json.dumps(hashes, indent=4)}
for name, text in MODULE_SOURCES.items():
    if hashlib.sha256(text.encode()).hexdigest() != EXPECTED_MODULES[name]:
        raise RuntimeError('Code cell đã thay đổi: ' + name + '; rebuild notebook để cập nhật checksum')
protocol = dict(release=NOTEBOOK_RELEASE, commit=CODE_COMMIT,
                dependencies=EXPECTED_SUPPORT, modules=EXPECTED_MODULES)
SOURCE_ID = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:12]
RUNTIME_ROOT = WORK / 'augment_topk_single_runtime' / SOURCE_ID / 'VadCLIP'
RUNTIME_ROOT.mkdir(parents=True, exist_ok=True)
for name in EXPECTED_SUPPORT:
    target = RUNTIME_ROOT / name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(CODE_ROOT / name, target)
for name, text in MODULE_SOURCES.items():
    target = RUNTIME_ROOT / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(text.encode('utf-8'))
# Tương thích setuptools mới; phép tính CLIP giữ nguyên.
clip_file = RUNTIME_ROOT / 'src/clip/clip.py'
clip_text = clip_file.read_text(encoding='utf-8').replace(
    'from pkg_resources import packaging', 'import packaging.version')
clip_file.write_bytes(clip_text.encode('utf-8'))
runtime_files = {{name: file_sha(RUNTIME_ROOT / name)
                 for name in sorted(set(EXPECTED_SUPPORT) | set(MODULE_SOURCES))}}
(RUNTIME_ROOT / 'bundle_manifest.json').write_text(json.dumps(dict(
    protocol=protocol, files=runtime_files), indent=2, sort_keys=True), encoding='utf-8')
sys.path.insert(0, str(RUNTIME_ROOT / 'augment_topk'))
print('Runtime:', RUNTIME_ROOT)
print('Result:', RESULT_ROOT)
'''),
        cell('markdown', '## 5. Môi trường, feature và ground truth'),
        cell('code', '''
import importlib.util
missing = [name for name in ('ftfy', 'regex', 'packaging')
           if importlib.util.find_spec(name) is None]
if missing:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *missing], check=True)
import torch
if not torch.cuda.is_available():
    raise RuntimeError('Bật GPU trong Kaggle Settings trước khi train')
from kaggle_runtime import prepare, run_command, run_group, summarize
FEATURES, DATA_IDENTITY = prepare(RUNTIME_ROOT, INPUT_ROOT, RESULT_ROOT, FEATURE_OVERRIDE)
print('Feature root:', FEATURES)
print('Torch:', torch.__version__, '| GPU:', torch.cuda.get_device_name(0))
'''),
        cell('markdown', '''## 6. Kiểm tra trước khi train

        Unit tests dùng model nhỏ, không train baseline trên UCF-Crime. Smoke test
        hai bước với CLIPVAD thật chạy ngay trước mỗi tổ hợp khi RUN_SMOKE_TEST=True.
        '''),
        cell('code', '''
run_command([sys.executable, '-B', '-m', 'unittest', 'discover',
             '-s', RUNTIME_ROOT / 'augment_topk/tests', '-v'],
            RESULT_ROOT / 'unit_tests.log', RUNTIME_ROOT)
'''),
        cell('markdown', '''## 7. Chạy các tổ hợp trong phiên

        Chạy tuần tự và khởi tạo lại seed/model cho mỗi run. LR 2e-5, scheduler [4,8]×0.1,
        AMP tắt. Run dở không tự resume; đổi EXPERIMENT_LABEL để chạy lại từ đầu.
        Chỉ bỏ qua run hoàn tất khi chữ ký và checksum artifact khớp.
        '''),
        cell('code', '''
for name in RUNS_THIS_SESSION:
    config = RUN_CONFIGS[name]
    print('Running:', name, config, flush=True)
    run_group(RUNTIME_ROOT, FEATURES, RESULT_ROOT, DATA_IDENTITY,
              config['pooling'], [config['augmentation']], SEED,
              MAX_EPOCH, BATCH_SIZE, NUM_WORKERS, smoke=RUN_SMOKE_TEST)
'''),
        cell('markdown', '## 8. Kết quả selected và final từ checkpoint thật'),
        cell('code', '''
import pandas as pd
rows = summarize(RESULT_ROOT)
if rows:
    display(pd.DataFrame(rows).round(4))
else:
    print('Chưa có run hoàn tất')
print('Output:', RESULT_ROOT)
for path in sorted(RESULT_ROOT.glob('*/*')):
    if path.is_file():
        print(path.relative_to(RESULT_ROOT), round(path.stat().st_size / 1e6, 2), 'MB')
'''),
        cell('markdown', '''AUC/AP trong bảng tổng hợp là %, mAP giữ đơn vị %.
        Mỗi run lưu model_selected.pth, model_final.pth, metrics.csv, config.json,
        selected_evaluation.json, final_evaluation.json, summary.json và completed.json.
        Giữ ranked_results_percent.csv cùng log và Output khi Save Version.
        Không có run baseline hoặc top-k đơn lẻ trong danh sách cấu hình.
        '''),
    ]
    notebook = dict(cells=cells, metadata=dict(
        kernelspec=dict(display_name='Python 3', language='python', name='python3'),
        language_info=dict(name='python', version='3.11'), accelerator='GPU',
        augment_topk=dict(release='augment_topk_single_plain_v1', packaging='plain_source_cells',
                         no_baseline=True, pinned_commit=COMMIT)), nbformat=4, nbformat_minor=4)
    data = (json.dumps(notebook, indent=1, ensure_ascii=False) + '\n').encode('utf-8')
    assert len(data) < 500_000
    path = ROOT / 'code/train_augment_topk_kaggle.ipynb'
    path.write_bytes(data)
    print(path.name, len(data), 'bytes, cells:', len(cells), 'embedded modules:', len(modules))


if __name__ == '__main__':
    main()
