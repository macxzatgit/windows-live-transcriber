# -*- mode: python ; coding: utf-8 -*-
# One-file build: produces a single dist\WindowsLiveTranscriber.exe.
# The model (cohere-transcribe-2.0-nano-Q8_0.gguf) must sit next to the EXE
# (build-exes.ps1 links/copies it there after building).
#
# Trade-off vs the folder build (WindowsLiveTranscriber.spec): a one-file EXE
# unpacks its ~175 MB of dependencies to a temp folder on every launch, so
# startup takes a few seconds. The folder build starts instantly. Keep the
# `excludes` list in sync with WindowsLiveTranscriber.spec.
from PyInstaller.utils.hooks import collect_all
from PyInstaller.utils.hooks import copy_metadata

datas = []
binaries = []
hiddenimports = []
datas += copy_metadata('transcribe-cpp')
datas += copy_metadata('transcribe-cpp-native')
tmp_ret = collect_all('transcribe_cpp')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('transcribe_cpp_native')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('pyaudiowpatch')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]


a = Analysis(
    ['live_system_audio.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # The app only needs numpy, scipy.signal, pyaudiowpatch and transcribe_cpp.
    # The dev venv also carries a large ML/audio stack (torch, transformers,
    # librosa, numba, ...). PyInstaller's static analysis pulls some of it in
    # anyway (notably scipy's array_api_compat does `import torch`), so we
    # exclude the unneeded top-level packages explicitly. Excluded modules are
    # not traversed, which prunes their whole dependency subtrees. Keep this
    # list in sync with WindowsLiveTranscriber.spec.
    excludes=[
        # deep-learning / LLM stack
        'torch', 'torchaudio', 'transformers', 'tokenizers', 'safetensors',
        'huggingface_hub', 'hf_xet', 'accelerate', 'kernels',
        # audio / VAD stack
        'librosa', 'soundfile', 'soxr', 'silero_vad', 'audioread',
        # numerical / ML utility stack
        'numba', 'llvmlite', 'onnxruntime', 'sklearn', 'pooch', 'narwhals',
        'networkx', 'sympy', 'mpmath', 'fsspec', 'filelock', 'joblib',
        'threadpoolctl', 'lazy_loader', 'cloudpickle', 'msgpack', 'protobuf',
        'google', 'flatbuffers', 'decorator', 'psutil',
        # web / CLI / config stack (pulled in only via the above)
        'pydantic', 'pydantic_core', 'annotated_types', 'annotated_doc',
        'typing_inspection', 'typer', 'rich', 'pygments', 'markdown_it',
        'mdurl', 'click', 'requests', 'urllib3', 'certifi',
        'charset_normalizer', 'idna', 'httpx2', 'httpcore2', 'h11', 'anyio',
        'truststore', 'platformdirs', 'tomlkit', 'tqdm', 'yaml', 'regex',
        'jinja2', 'markupsafe', 'colorama',
    ],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='WindowsLiveTranscriber',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)