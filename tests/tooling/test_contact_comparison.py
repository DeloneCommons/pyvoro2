"""Candidate-source controls for the G1p comparison harness."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
KERNELS = ('contact_geometry', 'boundary_attribution')
SOURCE = ROOT / 'src/pyvoro2/_internal'
SCRIPT = '''
import importlib.util
import json
from pathlib import Path
import sys

import pyvoro2._internal as internal

root, foreign_name, foreign_path, entry = sys.argv[1:]
root = Path(root)
# Execute real source modules in a fresh process. This also supports CI's
# installed package, with native extensions outside the candidate checkout.
for name in ('contact_geometry', 'boundary_attribution'):
    path = (Path(foreign_path) if name == foreign_name else
            root / 'src/pyvoro2/_internal/../_internal' / (name + '.py'))
    qualified = 'pyvoro2._internal.' + name
    spec = importlib.util.spec_from_file_location(qualified, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[qualified] = module
    spec.loader.exec_module(module)
    setattr(internal, name, module)

sys.path.insert(0, str(root / 'benchmarks'))
import contact_comparison as harness

if foreign_name:
    # A mismatch must fail before even trying to access this baseline.
    getattr(harness, entry)(root / 'nonexistent-baseline')
else:
    harness.load_baseline(root)
    print(json.dumps(harness.provenance(root)))
'''


def run_control(tmp_path, name='', foreign_path='', entry=''):
    return subprocess.run(
        [sys.executable, '-O', '-c', SCRIPT, str(ROOT), name,
         str(foreign_path), entry], cwd=tmp_path, text=True, capture_output=True)


def test_candidate_source_provenance(tmp_path):
    result = run_control(tmp_path)
    assert result.returncode == 0, result.stderr
    metadata = json.loads(result.stdout)
    for name in KERNELS:
        path = (SOURCE / (name + '.py')).resolve()
        kernel = metadata['kernels'][path.relative_to(ROOT).as_posix()]
        assert kernel['candidate_path'] == str(path)
        assert kernel['candidate'] == hashlib.sha256(path.read_bytes()).hexdigest()
    # Native paths are recorded and hashed, with no checkout restriction.
    for native in metadata['native'].values():
        assert native['sha256'] == hashlib.sha256(
            Path(native['path']).read_bytes()).hexdigest()


@pytest.mark.parametrize('name', KERNELS)
@pytest.mark.parametrize('entry', ('load_baseline', 'provenance'))
def test_foreign_candidate_source_is_rejected(tmp_path, name, entry):
    foreign = tmp_path / (name + '.py')
    foreign.write_bytes((SOURCE / foreign.name).read_bytes())
    result = run_control(tmp_path, name, foreign, entry)
    assert result.returncode != 0
    assert f'RuntimeError: Candidate kernel pyvoro2._internal.{name}' in result.stderr
    assert f'imported from {foreign.resolve()}' in result.stderr
    assert f'expected {(SOURCE / foreign.name).resolve()}' in result.stderr
