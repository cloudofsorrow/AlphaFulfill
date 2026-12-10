"""Copy exactly existing basic_081–100 for later evaluation; generate nothing."""
from __future__ import annotations
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment_store import atomic_json, panel_fingerprint, read_json


def stage(source, out):
    source, out = source.resolve(), out.resolve()
    if source == out or source in out.parents or out in source.parents:
        raise ValueError('source and output panels must be separate')
    names = [f'basic_{i:03d}' for i in range(81, 101)]
    for seed, name in zip(range(81, 101), names):
        if read_json(source/name/'meta.json')['seed'] != seed or not (source/name/'arrays.npz').is_file():
            raise ValueError('held-out instance does not match its expected seed')
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('output must be new or empty')
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        (out/name).mkdir()
        for filename in ('meta.json', 'arrays.npz'):
            shutil.copyfile(source/name/filename, out/name/filename)
    atomic_json(out/'manifest.json', dict(source=str(source),
        purpose='existing held-out basic_081–100; no newly generated or newly sealed data',
        panel=panel_fingerprint(out)), exclusive=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT/'static/data/instances/basic_set')
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    stage(args.source, args.out_dir)
    print('Copied existing test instances only; no policy evaluation.')


if __name__ == '__main__':
    main()
