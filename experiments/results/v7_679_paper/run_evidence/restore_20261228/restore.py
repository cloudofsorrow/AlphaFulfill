"""Check an archive or restore its files into a fresh directory."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

HERE = Path(__file__).resolve().parent


def consume(archive, hashes, output, seen):
    for member in archive:
        name = member.name
        path = Path(name)
        if path.is_absolute() or '..' in path.parts or name in seen:
            raise ValueError(name)
        expected = hashes.pop(name)
        if member.islnk():
            if seen[member.linkname] != expected:
                raise ValueError(name)
            if output:
                data = (output / member.linkname).read_bytes()
        elif member.isfile():
            data = archive.extractfile(member).read()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(name)
        else:
            raise ValueError(name)
        if output:
            target = output / path
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as f:
                f.write(data)
        seen[name] = expected
    if hashes:
        raise ValueError('Missing files', list(hashes)[:3])


def restore(name, output=None, extra_only=False):
    if output:
        output.mkdir(parents=True, exist_ok=False)
    seen = {}
    base = HERE.parent / name
    if not extra_only and (base / 'archive_index.json').exists():
        idx = json.loads((base / 'archive_index.json').read_text())
        for filename, records in sorted(idx['files'].items()):
            hashes = {r['path']: r['sha256'] for r in records}
            with tarfile.open(base / filename, 'r|gz') as archive:
                consume(archive, hashes, output, seen)
    hashes = {}
    for line in (HERE / (name + '.sha256')).read_text().splitlines():
        checksum, filename = line.split('  ', 1)
        hashes[filename] = checksum
    parts = sorted(HERE.glob(name + '.tar.zst.part*'))
    cmd = ['zstd', '-qdc', '--long=27']
    if parts:
        cmd = ['bash', '-eo', 'pipefail', '-c', 'cat -- "$@" | zstd -qdc --long=27', 'restore', *map(str, parts)]
    else:
        cmd.append(str(HERE / (name + '.tar.zst')))
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout, mode='r|', bufsize=262144) as archive:
            consume(archive, hashes, output, seen)
        proc.stdout.read()
        if proc.wait():
            raise RuntimeError('zstd decompression failed')
    print(name, len(seen), 'files verified', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', choices=sorted(p.stem for p in HERE.glob('*.sha256')))
    parser.add_argument('--output', type=Path, help='New destination. Omit to verify only.')
    args = parser.parse_args()
    restore(args.archive, args.output)
