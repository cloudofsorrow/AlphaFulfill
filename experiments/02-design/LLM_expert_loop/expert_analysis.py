"""Local, audited expert experiments; no changes to the evolution run ledger."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import runpy
import signal
import socket
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from expert_loop_unrestricted import RunLock, atomic_json, read_json, sha256, tree_hashes, assert_equal, redact
from experiment_store import utc_now


def run_analysis(session, script, *, timeout_seconds=600, script_args=()):
    """Run only a review-stage .py file under that review's analysis_tmp."""
    if type(timeout_seconds) is not int or not 1 <= timeout_seconds <= 600:
        raise ValueError('analysis timeout must be between 1 and 600 seconds')
    with RunLock(session.control / 'analysis-execution'):
        session.check_fixed()
        state = session.state()
        if state['state'] != 'awaiting_review':
            raise ValueError('expert tests are allowed only while awaiting review')
        generation = state['generation']
        round_dir = session.workspace / 'rounds' / f'g{generation:05d}'
        analysis = round_dir / 'analysis_tmp'
        raw = Path(script)
        if not raw.is_absolute():
            raw = session.workspace / raw if (session.workspace / raw).exists() else analysis / raw
        if raw.is_symlink():
            raise ValueError('analysis script cannot be a symlink')
        path = raw.resolve()
        if not path.is_relative_to(analysis.resolve()) or not path.is_file() or path.suffix != '.py':
            raise ValueError('script must be a Python file inside the current analysis_tmp')
        guard = read_json(session.control / f'guard-g{generation:05d}.json')
        def protected():
            session.check_fixed()
            assert_equal('review packet', guard['packet'], tree_hashes(round_dir / 'packet'))
            assert_equal('review run', guard['run'], tree_hashes(session.run, skip={'.run.lock'}))
        protected()
        identifier = uuid.uuid4().hex
        audit = session.control / 'expert_analysis' / f'g{generation:05d}' / identifier
        audit.mkdir(parents=True)
        (audit / 'script.py').write_bytes(path.read_bytes())
        digest = sha256(audit / 'script.py')
        record = dict(schema_version=1, analysis_id=identifier, generation=generation,
            script=str(path.relative_to(session.workspace)), script_sha256=digest,
            script_args=list(script_args), timeout_seconds=timeout_seconds,
            started_at=utc_now(), status='running', extra_model_calls_allowed=False,
            note='Expert test only; results do not replace evolution fitness/evaluations.')
        atomic_json(audit / 'record.json', record)
        environment = {key:value for key,value in os.environ.items() if not (
            key.upper().startswith(('LLM_', 'OPENAI_', 'DEEPSEEK_', 'ANTHROPIC_', 'AWS_', 'AZURE_'))
            or any(word in key.upper() for word in ('API_KEY', 'TOKEN', 'SECRET', 'PASSWORD', 'AUTHORIZATION'))
            or key.upper().endswith('_PROXY'))}
        environment['PYTHONDONTWRITEBYTECODE'] = '1'
        command = [session.config()['python'], str(Path(__file__)), '_worker',
                   '--script', str(path), '--sha256', digest, *script_args]
        started = time.monotonic()
        process = None
        try:
            with (audit / 'output.raw.log').open('wb') as output:
                process = subprocess.Popen(command, cwd=analysis, env=environment,
                    stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    record['returncode'] = process.wait(timeout=timeout_seconds)
                    record['status'] = 'completed' if record['returncode'] == 0 else 'failed'
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    record.update(status='timeout', returncode=process.wait())
        except BaseException as exc:
            if process is not None and process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            record.update(status='runner_error', error=redact(str(exc)))
            raise
        finally:
            record.update(finished_at=utc_now(), elapsed_seconds=round(time.monotonic()-started, 3))
            raw_output = audit / 'output.raw.log'
            (audit / 'output.log').write_text(redact(raw_output.read_text(errors='replace')) if raw_output.exists() else '')
            raw_output.unlink(missing_ok=True)
            try:
                protected()
            except (ValueError, OSError) as exc:
                record.update(status='integrity_failed', integrity_error=str(exc))
                with RunLock(session.control):
                    state = session.state()
                    state.update(state='integrity_failed', error=str(exc))
                    session.save(state)
            atomic_json(audit / 'record.json', record)
            public = analysis / 'results' / identifier
            public.mkdir(parents=True)
            atomic_json(public / 'record.json', record)
            (public / 'output.log').write_text((audit / 'output.log').read_text())
        return {**record, 'output':str(public / 'output.log')}


def worker():
    parser = argparse.ArgumentParser()
    parser.add_argument('_worker')
    parser.add_argument('--script', type=Path, required=True)
    parser.add_argument('--sha256', required=True)
    options, remaining = parser.parse_known_args()
    if sha256(options.script) != options.sha256:
        raise ValueError('analysis script changed before execution')
    def denied(*args, **kwargs):
        raise PermissionError('Expert analysis scripts cannot access the network or model APIs')
    # Best-effort Python transport guard, not an OS security sandbox.
    for name in ('create_connection', 'getaddrinfo', 'gethostbyname'):
        setattr(socket, name, denied)
    for name in ('connect', 'connect_ex'):
        setattr(socket.socket, name, denied)
    sys.path.insert(0, str(HERE.parents[2]))
    sys.path.insert(0, str(options.script.parent))
    sys.argv = [str(options.script), *remaining]
    runpy.run_path(str(options.script), run_name='__main__')


if __name__ == '__main__':
    worker()
