"""Exercise the real nested adapter pools and shared transport semaphore offline."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import threading

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import offline_rehearsal as rehearsal


def test_formal_generation_reaches_twelve_adapter_requests(monkeypatch, tmp_path):
    from static.src.evolve_v7.eoh import evolution
    from static.src.evolve_v7.baselines import SIMPLE_PRESOLVE, SCORE_DISPATCH
    from static.src.evolve_v7.types import PairIndividual, PairEvalResult
    from static.src.scenarios.jasin_sinha import make_instance
    instance = make_instance(n_regions=2, n_facilities=2, n_items=3,
                            n_order_types=3, max_order_size=2, T=20, theta=1, seed=88001)
    cfg = evolution.V4EoHConfig(pop_size=12, n_presolve_init=6, min_presolve_methods=4,
        presolve_offspring=4, dispatch_offspring=4, dispatch_adapt_batch_size=4,
        llm_concurrency=12, adapt_concurrency=12, eval_concurrency=1,
        max_api_calls=100, consistency_checker_enabled=False, evaluation_timeout_seconds=None,
        checkpoint_dir=tmp_path, verbose=False)
    engine = evolution.BoundedChannelEoHEngine(cfg, [instance])
    result = PairEvalResult(SIMPLE_PRESOLVE, SCORE_DISPATCH, 'fixture', 100., 1, 0, 0, 1.)
    parent = PairIndividual(1, SIMPLE_PRESOLVE, SCORE_DISPATCH, result)
    lock = threading.Lock()
    reached = threading.Event()
    active = peak = 0
    count = Counter()
    with rehearsal.offline_models():
        original = evolution.get_response
        def measured(prompt, **kwargs):
            nonlocal active, peak
            if 'independent adaptation attempt' not in prompt:
                count['other'] += 1
                return original(prompt, **kwargs)
            with lock:
                active += 1
                peak = max(peak, active)
                count['adapter'] += 1
                if active == 12:
                    reached.set()
            try:
                assert reached.wait(10), 'adapter pools never filled 12 shared slots'
                return original(prompt, **kwargs)
            finally:
                with lock:
                    active -= 1
        with monkeypatch.context() as patch:
            patch.setattr(evolution, 'get_response', measured)
            offspring = engine._generate_generation_offspring([parent])
    assert count == {'other': 8, 'adapter': 16}
    assert engine.api_calls == 24
    assert peak == 12
    assert len(offspring) == 8


def test_shared_cap_is_not_twelve_per_presolve_group(monkeypatch):
    from static.src.evolve_v7.eoh import evolution
    engine = evolution.BoundedChannelEoHEngine(evolution.V4EoHConfig(
        llm_concurrency=12, max_api_calls=24, consistency_checker_enabled=False, verbose=False), [])
    lock = threading.Lock()
    reached = threading.Event()
    active = peak = 0
    with rehearsal.offline_models():
        original = evolution.get_response
        def measured(prompt, **kwargs):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
                if active == 12:
                    reached.set()
            try:
                assert reached.wait(10)
                return original(prompt, **kwargs)
            finally:
                with lock:
                    active -= 1
        with monkeypatch.context() as patch:
            patch.setattr(evolution, 'get_response', measured)
            with ThreadPoolExecutor(max_workers=24) as pool:
                calls = list(pool.map(lambda _: engine._llm('fixture', phase='offline'), range(24)))
    assert len(calls) == 24 and peak == 12 and engine.api_calls == 24
