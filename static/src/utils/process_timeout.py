"""Run selected functions in a child process with a hard timeout."""

from __future__ import annotations

import functools
import importlib
import inspect
import multiprocessing as mp
import os
import signal
import threading
from queue import Empty
from typing import Any, Callable, TypeVar, cast

F = TypeVar("F", bound=Callable[..., Any])


class EvaluationTimeoutError(TimeoutError):
    """Raised when a child-process execution exceeds the configured timeout."""


def _resolve_wrapped_function(module_name: str, func_name: str) -> Callable[..., Any]:
    module = importlib.import_module(module_name)
    func = getattr(module, func_name)
    return cast(Callable[..., Any], getattr(func, "__wrapped__", func))


def _worker_entry(
    module_name: str,
    func_name: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    result_queue: mp.Queue,
) -> None:
    # Each evaluation gets its own process group.  Generated policies can call
    # native solver code which may create descendants; timing out only the
    # Python parent would otherwise leave those descendants consuming CPU.
    if os.name == "posix":
        try:
            os.setsid()
        except OSError:
            pass
    target = _resolve_wrapped_function(module_name, func_name)
    try:
        result_queue.put(("ok", target(*args, **kwargs)))
    except BaseException as exc:  # pragma: no cover - re-raised in parent
        result_queue.put(("err", exc))


def _terminate_worker_tree(proc: mp.Process) -> None:
    """Best-effort, process-group termination used by the timeout watchdog."""
    if not proc.is_alive():
        return
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        except OSError:
            pass
    try:
        proc.terminate()
    except (ProcessLookupError, OSError):
        return


def _kill_worker_tree(proc: mp.Process) -> None:
    if not proc.is_alive():
        return
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, OSError):
            pass
    try:
        proc.kill()
    except (ProcessLookupError, OSError):
        pass


def run_with_process_timeout(
    module_name: str,
    func_name: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    timeout_seconds: float,
) -> Any:
    """Execute a top-level function in a child process and enforce a timeout."""
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")

    methods = mp.get_all_start_methods()
    if threading.current_thread() is threading.main_thread() and "fork" in methods:
        start_method = "fork"
    else:
        start_method = "spawn"
    ctx = mp.get_context(start_method)
    result_queue = ctx.Queue(maxsize=1)
    proc = ctx.Process(
        target=_worker_entry,
        args=(module_name, func_name, args, kwargs, result_queue),
        daemon=True,
    )
    proc.start()
    # join(timeout) is normally sufficient, but a generated policy can enter
    # native solver code from a worker thread.  Keep an independent watchdog
    # so the deadline is still enforced if that join path becomes stuck.
    timed_out = threading.Event()

    def expire() -> None:
        timed_out.set()
        _terminate_worker_tree(proc)
        proc.join(1.0)
        _kill_worker_tree(proc)

    watchdog = threading.Timer(timeout_seconds, expire)
    watchdog.daemon = True
    watchdog.start()
    proc.join(timeout_seconds + 2.0)
    watchdog.cancel()

    if timed_out.is_set() or proc.is_alive():
        _terminate_worker_tree(proc)
        proc.join(1.0)
        _kill_worker_tree(proc)
        proc.join(1.0)
        result_queue.close()
        result_queue.join_thread()
        raise EvaluationTimeoutError(
            f"{module_name}.{func_name} exceeded {timeout_seconds:.1f}s"
        )

    try:
        status, payload = result_queue.get_nowait()
    except Empty as exc:
        raise RuntimeError(
            f"{module_name}.{func_name} exited without returning a result"
        ) from exc
    finally:
        result_queue.close()
        result_queue.join_thread()

    if status == "ok":
        return payload
    raise payload


def with_process_timeout(
    *,
    timeout_param: str,
    on_timeout: Callable[..., Any] | None = None,
) -> Callable[[F], F]:
    """Decorate a top-level function so it runs in a timed child process."""

    def decorator(func: F) -> F:
        signature = inspect.signature(func)

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            bound = signature.bind_partial(*args, **kwargs)
            timeout_seconds = bound.arguments.get(timeout_param)
            if timeout_seconds is None:
                return func(*args, **kwargs)

            try:
                return run_with_process_timeout(
                    func.__module__,
                    func.__name__,
                    args,
                    kwargs,
                    float(timeout_seconds),
                )
            except EvaluationTimeoutError as exc:
                if on_timeout is not None:
                    return on_timeout(*args, timeout_error=exc, **kwargs)
                raise

        return cast(F, wrapper)

    return decorator
