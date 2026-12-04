"""Protect resumable experiment directories and preserve retryable failures."""
from contextlib import contextmanager
import fcntl
from functools import wraps
from time import time

from .output import write_json


@contextmanager
def experiment_lock(output):
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'Experiment is already running in {output}') from exc
        yield


def resumable_run(function):
    @wraps(function)
    def wrapped(args):
        out=args.output.resolve()
        if args.data.resolve() in (out,*out.parents):
            raise ValueError('Output must be outside original data')
        with experiment_lock(out):
            try:
                return function(args)
            except Exception as exc:
                detail=str(exc)
                oom=isinstance(exc,MemoryError) or any(text in detail.lower() for text in
                     ('out of memory','cannot allocate memory','defaultcpuallocator'))
                write_json(out/f'failure-{time():.6f}.json',{'state':'RESOURCE_BLOCKED' if oom else 'FAILED',
                           'exception':type(exc).__name__,'message':detail,'resumable':(out/'manifest.json').exists()})
                raise
    return wrapped
