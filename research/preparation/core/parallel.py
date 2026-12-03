"""Ordered CPU work with backpressure for streaming dataset writers."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import os


DEFAULT_WORKERS = min(os.cpu_count() or 1, 8)


def ordered_work(function, items, workers, *, initializer=None, initargs=()):
    if workers == 1:
        if initializer is not None:
            initializer(*initargs)
        yield from map(function, items)
        return

    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'),
                             initializer=initializer, initargs=initargs) as pool:
        pending = deque()
        for item in items:
            pending.append(pool.submit(function, item))
            if len(pending) >= 4 * workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
