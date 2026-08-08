"""Releasing the database connection while the turn waits on a model.

A chat turn spends about four seconds inside two OpenRouter calls and about ten
milliseconds inside Postgres. Left alone, it holds a connection for the whole
of it: the ASGI handler gives each in-flight request its own executor thread
(`ThreadSensitiveContext`), `ConnectionHandler` is thread-critical so the
connection is thread-local, and nothing closes it until `request_finished`.
Measured at 100 concurrent conversations, Postgres reported 100 connections of
which a mean of 0.1 were doing anything.

That is the whole problem: the ceiling is not how much work the database can
do, it is how many handles the application is holding while it waits on
somebody else's network.

The fix is to close the connection at the end of each database operation
instead of at the end of the request. The next operation opens a new one — free
when a pool is configured, a fresh handshake when it is not, which is why
`DB_POOL_MAX_SIZE` and `DB_RELEASE_DURING_LLM` are meant to be turned on
together.

Both are settings rather than unconditional behaviour so a load test can
measure one against the other without editing code.
"""

from __future__ import annotations

from functools import wraps
from typing import Callable, TypeVar

from django.conf import settings
from django.db import connections

F = TypeVar("F", bound=Callable)


def releasing(func: F) -> F:
    """Close this thread's database connections when `func` returns.

    **Decorate the synchronous body, never the async wrapper around it.** The
    connection belongs to the worker thread `sync_to_async` hops onto, and
    `ConnectionHandler` is thread-critical — so a release written around the
    `await` runs on the event loop thread, finds that thread's (empty) set of
    connections, and silently closes nothing. That version of this code passed
    a single-user smoke test and then throttled a hundred concurrent
    conversations down to a pool's worth, because every connection was still
    being held for the full four seconds.

    Where the body is also `@transaction.atomic`, this must be the outer
    decorator, so the transaction has committed before the connection goes.

    `initialized_only=True` so this never opens a connection just to close it.
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        finally:
            if getattr(settings, "DB_RELEASE_DURING_LLM", False):
                for connection in connections.all(initialized_only=True):
                    # Never close inside an enclosing transaction. Django does
                    # not actually close one — it flags the connection
                    # `closed_in_transaction` and marks it as needing rollback,
                    # which poisons every query that follows. A request has no
                    # outer atomic block so this is a no-op in production, but
                    # pytest-django wraps each test in one, and any future
                    # caller that wraps a store call in `atomic` would silently
                    # corrupt it.
                    if not connection.in_atomic_block:
                        connection.close()

    return wrapper  # type: ignore[return-value]
