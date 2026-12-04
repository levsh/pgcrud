from __future__ import annotations

from collections import defaultdict
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, suppress
from contextvars import ContextVar

from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

_engine: dict[str | None, AsyncEngine] = {}


def bind_engine(engine: AsyncEngine, name: str | None = None) -> None:
    _engine[name] = engine


def _get_engine(engine_name: str | None = None) -> AsyncEngine:
    try:
        return _engine[engine_name]
    except KeyError:
        raise RuntimeError(f"engine {engine_name!r} is not bound, call bind_engine() first") from None


_current_conn: dict[
    str | None,
    ContextVar[AsyncConnection | None],
] = defaultdict(lambda: ContextVar("current_conn", default=None))


def current_conn(engine_name: str | None = None) -> AsyncConnection | None:
    return _current_conn[engine_name].get()


def is_in_transaction(engine_name: str | None = None) -> bool:
    return current_conn(engine_name) is not None


@asynccontextmanager
async def new_conn(engine_name: str | None = None) -> AsyncGenerator[AsyncConnection]:
    async with _get_engine(engine_name).connect() as conn:
        raw = await conn.run_sync(lambda c: c.connection.driver_connection)
        if raw is None:
            raise RuntimeError("asyncpg driver connection is not available")
        if raw.is_in_transaction():
            await raw.execute("ROLLBACK")
        async with conn.begin():
            yield conn


@asynccontextmanager
async def get_conn(engine_name: str | None = None) -> AsyncGenerator[AsyncConnection]:
    conn = current_conn(engine_name)
    if conn is not None:
        yield conn
        return
    async with new_conn(engine_name) as conn:
        yield conn


@asynccontextmanager
async def transaction(engine_name: str | None = None) -> AsyncGenerator[AsyncConnection]:
    conn = current_conn(engine_name)
    if conn is not None:
        async with conn.begin_nested():
            yield conn
        return

    async with new_conn(engine_name) as conn:
        token = _current_conn[engine_name].set(conn)
        try:
            yield conn
        finally:
            with suppress(ValueError):
                _current_conn[engine_name].reset(token)


@asynccontextmanager
async def isolated_transaction(engine_name: str | None = None) -> AsyncGenerator[AsyncConnection]:
    async with new_conn(engine_name) as conn:
        token = _current_conn[engine_name].set(conn)
        try:
            yield conn
        finally:
            with suppress(ValueError):
                _current_conn[engine_name].reset(token)
