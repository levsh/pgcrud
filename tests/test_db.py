from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from pgcrud.db import (
    bind_engine,
    current_conn,
    get_conn,
    is_in_transaction,
    isolated_transaction,
    transaction,
)


class FakeRawConnection:
    def __init__(self) -> None:
        self.in_transaction = False
        self.rollback_calls = 0

    def is_in_transaction(self) -> bool:
        return self.in_transaction

    async def execute(self, _sql: str) -> None:
        self.rollback_calls += 1
        self.in_transaction = False


class FakeConnection:
    _counter = 0

    def __init__(self, log: list[tuple[str, str]]) -> None:
        FakeConnection._counter += 1
        self.name = f"conn{FakeConnection._counter}"
        self.log = log
        self.raw = FakeRawConnection()
        self.closed = False

    @property
    def connection(self) -> Any:
        return SimpleNamespace(driver_connection=self.raw)

    async def run_sync(self, fn: Any) -> Any:
        return fn(self)

    @asynccontextmanager
    async def begin(self) -> AsyncGenerator[FakeConnection]:
        self.log.append(("begin", self.name))
        try:
            yield self
        except BaseException:
            self.log.append(("rollback", self.name))
            raise
        else:
            self.log.append(("commit", self.name))

    @asynccontextmanager
    async def begin_nested(self) -> AsyncGenerator[FakeConnection]:
        self.log.append(("savepoint", self.name))
        try:
            yield self
        except BaseException:
            self.log.append(("rollback_savepoint", self.name))
            raise
        else:
            self.log.append(("release_savepoint", self.name))


class FakeEngine:
    def __init__(self, log: list[tuple[str, str]], *, stray_transaction: bool = False) -> None:
        self.log = log
        self.stray_transaction = stray_transaction

    @asynccontextmanager
    async def connect(self) -> AsyncGenerator[FakeConnection]:
        conn = FakeConnection(self.log)
        conn.raw.in_transaction = self.stray_transaction
        try:
            yield conn
        finally:
            conn.closed = True


@pytest.fixture
def fake_engine() -> tuple[FakeEngine, list[tuple[str, str]]]:
    log: list[tuple[str, str]] = []
    engine = FakeEngine(log)
    bind_engine(engine, "fake")  # type: ignore[arg-type]
    return engine, log


def test_no_current_outside_transaction(fake_engine: tuple[FakeEngine, list[tuple[str, str]]]) -> None:
    assert current_conn("fake") is None
    assert is_in_transaction("fake") is False


@pytest.mark.asyncio
async def test_transaction_publishes_current(fake_engine: tuple[FakeEngine, list[tuple[str, str]]]) -> None:
    _, log = fake_engine
    async with transaction("fake") as conn:
        assert current_conn("fake") is conn
        assert is_in_transaction("fake") is True
    assert current_conn("fake") is None
    assert log == [("begin", conn.name), ("commit", conn.name)]


@pytest.mark.asyncio
async def test_nested_transaction_uses_savepoint(fake_engine: tuple[FakeEngine, list[tuple[str, str]]]) -> None:
    _, log = fake_engine
    async with transaction("fake") as outer:
        async with transaction("fake") as inner:
            assert inner is outer
    assert log == [
        ("begin", outer.name),
        ("savepoint", outer.name),
        ("release_savepoint", outer.name),
        ("commit", outer.name),
    ]


@pytest.mark.asyncio
async def test_transaction_rolls_back_on_error(fake_engine: tuple[FakeEngine, list[tuple[str, str]]]) -> None:
    _, log = fake_engine
    with pytest.raises(RuntimeError, match="boom"):
        async with transaction("fake") as conn:
            raise RuntimeError("boom")
    assert current_conn("fake") is None
    assert log == [("begin", conn.name), ("rollback", conn.name)]


@pytest.mark.asyncio
async def test_nested_error_rolls_back_to_savepoint(fake_engine: tuple[FakeEngine, list[tuple[str, str]]]) -> None:
    _, log = fake_engine
    async with transaction("fake") as outer:
        with pytest.raises(RuntimeError, match="inner"):
            async with transaction("fake"):
                raise RuntimeError("inner")
    assert log == [
        ("begin", outer.name),
        ("savepoint", outer.name),
        ("rollback_savepoint", outer.name),
        ("commit", outer.name),
    ]


@pytest.mark.asyncio
async def test_isolated_shadows_and_restores(fake_engine: tuple[FakeEngine, list[tuple[str, str]]]) -> None:
    _, log = fake_engine
    async with transaction("fake") as outer:
        async with isolated_transaction("fake") as isolated:
            assert isolated is not outer
            assert current_conn("fake") is isolated
        assert current_conn("fake") is outer
    assert current_conn("fake") is None
    assert [entry for entry in log if entry[0] == "begin"] == [
        ("begin", outer.name),
        ("begin", isolated.name),
    ]


@pytest.mark.asyncio
async def test_transaction_inside_isolated_uses_isolated_conn(
    fake_engine: tuple[FakeEngine, list[tuple[str, str]]],
) -> None:
    _, log = fake_engine
    async with transaction("fake") as outer:
        async with isolated_transaction("fake") as isolated:
            async with transaction("fake") as inner:
                assert inner is isolated
        assert current_conn("fake") is outer
    assert ("savepoint", isolated.name) in log
    assert ("savepoint", outer.name) not in log


@pytest.mark.asyncio
async def test_get_conn_reuses_current(fake_engine: tuple[FakeEngine, list[tuple[str, str]]]) -> None:
    _, log = fake_engine
    async with transaction("fake") as outer:
        async with get_conn("fake") as conn:
            assert conn is outer
    assert [entry for entry in log if entry[0] == "begin"] == [("begin", outer.name)]


@pytest.mark.asyncio
async def test_get_conn_fresh_not_published(fake_engine: tuple[FakeEngine, list[tuple[str, str]]]) -> None:
    _, log = fake_engine
    async with get_conn("fake") as conn:
        assert current_conn("fake") is None
        assert is_in_transaction("fake") is False
    assert log == [("begin", conn.name), ("commit", conn.name)]


@pytest.mark.asyncio
async def test_new_conn_rolls_back_stray_driver_transaction() -> None:
    log: list[tuple[str, str]] = []
    engine = FakeEngine(log, stray_transaction=True)
    bind_engine(engine, "stray")  # type: ignore[arg-type]
    async with get_conn("stray") as conn:
        assert conn.raw.rollback_calls == 1
        assert conn.raw.is_in_transaction() is False


@pytest.mark.asyncio
async def test_unbound_engine_raises() -> None:
    with pytest.raises(RuntimeError, match="not bound"):
        async with get_conn("definitely-not-bound"):
            pass  # pragma: no cover
