import asyncio

import pytest
from asyncpg.exceptions import LockNotAvailableError

from pgcrud import CRUD, AlreadyExistsError
from pgcrud.db import (
    bind_engine,
    get_conn,
    is_in_transaction,
    isolated_transaction,
    transaction,
)
from tests.integration.models import UserCreate, UserCRUD, UserOut, UserTable

pytestmark = pytest.mark.integration


class AuxCRUD(CRUD[UserTable, UserOut]):
    model_db = UserTable
    model_create = UserCreate
    key = "id"
    engine_name = "aux"


class TestTransactions:
    @pytest.mark.asyncio
    async def test_nested_error_does_not_kill_outer(self, pg_engine):
        async with transaction():
            await UserCRUD.create(UserCreate(email="outer@x.io"))
            try:
                async with transaction():
                    await UserCRUD.create(UserCreate(email="outer@x.io"))
            except AlreadyExistsError:
                pass
            await UserCRUD.create(UserCreate(email="after@x.io"))
        total, rows = await UserCRUD.get_many()
        assert total == 2
        assert sorted(r.email for r in rows) == ["after@x.io", "outer@x.io"]

    @pytest.mark.asyncio
    async def test_nested_success_joins_outer(self, pg_engine):
        async with transaction():
            await UserCRUD.create(UserCreate(email="o1@x.io"))
            async with transaction():
                await UserCRUD.create(UserCreate(email="o2@x.io"))
            await UserCRUD.create(UserCreate(email="o3@x.io"))
        total, rows = await UserCRUD.get_many()
        assert total == 3
        assert sorted(r.email for r in rows) == ["o1@x.io", "o2@x.io", "o3@x.io"]

    @pytest.mark.asyncio
    async def test_create_many_inside_user_transaction(self, pg_engine):
        async with transaction():
            rows = await UserCRUD.create_many(
                [UserCreate(email="b0@x.io"), UserCreate(email="b1@x.io")], returning=True
            )
        assert sorted(r.email for r in rows) == ["b0@x.io", "b1@x.io"]
        total, _ = await UserCRUD.get_many()
        assert total == 2

    @pytest.mark.asyncio
    async def test_isolated_transaction_direct(self, pg_engine):
        async with isolated_transaction():
            created = await UserCRUD.create(UserCreate(email="iso@x.io"), returning=True)
            assert created.email == "iso@x.io"
        total, _ = await UserCRUD.get_many()
        assert total == 1

    @pytest.mark.asyncio
    async def test_nested_in_isolated_rolls_back_partially(self, pg_engine):
        async with isolated_transaction():
            await UserCRUD.create(UserCreate(email="ia@x.io"))
            try:
                async with transaction():
                    await UserCRUD.create(UserCreate(email="ib@x.io"))
                    raise RuntimeError("boom")
            except RuntimeError:
                pass
            await UserCRUD.create(UserCreate(email="ic@x.io"))
        total, rows = await UserCRUD.get_many()
        assert total == 2
        assert sorted(r.email for r in rows) == ["ia@x.io", "ic@x.io"]

    @pytest.mark.asyncio
    async def test_is_in_transaction_helper(self, pg_engine):
        from pgcrud import db

        assert not is_in_transaction()
        assert db.current_conn() is None
        async with transaction():
            assert is_in_transaction()
            async with transaction():
                assert is_in_transaction()
        assert not is_in_transaction()

    @pytest.mark.asyncio
    async def test_unbound_engine_error(self, pg_engine):
        with pytest.raises(RuntimeError, match="not bound"):
            async with get_conn("nope"):
                pass  # pragma: no cover

    @pytest.mark.asyncio
    async def test_outer_rollback(self, pg_engine):
        await UserCRUD.create(UserCreate(email="base@x.io"))
        with pytest.raises(RuntimeError, match="boom"):
            async with transaction():
                await UserCRUD.create(UserCreate(email="lost@x.io"))
                raise RuntimeError("boom")
        total, rows = await UserCRUD.get_many()
        assert total == 1
        assert rows[0].email == "base@x.io"

    @pytest.mark.asyncio
    async def test_engine_name_routing(self, pg_engine):
        bind_engine(pg_engine, "aux")
        created = await AuxCRUD.create(UserCreate(email="aux@x.io"), returning=True)
        assert created.id > 0
        fetched = await UserCRUD.get(created.id, raise_not_found=True)
        assert fetched.email == "aux@x.io"

    @pytest.mark.asyncio
    async def test_nowait_raises_on_locked_row(self, pg_engine):
        created = await UserCRUD.create(UserCreate(email="lock@x.io"), returning=True)
        locked = asyncio.Event()
        errors: list[Exception] = []

        async def locker():
            async with transaction():
                await UserCRUD.get(created.id, lock="update")
                locked.set()
                await asyncio.sleep(0.5)

        async def tryer():
            await locked.wait()
            async with transaction():
                try:
                    await UserCRUD.get(created.id, lock="nowait")
                except Exception as e:
                    errors.append(e)

        await asyncio.gather(locker(), tryer())
        assert len(errors) == 1
        orig = getattr(errors[0], "orig", None)
        cause = getattr(orig, "__cause__", None)
        assert isinstance(cause, LockNotAvailableError)

    @pytest.mark.asyncio
    async def test_skip_locked_returns_none_on_locked_row(self, pg_engine):
        created = await UserCRUD.create(UserCreate(email="skip@x.io"), returning=True)
        locked = asyncio.Event()

        async def locker():
            async with transaction():
                await UserCRUD.get(created.id, lock="update")
                locked.set()
                await asyncio.sleep(0.5)

        async def tryer():
            await locked.wait()
            async with transaction():
                return await UserCRUD.get(created.id, lock="skip_locked")

        _, result = await asyncio.gather(locker(), tryer())
        assert result is None
