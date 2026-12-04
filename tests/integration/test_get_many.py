import pytest

from pgcrud import OrderBy
from pgcrud.db import transaction
from tests.integration.models import EventCreate, EventCRUD, UserCreate, UserCRUD

pytestmark = pytest.mark.integration


async def _seed(n=5):
    for i in range(n):
        await UserCRUD.create(UserCreate(email=f"u{i:02d}@x.io", name=f"n{i}"))


class TestGetMany:
    @pytest.mark.asyncio
    async def test_offset_pages(self, pg_engine):
        await _seed(5)
        total, page1 = await UserCRUD.get_many(page=1, page_size=2, order_by=OrderBy(by="email"))
        assert total == 5
        assert [r.email for r in page1] == ["u00@x.io", "u01@x.io"]
        _, page3 = await UserCRUD.get_many(page=3, page_size=2, order_by=OrderBy(by="email"))
        assert [r.email for r in page3] == ["u04@x.io"]

    @pytest.mark.asyncio
    async def test_empty_total(self, pg_engine):
        total, rows = await UserCRUD.get_many(page=1, page_size=10)
        assert (total, rows) == (0, [])

    @pytest.mark.asyncio
    async def test_order_desc_and_where(self, pg_engine):
        await _seed(3)
        total, rows = await UserCRUD.get_many(
            order_by=OrderBy(by="email", order="desc"),
            where=UserCRUD._table.c.email != "u01@x.io",
        )
        assert total == 2
        assert [r.email for r in rows] == ["u02@x.io", "u00@x.io"]

    @pytest.mark.asyncio
    @pytest.mark.asyncio
    async def test_get_many_no_page_size(self, pg_engine):
        await _seed(5)
        total, rows = await UserCRUD.get_many(order_by=[OrderBy(by="id")])
        assert total == 5
        assert len(rows) == 5

    @pytest.mark.asyncio
    async def test_keyset_pages(self, pg_engine):
        await _seed(5)
        order = [OrderBy(by="id")]
        total, first = await UserCRUD.get_many(page_size=2, order_by=order)
        assert total == 5
        assert len(first) == 2
        cursor = {"id": first[-1].id}
        _, second = await UserCRUD.get_many(page_size=2, order_by=order, cursor=cursor)
        assert [r.id for r in second] == [first[-1].id + 1, first[-1].id + 2]
        cursor = {"id": second[-1].id}
        _, rest = await UserCRUD.get_many(page_size=10, order_by=order, cursor=cursor)
        assert [r.id for r in rest] == [second[-1].id + 1]

    @pytest.mark.asyncio
    async def test_multi_order_keyset_full_walk(self, pg_engine):
        names = ["same", "aaa", "same", "zzz", "same", "mmm"]
        ids = []
        for i, name in enumerate(names):
            created = await UserCRUD.create(UserCreate(email=f"w{i}@x.io", name=name), returning=True)
            ids.append(created.id)
        order = [OrderBy(by="name"), OrderBy(by="id")]
        seen: list[int] = []
        cursor: dict[str, object] | None = None
        while True:
            total, page = await UserCRUD.get_many(page_size=2, order_by=order, cursor=cursor)
            assert total == len(names)
            if not page:
                break
            pairs = [(r.name, r.id) for r in page]
            assert pairs == sorted(pairs)
            seen.extend(r.id for r in page)
            cursor = {"name": page[-1].name, "id": page[-1].id}
        assert sorted(seen) == sorted(ids)

    @pytest.mark.asyncio
    async def test_page_validation(self):
        with pytest.raises(ValueError, match="page must be"):
            await UserCRUD.get_many(page=0)
        with pytest.raises(ValueError, match="mutually exclusive"):
            await UserCRUD.get_many(cursor={"id": 1}, page=1)
        with pytest.raises(ValueError, match="cursor requires order_by"):
            await UserCRUD.get_many(cursor={"id": 1})

    @pytest.mark.asyncio
    async def test_exclude_fields(self, pg_engine):
        await _seed(1)
        total, rows = await UserCRUD.get_many(exclude_fields=["name"])
        assert total == 1
        assert rows[0].name == ""

    @pytest.mark.asyncio
    async def test_lock_modes_offset(self, pg_engine):
        await _seed(3)
        async with transaction():
            for lock in ("update", "nowait", "skip_locked"):
                total, rows = await UserCRUD.get_many(
                    order_by=[OrderBy(by="id")],
                    lock=lock,  # type: ignore[arg-type]
                )
                assert total == 3
                assert len(rows) == 3

    @pytest.mark.asyncio
    async def test_keyset_nullable_walk(self, pg_engine):
        await EventCRUD.create_many([EventCreate(name=name) for name in ["b", None, "a", None, "c"]])
        orders = (
            [OrderBy(by="name"), OrderBy(by="id")],
            [OrderBy(by="name", order="desc"), OrderBy(by="id")],
        )
        for order in orders:
            _, expected = await EventCRUD.get_many(order_by=order)
            seen: list[int] = []
            cursor: dict[str, object] | None = None
            while True:
                total, page = await EventCRUD.get_many(page_size=2, order_by=order, cursor=cursor)
                assert total == 5
                if not page:
                    break
                seen.extend(r.id for r in page)
                cursor = {"name": page[-1].name, "id": page[-1].id}
            assert [r.id for r in expected] == seen
