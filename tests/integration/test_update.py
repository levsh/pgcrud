import pytest

from pgcrud import CRUD, NotFoundError
from tests.integration.models import (
    ChunkedUserCRUD,
    MembCreate,
    MembCRUD,
    MembershipTable,
    MembOut,
    MembUpdate,
    UserCreate,
    UserCRUD,
    UserUpdate,
)

pytestmark = pytest.mark.integration


class ChunkedMembCRUD(CRUD[MembershipTable, MembOut]):
    model_db = MembershipTable
    model_create = MembCreate
    model_update = MembUpdate
    key = ("user_id", "room")

    _max_batch_params = 6


class TestUpdate:
    @pytest.mark.asyncio
    async def test_update_returning(self, pg_engine):
        created = await UserCRUD.create(UserCreate(email="u@x.io", name="old"), returning=True)
        updated = await UserCRUD.update(UserUpdate(id=created.id, name="new"), returning=True)
        assert updated.name == "new"
        assert updated.email == "u@x.io"

    @pytest.mark.asyncio
    async def test_update_partial_keeps_other_fields(self, pg_engine):
        created = await UserCRUD.create(UserCreate(email="p@x.io", name="keep"), returning=True)
        updated = await UserCRUD.update(UserUpdate(id=created.id, name="changed"), returning=True)
        assert updated.name == "changed"
        assert updated.email == "p@x.io"

    @pytest.mark.asyncio
    async def test_update_no_returning(self, pg_engine):
        created = await UserCRUD.create(UserCreate(email="n@x.io", name="old"), returning=True)
        assert await UserCRUD.update(UserUpdate(id=created.id, name="new"), returning=False) is None
        fetched = await UserCRUD.get(created.id, raise_not_found=True)
        assert fetched.name == "new"

    @pytest.mark.asyncio
    async def test_update_missing_raises(self, pg_engine):
        with pytest.raises(NotFoundError):
            await UserCRUD.update(UserUpdate(id=999999, name="x"), raise_not_found=True)

    @pytest.mark.asyncio
    async def test_update_missing_default_no_raise(self, pg_engine):
        result = await UserCRUD.update(UserUpdate(id=999999, name="x"), returning=False)
        assert result is None

    @pytest.mark.asyncio
    async def test_update_missing_no_raise(self, pg_engine):
        result = await UserCRUD.update(UserUpdate(id=999999, name="x"), raise_not_found=False, returning=False)
        assert result is None

    @pytest.mark.asyncio
    async def test_update_many(self, pg_engine):
        created = [await UserCRUD.create(UserCreate(email=f"w{i}@x.io", name="old"), returning=True) for i in range(3)]
        rows = await UserCRUD.update_many(
            [UserUpdate(id=c.id, name=f"new{i}") for i, c in enumerate(created)], returning=True
        )
        assert sorted(r.name for r in rows) == ["new0", "new1", "new2"]

    @pytest.mark.asyncio
    async def test_update_many_single_order(self, pg_engine):
        created = [await UserCRUD.create(UserCreate(email=f"o{i}@x.io", name="old"), returning=True) for i in range(3)]
        items = [UserUpdate(id=c.id, name=f"n{i}") for i, c in enumerate(reversed(created))]
        rows = await UserCRUD.update_many(items, returning=True)
        assert [r.id for r in rows] == [c.id for c in reversed(created)]
        assert [r.name for r in rows] == ["n0", "n1", "n2"]

    @pytest.mark.asyncio
    async def test_update_many_single_chunked(self, pg_engine):
        created = [await UserCRUD.create(UserCreate(email=f"ck{i}@x.io", name="old"), returning=True) for i in range(3)]
        rows = await ChunkedUserCRUD.update_many(
            [UserUpdate(id=c.id, email=f"new{i}@x.io", name=f"new{i}") for i, c in enumerate(created)],
            returning=True,
        )
        assert [r.email for r in rows] == [f"new{i}@x.io" for i in range(3)]
        assert [r.name for r in rows] == [f"new{i}" for i in range(3)]

    @pytest.mark.asyncio
    async def test_update_many_single_chunked_missing_raises(self, pg_engine):
        created = await UserCRUD.create(UserCreate(email="cm@x.io", name="old"), returning=True)
        with pytest.raises(NotFoundError):
            await ChunkedUserCRUD.update_many(
                [
                    UserUpdate(id=created.id, email="ok@x.io", name="ok"),
                    UserUpdate(id=999999, email="gone@x.io", name="gone"),
                ],
                raise_not_found=True,
            )

    @pytest.mark.asyncio
    async def test_update_many_repeated_shape(self, pg_engine):
        created = [
            await UserCRUD.create(UserCreate(email=f"rep{i}@x.io", name="old"), returning=True) for i in range(2)
        ]
        await UserCRUD.update_many([UserUpdate(id=c.id, name="first") for c in created], returning=True)
        rows = await UserCRUD.update_many([UserUpdate(id=c.id, name="second") for c in created], returning=True)
        assert sorted(r.name for r in rows) == ["second", "second"]

    @pytest.mark.asyncio
    async def test_update_many_no_returning(self, pg_engine):
        created = [await UserCRUD.create(UserCreate(email=f"q{i}@x.io", name="old"), returning=True) for i in range(2)]
        assert await UserCRUD.update_many([UserUpdate(id=c.id, name="new") for c in created], returning=False) is None
        total, rows = await UserCRUD.get_many()
        assert total == 2
        assert {r.name for r in rows} == {"new"}

    @pytest.mark.asyncio
    async def test_update_many_duplicate_keys(self, pg_engine):
        created = await UserCRUD.create(UserCreate(email="z@x.io"), returning=True)
        with pytest.raises(ValueError, match="duplicate keys"):
            await UserCRUD.update_many([UserUpdate(id=created.id, name="a"), UserUpdate(id=created.id, name="b")])

    @pytest.mark.asyncio
    async def test_update_many_missing_raises(self, pg_engine):
        created = await UserCRUD.create(UserCreate(email="y@x.io"), returning=True)
        with pytest.raises(NotFoundError):
            await UserCRUD.update_many(
                [UserUpdate(id=created.id, name="ok"), UserUpdate(id=999999, name="gone")],
                raise_not_found=True,
            )

    @pytest.mark.asyncio
    async def test_update_composite(self, pg_engine):
        user = await UserCRUD.create(UserCreate(email="c@x.io"), returning=True)
        await MembCRUD.create(MembCreate(user_id=user.id, room="general", role="member"))
        updated = await MembCRUD.update(MembUpdate(user_id=user.id, room="general", role="admin"), returning=True)
        assert updated.role == "admin"

    @pytest.mark.asyncio
    @pytest.mark.asyncio
    async def test_update_many_with_where(self, pg_engine):
        created = [
            await UserCRUD.create(UserCreate(email=f"w{i}@x.io", name="old"), returning=True)
            for i in range(2)
        ]
        rows = await UserCRUD.update_many(
            [UserUpdate(id=c.id, name="new") for c in created],
            where=UserCRUD._table.c.email.like("w%"),
            returning=True,
        )
        assert len(rows) == 2

    @pytest.mark.asyncio
    async def test_update_many_composite(self, pg_engine):
        user = await UserCRUD.create(UserCreate(email="d@x.io"), returning=True)
        await MembCRUD.create(MembCreate(user_id=user.id, room="a", role="member"))
        await MembCRUD.create(MembCreate(user_id=user.id, room="b", role="member"))
        rows = await MembCRUD.update_many(
            [
                MembUpdate(user_id=user.id, room="a", role="admin"),
                MembUpdate(user_id=user.id, room="b", role="owner"),
            ],
            returning=True,
        )
        assert {r.room: r.role for r in rows} == {"a": "admin", "b": "owner"}

    @pytest.mark.asyncio
    async def test_update_many_composite_repeated_shape(self, pg_engine):
        user = await UserCRUD.create(UserCreate(email="rp@x.io"), returning=True)
        await MembCRUD.create(MembCreate(user_id=user.id, room="a", role="member"))
        await MembCRUD.create(MembCreate(user_id=user.id, room="b", role="member"))

        def batch(first: str, second: str) -> list[MembUpdate]:
            return [
                MembUpdate(user_id=user.id, room="a", role=first),
                MembUpdate(user_id=user.id, room="b", role=second),
            ]

        await MembCRUD.update_many(batch("x", "y"), returning=True)
        rows = await MembCRUD.update_many(batch("p", "q"), returning=True)
        assert {r.room: r.role for r in rows} == {"a": "p", "b": "q"}

    @pytest.mark.asyncio
    async def test_update_many_composite_duplicate_keys(self, pg_engine):
        user = await UserCRUD.create(UserCreate(email="e@x.io"), returning=True)
        await MembCRUD.create(MembCreate(user_id=user.id, room="a"))
        with pytest.raises(ValueError, match="duplicate keys"):
            await MembCRUD.update_many(
                [
                    MembUpdate(user_id=user.id, room="a", role="x"),
                    MembUpdate(user_id=user.id, room="a", role="y"),
                ]
            )

    @pytest.mark.asyncio
    async def test_update_many_composite_order(self, pg_engine):
        user = await UserCRUD.create(UserCreate(email="f@x.io"), returning=True)
        for room in ("a", "b", "c"):
            await MembCRUD.create(MembCreate(user_id=user.id, room=room))
        rows = await MembCRUD.update_many(
            [
                MembUpdate(user_id=user.id, room="c", role="x"),
                MembUpdate(user_id=user.id, room="a", role="y"),
                MembUpdate(user_id=user.id, room="b", role="z"),
            ],
            returning=True,
        )
        assert [(r.room, r.role) for r in rows] == [("c", "x"), ("a", "y"), ("b", "z")]

    @pytest.mark.asyncio
    async def test_update_many_composite_missing_names_first(self, pg_engine):
        user = await UserCRUD.create(UserCreate(email="g@x.io"), returning=True)
        await MembCRUD.create(MembCreate(user_id=user.id, room="a"))
        with pytest.raises(NotFoundError, match="zzz"):
            await MembCRUD.update_many(
                [
                    MembUpdate(user_id=user.id, room="zzz", role="x"),
                    MembUpdate(user_id=user.id, room="a", role="y"),
                ],
                raise_not_found=True,
                returning=True,
            )

    @pytest.mark.asyncio
    async def test_update_many_sparse_keeps_missing(self, pg_engine):
        first = await UserCRUD.create(UserCreate(email="h1@x.io", name="n1"), returning=True)
        second = await UserCRUD.create(UserCreate(email="h2@x.io", name="n2"), returning=True)
        rows = await UserCRUD.update_many(
            [UserUpdate(id=first.id, name="changed"), UserUpdate(id=second.id, email="new@x.io")],
            returning=True,
        )
        assert {r.id: r for r in rows}[first.id].email == "h1@x.io"
        assert {r.id: r for r in rows}[second.id].name == "n2"

    @pytest.mark.asyncio
    async def test_update_many_composite_sparse_keeps_missing(self, pg_engine):
        user = await UserCRUD.create(UserCreate(email="i@x.io"), returning=True)
        await MembCRUD.create(MembCreate(user_id=user.id, room="a", role="member", note="keep"))
        await MembCRUD.create(MembCreate(user_id=user.id, room="b", role="member", note="keep"))
        rows = await MembCRUD.update_many(
            [
                MembUpdate(user_id=user.id, room="a", role="admin"),
                MembUpdate(user_id=user.id, room="b", note="changed"),
            ],
            returning=True,
        )
        by_room = {r.room: r for r in rows}
        assert (by_room["a"].role, by_room["a"].note) == ("admin", "keep")
        assert (by_room["b"].role, by_room["b"].note) == ("member", "changed")

    @pytest.mark.asyncio
    async def test_update_many_composite_where(self, pg_engine):
        user = await UserCRUD.create(UserCreate(email="j@x.io"), returning=True)
        await MembCRUD.create(MembCreate(user_id=user.id, room="a", role="member"))
        await MembCRUD.create(MembCreate(user_id=user.id, room="b", role="member"))
        await MembCRUD.update(MembUpdate(user_id=user.id, room="a", role="admin"), returning=False)
        rows = await MembCRUD.update_many(
            [
                MembUpdate(user_id=user.id, room="a", role="x"),
                MembUpdate(user_id=user.id, room="b", role="y"),
            ],
            where=MembershipTable.__table__.c.role == "member",
            returning=True,
        )
        assert [(r.room, r.role) for r in rows] == [("b", "y")]
        check = await MembCRUD.get({"user_id": user.id, "room": "a"}, raise_not_found=True)
        assert check.role == "admin"

    @pytest.mark.asyncio
    async def test_update_many_composite_chunked(self, pg_engine):
        user = await UserCRUD.create(UserCreate(email="k@x.io"), returning=True)
        rooms = [f"r{i}" for i in range(5)]
        for room in rooms:
            await ChunkedMembCRUD.create(MembCreate(user_id=user.id, room=room))
        rows = await ChunkedMembCRUD.update_many(
            [MembUpdate(user_id=user.id, room=room, role="admin") for room in rooms],
            returning=True,
        )
        assert sorted(r.room for r in rows) == sorted(rooms)
        assert {r.role for r in rows} == {"admin"}
