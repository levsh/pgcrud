import pytest
from pydantic import BaseModel, Field

from pgcrud import CRUD, NotFoundError
from tests.integration.models import (
    FlagOut,
    FlagTable,
    MembCRUD,
    MembershipTable,
    MembOut,
    MembUpsert,
    UserCreate,
    UserCRUD,
    UserOut,
    UserTable,
    UserUpsert,
)

pytestmark = pytest.mark.integration


class AliasUserCreate(BaseModel):
    email_address: str = Field(validation_alias="email", serialization_alias="email")
    name: str = ""


class AliasUserCRUD(CRUD[UserTable, UserOut]):
    model_db = UserTable
    model_create = AliasUserCreate
    model_upsert = AliasUserCreate
    key = "id"
    conflict_target = ["email"]


class IdUpsert(BaseModel):
    id: int = 0
    email: str = ""
    name: str = ""


class IdUserCRUD(CRUD[UserTable, UserOut]):
    model_db = UserTable
    model_upsert = IdUpsert
    key = "id"
    conflict_target = ["email"]


class KeyOnlyUpsert(BaseModel):
    name: str


class KeyOnlyCRUD(CRUD[FlagTable, FlagOut]):
    model_db = FlagTable
    model_upsert = KeyOnlyUpsert
    key = "name"


class NoIndexCRUD(CRUD[UserTable, UserOut]):
    model_db = UserTable
    model_upsert = UserUpsert
    key = "id"


class MembUpsertCRUD(CRUD[MembershipTable, MembOut]):
    model_db = MembershipTable
    model_upsert = MembUpsert
    key = ("user_id", "room")
    conflict_target = ["user_id", "room"]


class TestUpsert:
    @pytest.mark.asyncio
    async def test_upsert_insert(self, pg_engine):
        created = await UserCRUD.upsert(UserUpsert(email="i@x.io", name="new"), returning=True)
        assert created.id > 0
        assert created.name == "new"

    @pytest.mark.asyncio
    async def test_upsert_default_no_returning(self, pg_engine):
        created = await UserCRUD.upsert(UserUpsert(email="d@x.io"))
        assert created is None
        total, _ = await UserCRUD.get_many()
        assert total == 1

    @pytest.mark.asyncio
    async def test_upsert_conflict_updates_non_key_columns(self, pg_engine):
        created = await UserCRUD.create(UserCreate(email="j@x.io", name="old"), returning=True)
        updated = await UserCRUD.upsert(UserUpsert(email="j@x.io", name="new"), returning=True)
        assert updated.id == created.id
        assert updated.name == "new"

    @pytest.mark.asyncio
    async def test_upsert_does_not_rekey(self, pg_engine):
        created = await UserCRUD.create(UserCreate(email="k@x.io", name="old"), returning=True)
        updated = await IdUserCRUD.upsert(IdUpsert(id=999999, email="k@x.io", name="new"), returning=True)
        assert updated.id == created.id
        assert updated.name == "new"
        with pytest.raises(NotFoundError):
            await UserCRUD.get(999999, raise_not_found=True)

    @pytest.mark.asyncio
    async def test_upsert_key_only_model_ensure_exists(self, pg_engine):
        # No non-key columns to update: upsert degenerates to a noop
        # ON CONFLICT (pk) DO UPDATE SET pk=pk when RETURNING is requested,
        # so the existing row is returned on conflict. Without RETURNING it
        # uses cheaper ON CONFLICT DO NOTHING (no UPDATE triggers).
        first = await KeyOnlyCRUD.upsert(KeyOnlyUpsert(name="k1"), returning=True)
        assert first.name == "k1"
        again = await KeyOnlyCRUD.upsert(KeyOnlyUpsert(name="k1"), returning=True)
        assert again is not None
        assert again.name == "k1"
        total, _ = await KeyOnlyCRUD.get_many()
        assert total == 1

        assert await KeyOnlyCRUD.upsert(KeyOnlyUpsert(name="k1"), returning=False) is None

    @pytest.mark.asyncio
    async def test_upsert_no_conflict_target(self, pg_engine):
        with pytest.raises(ValueError, match="conflict_target is None"):
            await NoIndexCRUD.upsert(UserUpsert(email="n@x.io"))

    @pytest.mark.asyncio
    async def test_upsert_no_returning(self, pg_engine):
        assert await UserCRUD.upsert(UserUpsert(email="r@x.io"), returning=False) is None
        total, _ = await UserCRUD.get_many()
        assert total == 1

    @pytest.mark.asyncio
    async def test_upsert_many(self, pg_engine):
        await UserCRUD.create(UserCreate(email="s@x.io", name="old"))
        rows = await UserCRUD.upsert_many(
            [UserUpsert(email="s@x.io", name="upd"), UserUpsert(email="t@x.io", name="new")],
            returning=True,
        )
        assert sorted(r.email for r in rows) == ["s@x.io", "t@x.io"]
        assert next(r for r in rows if r.email == "s@x.io").name == "upd"

    @pytest.mark.asyncio
    async def test_upsert_many_no_returning(self, pg_engine):
        assert await UserCRUD.upsert_many([UserUpsert(email="v@x.io")], returning=False) is None
        total, _ = await UserCRUD.get_many()
        assert total == 1

    @pytest.mark.asyncio
    async def test_upsert_many_empty(self, pg_engine):
        assert await UserCRUD.upsert_many([]) == []

    @pytest.mark.asyncio
    async def test_upsert_aliased_conflict(self, pg_engine):
        created = await AliasUserCRUD.create(AliasUserCreate.model_validate({"email": "au@x.io", "name": "old"}))
        assert created is None
        updated = await AliasUserCRUD.upsert(
            AliasUserCreate.model_validate({"email": "au@x.io", "name": "new"}), returning=True
        )
        assert updated.name == "new"
        total, rows = await AliasUserCRUD.get_many()
        assert total == 1
        assert rows[0].email == "au@x.io"

    @pytest.mark.asyncio
    async def test_upsert_composite(self, pg_engine):
        user = await UserCRUD.create(UserCreate(email="mc@x.io"), returning=True)
        row = await MembUpsertCRUD.upsert(MembUpsert(user_id=user.id, room="g", role="member"), returning=True)
        assert row.role == "member"
        row = await MembUpsertCRUD.upsert(MembUpsert(user_id=user.id, room="g", role="admin"), returning=True)
        assert (row.user_id, row.room, row.role) == (user.id, "g", "admin")
        total, _ = await MembCRUD.get_many()
        assert total == 1

    @pytest.mark.asyncio
    async def test_upsert_many_mixed_models(self):
        with pytest.raises(TypeError, match="mix of different models"):
            await UserCRUD.upsert_many(
                [UserUpsert(email="w@x.io"), UserCreate(email="w2@x.io")]  # type: ignore[list-item]
            )
