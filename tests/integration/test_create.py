import pytest
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError

from pgcrud import CRUD, AlreadyExistsError
from tests.integration.models import (
    ChunkedUserCRUD,
    LinkCreate,
    PostCreate,
    PostCRUD,
    UserCreate,
    UserCRUD,
    UserOut,
    UserTable,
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


class TestCreate:
    @pytest.mark.asyncio
    async def test_create_returning(self, pg_engine):
        created = await UserCRUD.create(UserCreate(email="a@x.io", name="ann"), returning=True)
        assert created.id > 0
        assert created.email == "a@x.io"
        fetched = await UserCRUD.get(created.id, raise_not_found=True)
        assert fetched == created

    @pytest.mark.asyncio
    async def test_create_default_no_returning(self, pg_engine):
        created = await UserCRUD.create(UserCreate(email="z@x.io"))
        assert created is None
        total, _ = await UserCRUD.get_many()
        assert total == 1

    @pytest.mark.asyncio
    async def test_create_no_returning(self, pg_engine):
        result = await UserCRUD.create(UserCreate(email="b@x.io"), returning=False)
        assert result is None
        total, rows = await UserCRUD.get_many(where=UserCRUD._table.c.email == "b@x.io")
        assert total == 1
        assert rows[0].email == "b@x.io"

    @pytest.mark.asyncio
    async def test_create_duplicate(self, pg_engine):
        await UserCRUD.create(UserCreate(email="c@x.io"))
        with pytest.raises(AlreadyExistsError) as exc_info:
            await UserCRUD.create(UserCreate(email="c@x.io"))
        assert "email" in (exc_info.value.constraint_name or "")

    @pytest.mark.asyncio
    async def test_create_missing_fk_raises(self, pg_engine):
        with pytest.raises(IntegrityError):
            await PostCRUD.create(PostCreate(user_id=999999, title="orphan"))

    @pytest.mark.asyncio
    async def test_create_missing_fk_silent(self, pg_engine):
        result = await PostCRUD.create(
            PostCreate(user_id=999999, title="orphan"),
            raise_missing_fk=False,
            returning=True,
        )
        assert result is None
        total, _ = await PostCRUD.get_many()
        assert total == 0

    @pytest.mark.asyncio
    async def test_create_many_chunked(self, pg_engine):
        items = [UserCreate(email=f"u{i}@x.io", name=f"n{i}") for i in range(5)]
        rows = await ChunkedUserCRUD.create_many(items, returning=True)
        assert len(rows) == 5
        assert [r.email for r in rows] == [f"u{i}@x.io" for i in range(5)]

    @pytest.mark.asyncio
    async def test_create_many_no_returning(self, pg_engine):
        items = [UserCreate(email=f"v{i}@x.io") for i in range(3)]
        assert await ChunkedUserCRUD.create_many(items, returning=False) is None
        total, _ = await ChunkedUserCRUD.get_many()
        assert total == 3

    @pytest.mark.asyncio
    async def test_create_many_empty(self, pg_engine):
        assert await UserCRUD.create_many([]) == []

    @pytest.mark.asyncio
    async def test_create_many_mixed_models(self, pg_engine):
        with pytest.raises(TypeError, match="mix of different models"):
            await UserCRUD.create_many([UserCreate(email="m@x.io"), LinkCreate(a_id=1, b_id=2)])  # type: ignore[list-item]

    @pytest.mark.asyncio
    async def test_create_many_duplicate(self, pg_engine):
        items = [UserCreate(email="d@x.io"), UserCreate(email="d@x.io")]
        with pytest.raises(AlreadyExistsError):
            await UserCRUD.create_many(items)

    @pytest.mark.asyncio
    async def test_create_aliased_roundtrip(self, pg_engine):
        created = await AliasUserCRUD.create(
            AliasUserCreate.model_validate({"email": "al@x.io", "name": "ali"}), returning=True
        )
        assert created.id > 0
        assert created.email == "al@x.io"
        assert created.name == "ali"
        fetched = await AliasUserCRUD.get(created.id, raise_not_found=True)
        assert fetched == created

    @pytest.mark.asyncio
    async def test_create_many_returning_missing_fk_silent(self, pg_engine):
        user = await UserCRUD.create(UserCreate(email="k@x.io"), returning=True)
        rows = await PostCRUD.create_many(
            [
                PostCreate(user_id=999999, title="orphan"),
                PostCreate(user_id=user.id, title="kept"),
            ],
            raise_missing_fk=False,
            returning=True,
        )
        assert len(rows) == 1
        assert rows[0].title == "kept"
        total, _ = await PostCRUD.get_many()
        assert total == 1
