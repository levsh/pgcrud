import pytest
from pydantic import BaseModel

from pgcrud import CRUD, NotFoundError
from tests.integration.models import (
    MembCreate,
    MembCRUD,
    UserCreate,
    UserCRUD,
    UserOut,
    UserTable,
)

pytestmark = pytest.mark.integration


class SlimUserOut(BaseModel):
    id: int


class SlimUserCRUD(CRUD[UserTable, SlimUserOut]):
    model_db = UserTable
    model_create = UserCreate
    key = "id"


class TestGet:
    @pytest.mark.asyncio
    async def test_get_missing_raises(self, pg_engine):
        with pytest.raises(NotFoundError):
            await UserCRUD.get(999999, raise_not_found=True)

    @pytest.mark.asyncio
    async def test_get_missing_no_raise(self, pg_engine):
        assert await UserCRUD.get(999999, raise_not_found=False) is None

    @pytest.mark.asyncio
    async def test_get_missing_default_no_raise(self, pg_engine):
        assert await UserCRUD.get(999999) is None

    @pytest.mark.asyncio
    async def test_get_or_create_new(self, pg_engine):
        created = await UserCRUD.get_or_create(UserCreate(email="g@x.io", name="g"))
        assert created.id > 0
        assert created.name == "g"

    @pytest.mark.asyncio
    async def test_get_or_create_existing_is_noop(self, pg_engine):
        created = await UserCRUD.create(UserCreate(email="h@x.io", name="orig"), returning=True)
        again = await UserCRUD.get_or_create(UserCreate(email="h@x.io", name="changed"))
        assert again.id == created.id
        assert again.name == "orig"

    @pytest.mark.asyncio
    async def test_get_composite_dict_and_tuple(self, pg_engine):
        user = await UserCRUD.create(UserCreate(email="m@x.io"), returning=True)
        await MembCRUD.create(MembCreate(user_id=user.id, room="general", role="admin"))
        by_dict = await MembCRUD.get({"user_id": user.id, "room": "general"}, raise_not_found=True)
        by_tuple = await MembCRUD.get((user.id, "general"), raise_not_found=True)
        assert by_dict.role == "admin"
        assert by_tuple == by_dict
        with pytest.raises(NotFoundError):
            await MembCRUD.get({"user_id": user.id, "room": "missing"}, raise_not_found=True)

    @pytest.mark.asyncio
    async def test_get_lock_outside_transaction(self, pg_engine):
        with pytest.raises(RuntimeError, match="requires transaction"):
            await UserCRUD.get(1, lock="update")

    @pytest.mark.asyncio
    async def test_get_many_lock_outside_transaction(self, pg_engine):
        with pytest.raises(RuntimeError, match="requires transaction"):
            await UserCRUD.get_many(lock="nowait")

    @pytest.mark.asyncio
    async def test_get_model_wider_than_default(self, pg_engine):
        created = await UserCRUD.create(UserCreate(email="w@x.io", name="wide"), returning=True)
        fetched = await SlimUserCRUD.get(created.id, model=UserOut, raise_not_found=True)
        assert (fetched.id, fetched.email, fetched.name) == (created.id, "w@x.io", "wide")
