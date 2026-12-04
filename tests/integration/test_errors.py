import pytest

from pgcrud import CRUD, NotFoundError, OperationDisabledError
from tests.integration.models import (
    UserCreate,
    UserCRUD,
    UserOut,
    UserTable,
    UserUpdate,
)

pytestmark = pytest.mark.integration


class CreateOnlyCRUD(CRUD[UserTable, UserOut]):
    model_db = UserTable
    model_create = UserCreate
    key = "id"
    conflict_target = ["email"]


class TestErrors:
    @pytest.mark.asyncio
    async def test_upsert_disabled_on_create_only(self, pg_engine):
        with pytest.raises(OperationDisabledError):
            await CreateOnlyCRUD.upsert(UserCreate(email="a@x.io"))

    @pytest.mark.asyncio
    async def test_upsert_many_disabled_on_create_only(self, pg_engine):
        with pytest.raises(OperationDisabledError):
            await CreateOnlyCRUD.upsert_many([UserCreate(email="a@x.io")])

    @pytest.mark.asyncio
    async def test_update_disabled_on_create_only(self, pg_engine):
        with pytest.raises(OperationDisabledError):
            await CreateOnlyCRUD.update(UserUpdate(id=1, name="x"))

    @pytest.mark.asyncio
    async def test_get_or_create_allowed_on_create_only(self, pg_engine):
        created = await CreateOnlyCRUD.get_or_create(UserCreate(email="b@x.io", name="bee"))
        assert created.id > 0
        assert created.name == "bee"

    @pytest.mark.asyncio
    async def test_wrong_input_type(self, pg_engine):
        with pytest.raises(TypeError, match="incorrect input type"):
            await UserCRUD.create(UserUpdate(id=1, name="x"))  # type: ignore[arg-type]

    @pytest.mark.asyncio
    async def test_get_or_create_no_conflict_target_raises(self, pg_engine):
        class NoConflictCRUD(CRUD[UserTable, UserOut]):
            model_db = UserTable
            model_create = UserCreate
            key = "id"

        with pytest.raises(ValueError, match="conflict_target is None"):
            await NoConflictCRUD.get_or_create(UserCreate(email="z@x.io", name="z"))
