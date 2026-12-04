import pytest

from pgcrud import NotFoundError
from tests.integration.models import MembCreate, MembCRUD, UserCreate, UserCRUD

pytestmark = pytest.mark.integration


class TestDelete:
    @pytest.mark.asyncio
    async def test_delete_returning(self, pg_engine):
        created = await UserCRUD.create(UserCreate(email="a@x.io", name="ann"), returning=True)
        deleted = await UserCRUD.delete(created.id, returning=True)
        assert deleted.id == created.id
        with pytest.raises(NotFoundError):
            await UserCRUD.get(created.id, raise_not_found=True)

    @pytest.mark.asyncio
    async def test_delete_no_returning(self, pg_engine):
        created = await UserCRUD.create(UserCreate(email="b@x.io"), returning=True)
        assert await UserCRUD.delete(created.id, returning=False) is None
        total, _ = await UserCRUD.get_many()
        assert total == 0

    @pytest.mark.asyncio
    async def test_delete_missing_raises(self, pg_engine):
        with pytest.raises(NotFoundError):
            await UserCRUD.delete(999999, raise_not_found=True)

    @pytest.mark.asyncio
    async def test_delete_missing_no_raise(self, pg_engine):
        assert await UserCRUD.delete(999999, raise_not_found=False, returning=False) is None

    @pytest.mark.asyncio
    async def test_delete_missing_default_no_raise(self, pg_engine):
        assert await UserCRUD.delete(999999) is None

    @pytest.mark.asyncio
    async def test_delete_not_equal(self, pg_engine):
        first = await UserCRUD.create(UserCreate(email="c@x.io"), returning=True)
        await UserCRUD.create(UserCreate(email="d@x.io"))
        assert await UserCRUD.delete(first.id, op="ne", returning=False) is None
        total, rows = await UserCRUD.get_many()
        assert total == 1
        assert rows[0].id == first.id

    @pytest.mark.asyncio
    async def test_delete_composite_not_equal(self, pg_engine):
        user = await UserCRUD.create(UserCreate(email="e@x.io"), returning=True)
        for room in ("a", "b", "c"):
            await MembCRUD.create(MembCreate(user_id=user.id, room=room))
        assert await MembCRUD.delete((user.id, "b"), op="ne", returning=False) is None
        total, rows = await MembCRUD.get_many()
        assert total == 1
        assert (rows[0].user_id, rows[0].room) == (user.id, "b")
