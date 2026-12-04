import pytest

from pgcrud import AlreadyExistsError
from tests.integration.models import FlagCRUD, UserCreate, UserCRUD

pytestmark = pytest.mark.integration


class TestCopy:
    @pytest.mark.asyncio
    async def test_copy_records(self, pg_engine):
        records = [UserCreate(email=f"c{i:03d}@x.io", name=f"n{i}") for i in range(50)]
        await UserCRUD.copy_records(records)
        total, rows = await UserCRUD.get_many()
        assert total == 50
        assert sorted(r.email for r in rows) == [f"c{i:03d}@x.io" for i in range(50)]

    @pytest.mark.asyncio
    async def test_copy_records_chunked(self, pg_engine):
        records = [UserCreate(email=f"c{i:03d}@x.io", name=f"n{i}") for i in range(50)]
        await UserCRUD.copy_records(records, chunk_size=10)
        total, rows = await UserCRUD.get_many()
        assert total == 50
        assert sorted(r.email for r in rows) == [f"c{i:03d}@x.io" for i in range(50)]

    @pytest.mark.asyncio
    async def test_copy_records_isolated(self, pg_engine):
        records = [UserCreate(email=f"i{i}@x.io") for i in range(5)]
        await UserCRUD.copy_records(records, isolated=True)
        total, _ = await UserCRUD.get_many()
        assert total == 5

    @pytest.mark.asyncio
    async def test_copy_records_explicit_columns(self, pg_engine):
        records = [UserCreate(email="e@x.io", name="nm")]
        await UserCRUD.copy_records(records, columns=["email", "name"])
        total, rows = await UserCRUD.get_many()
        assert total == 1
        assert rows[0].name == "nm"

    @pytest.mark.asyncio
    async def test_copy_records_duplicate(self, pg_engine):
        await UserCRUD.create(UserCreate(email="dup@x.io"))
        with pytest.raises(AlreadyExistsError):
            await UserCRUD.copy_records([UserCreate(email="dup@x.io")])

    @pytest.mark.asyncio
    async def test_copy_duplicate_constraint_name(self, pg_engine):
        await UserCRUD.create(UserCreate(email="dup2@x.io"))
        with pytest.raises(AlreadyExistsError) as exc_info:
            await UserCRUD.copy_records_fast([{"email": "dup2@x.io", "name": "x"}])
        assert "email" in (exc_info.value.constraint_name or "")

    @pytest.mark.asyncio
    async def test_copy_fast_dicts(self, pg_engine):
        await UserCRUD.copy_records_fast([{"email": f"f{i}@x.io", "name": "fast"} for i in range(10)])
        total, _ = await UserCRUD.get_many()
        assert total == 10

    @pytest.mark.asyncio
    async def test_copy_fast_single_column(self, pg_engine):
        await FlagCRUD.copy_records_fast([{"name": "a"}, {"name": "b"}])
        total, rows = await FlagCRUD.get_many()
        assert total == 2
        assert sorted(r.name for r in rows) == ["a", "b"]

    @pytest.mark.asyncio
    async def test_copy_empty_records(self, pg_engine):
        await UserCRUD.copy_records([])
        await UserCRUD.copy_records_fast([])
        total, _ = await UserCRUD.get_many()
        assert total == 0

    @pytest.mark.asyncio
    async def test_copy_validation(self):
        with pytest.raises(ValueError, match="no columns to copy"):
            await UserCRUD.copy_records([UserCreate(email="v@x.io")], columns=[])
        with pytest.raises(ValueError, match="chunk_size must be"):
            await UserCRUD.copy_records([UserCreate(email="v@x.io")], chunk_size=0)
        with pytest.raises(ValueError, match="no columns to copy"):
            await UserCRUD.copy_records_fast([{"nope": 1}])
