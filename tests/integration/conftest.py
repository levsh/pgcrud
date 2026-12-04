import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from pgcrud.db import bind_engine
from tests.conftest import POSTGRES_DB, POSTGRES_PASSWORD, POSTGRES_PORT, POSTGRES_USER
from tests.integration.models import Base
from tests.utils import docker_available, get_ip


@pytest.fixture(autouse=True, scope="session")
def _require_docker():
    if not docker_available():
        pytest.skip("Docker daemon is not available")


@pytest_asyncio.fixture(scope="function")
async def pg_engine(postgres):
    dsn = f"postgresql+asyncpg://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{get_ip(postgres)}:{POSTGRES_PORT}/{POSTGRES_DB}"
    engine = create_async_engine(dsn)
    bind_engine(engine)
    try:
        yield engine
    finally:
        await engine.dispose()


@pytest_asyncio.fixture(autouse=True)
async def clean_tables(pg_engine):
    async with pg_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        table_names = ", ".join(f'"{t.name}"' for t in Base.metadata.sorted_tables)
        if table_names:
            await conn.execute(text(f"TRUNCATE TABLE {table_names} RESTART IDENTITY CASCADE"))
    yield
