# pgcrud

Асинхронная библиотека для CRUD-операций с PostgreSQL на базе SQLAlchemy (async), asyncpg и Pydantic.

Идея проекта: описать таблицу SQLAlchemy и Pydantic-схемы,
а затем работать с данными через типизированный класс `CRUD` без ручного написания однотипных SQL/ORM-запросов.

## Возможности

- Асинхронные операции `create`, `get`, `get_many`, `update`, `delete`, `upsert` и batch-варианты.
- Валидация входных/выходных данных через Pydantic-модели.
- Поддержка `returning`, фильтров `where`, сортировки, пагинации (offset и keyset cursor).
- Eager loading связей (`joinedload`) со стратегиями `joined` / `selectin`.
- Транзакции и вложенные savepoint-транзакции через `pgcrud.db.transaction()`.
- Блокировки строк (`FOR UPDATE` / `NOWAIT` / `SKIP LOCKED`) внутри транзакции.

## Требования

Python 3.12+, PostgreSQL.

## Быстрый старт

```python
import asyncio

from pydantic import BaseModel
from sqlalchemy import String
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from pgcrud import CRUD
from pgcrud.db import bind_engine


class Base(DeclarativeBase):
    pass


class UserTable(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    email: Mapped[str] = mapped_column(String(100), unique=True)
    name: Mapped[str] = mapped_column(String(100), default="")


class UserCreate(BaseModel):
    email: str
    name: str = ""


class UserUpdate(BaseModel):
    id: int
    email: str | None = None
    name: str | None = None


class UserOut(BaseModel):
    id: int
    email: str
    name: str = ""


class UserCRUD(CRUD[UserTable, UserOut]):
    model_db = UserTable
    model_create = UserCreate
    model_update = UserUpdate
    key = "id"


async def main() -> None:
    engine = create_async_engine("postgresql+asyncpg://user:pass@localhost/db")
    bind_engine(engine)

    created = await UserCRUD.create(
        UserCreate(email="alice@example.com", name="Alice"),
        returning=True,
    )

    user = await UserCRUD.get(created.id, raise_not_found=True)
    updated = await UserCRUD.update(
        UserUpdate(id=user.id, name="Алиса"),
        returning=True,
    )
    await UserCRUD.delete(updated.id)

    await engine.dispose()


asyncio.run(main())
```

## Выборка списка

```python
from pgcrud import OrderBy

total, users = await UserCRUD.get_many(
    page=1,
    page_size=20,
    order_by=OrderBy(by="id", order="desc"),
    where=UserCRUD._table.c.name != "",
)
```

`get_many` возвращает кортеж `(total, rows)`.
Также поддерживается keyset-пагинация через `cursor=...` (вместе с `order_by` и `page_size`).

## Связи (joinedload)

```python
from sqlalchemy import ForeignKey
from sqlalchemy.orm import Mapped, mapped_column, relationship


class PostTable(Base):
    __tablename__ = "posts"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    title: Mapped[str] = mapped_column(String(100), default="")

    author: Mapped[UserTable] = relationship()


class PostOut(BaseModel):
    id: int
    user_id: int
    title: str = ""


class PostWithAuthor(PostOut):
    author: UserOut | None = None


class PostCRUD(CRUD[PostTable, PostOut]):
    model_db = PostTable
    key = "id"


post = await PostCRUD.get(
    1,
    joinedload=["author"],
    model=PostWithAuthor,
    raise_not_found=True,
)
```

Для коллекций используется стратегия `selectin` (можно указать явно: `joinedload={"posts": "selectin"}`).

## Транзакции

```python
from pgcrud.db import transaction

async with transaction():
    await UserCRUD.create(UserCreate(email="a@example.com", name="A"))
    await UserCRUD.create(UserCreate(email="b@example.com", name="B"))
```

Вложенные `transaction()` используют savepoint, поэтому ошибку во вложенном блоке можно обработать и продолжить внешнюю транзакцию.
