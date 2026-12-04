from __future__ import annotations

import functools
import operator
import typing
import weakref
from collections.abc import AsyncGenerator, Callable, Coroutine, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any, ClassVar, Literal, overload

import sqlalchemy as sa
from asyncpg.exceptions import UniqueViolationError
from pydantic import BaseModel, TypeAdapter, field_validator
from pydantic.aliases import AliasChoices, AliasPath
from sqlalchemy import (
    BinaryExpression,
    ClauseElement,
    Column,
    ColumnElement,
    Delete,
    Select,
    Update,
    delete,
    func,
    select,
    update,
)
from sqlalchemy.dialects.postgresql import Insert
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncConnection
from sqlalchemy.orm import DeclarativeBase, QueryableAttribute
from sqlalchemy.sql.elements import BooleanClauseList

from .db import get_conn, is_in_transaction, isolated_transaction, transaction

# ============================================================================
# Exceptions
# ============================================================================


class CRUDError(Exception):
    pass


class NotFoundError(CRUDError):
    pass


class OperationDisabledError(CRUDError):
    pass


class AlreadyExistsError(CRUDError):
    def __init__(
        self,
        message: str,
        constraint_name: str | None = None,
        *,
        _original: BaseException | None = None,
    ) -> None:
        self.constraint_name = constraint_name
        self._original = _original
        super().__init__(message)


# ============================================================================
# Schemas
# ============================================================================


LoadStrategy = Literal["auto", "selectin", "joined"]

LockMode = Literal["update", "nowait", "skip_locked"]

OrderType = Literal["asc", "desc"]


class OrderBy(BaseModel):
    by: Any
    order: OrderType = "asc"
    collate: str | None = None

    @field_validator("order", mode="before")
    @classmethod
    def validate_order(cls, value: Any) -> Any:
        if value is None:
            value = "asc"
        return value

    @field_validator("by", mode="after")
    @classmethod
    def validate_by(cls, value: Any) -> Any:
        if isinstance(value, str):
            if not value:
                raise ValueError("OrderBy.by must be a non-empty column name or expression")
            return value
        if isinstance(value, (ColumnElement, QueryableAttribute)):
            return value
        raise ValueError(f"OrderBy.by must be a column name (str) or SQLAlchemy expression, got {type(value).__name__}")


class ModelAdapter:
    def __init__(self, tp: Any) -> None:
        self.ta = TypeAdapter(tp)

    def model_validate(self, obj: Any, *args: Any, extra: Any = None, **kwds: Any) -> Any:
        return self.ta.validate_python(obj, *args, from_attributes=True, extra=extra, **kwds)


# ============================================================================
# Relationship loading
# ============================================================================


@dataclass
class _RelInfo:
    name: str
    dotted: str
    prop: Any
    uselist: bool
    resolved_strategy: LoadStrategy
    target_table: sa.Table
    children: list[_RelInfo] = field(default_factory=list)

    local_cols: tuple[Column[Any], ...] = ()
    local_names: tuple[str, ...] = ()
    remote_cols: tuple[Column[Any], ...] = ()
    remote_names: tuple[str, ...] = ()
    prefix: str = ""
    selectin_columns: list[Any] | None = None
    order_by: tuple[Any, ...] = ()
    collection_type: str = "list"
    collection_key: str | None = None
    extra_where: tuple[Any, ...] = ()
    innerjoin: bool = False
    secondary_table: sa.Table | None = None
    secondaryjoin: Any = None

    _keyfunc: Any = field(repr=False, default=None)

    def __post_init__(self) -> None:
        if not self.prefix:
            self.prefix = f"__{self.dotted}__"
        if (
            self.collection_type == "dict"
            and not self.collection_key
            and self._keyfunc is None
            and hasattr(self, "prop")
        ):
            with suppress(Exception):
                self._keyfunc = self.prop.collection_class().keyfunc


class _RelationLoader:
    """
    Eager loading of relationships (joined / selectin)
    """

    # pylint: disable=protected-access

    def __init__(self, crud_cls: Any) -> None:
        self.crud_cls = crud_cls

    @staticmethod
    def _parent_key(names: tuple[str, ...], mapping: Any) -> Any:
        """
        Composite-aware key lookup with [] access (row mappings)
        """
        if len(names) > 1:
            return tuple(mapping[n] for n in names)
        return mapping[names[0]]

    @staticmethod
    def _parent_key_opt(names: tuple[str, ...], mapping: dict[str, Any]) -> Any:
        """
        Composite-aware key lookup with .get access (plain dicts)
        """
        if len(names) > 1:
            return tuple(mapping.get(n) for n in names)
        return mapping.get(names[0])

    def normalize_rel_source(self, source: Any) -> dict[str, Any]:
        if isinstance(source, dict):
            return source
        crud_cls = self.crud_cls
        join_pairs, extra_where = crud_cls._extract_join_parts(source)
        local_cols = tuple(p[0] for p in join_pairs)
        remote_cols = tuple(p[1] for p in join_pairs)
        return self.build_rel_dict(
            source,
            local_cols,
            remote_cols,
            extra_where,
        )

    @staticmethod
    def build_rel_dict(
        prop: Any,
        local_cols: tuple[Column[Any], ...],
        remote_cols: tuple[Column[Any], ...],
        extra_where: tuple[Any, ...],
        coll_type: str = "list",
        col_key: str | None = None,
    ) -> dict[str, Any]:
        return {
            "prop": prop,
            "uselist": prop.uselist,
            "target_table": prop.entity.class_.__table__,
            "local_cols": local_cols,
            "local_names": tuple(c.name if hasattr(c, "name") else str(c) for c in local_cols),
            "remote_cols": remote_cols,
            "remote_names": tuple(c.name if hasattr(c, "name") else str(c) for c in remote_cols),
            "extra_where": extra_where,
            "innerjoin": getattr(prop, "innerjoin", False),
            "secondary_table": getattr(prop, "secondary", None),
            "secondaryjoin": getattr(prop, "secondaryjoin", None),
            "collection_type": coll_type,
            "collection_key": col_key,
        }

    def _build_rel(
        self,
        name: str,
        dotted: str,
        source: Any,
        strategies: dict[str, LoadStrategy],
    ) -> _RelInfo:
        crud_cls = self.crud_cls
        source = self.normalize_rel_source(source)
        uselist = source["uselist"]
        explicit = strategies.get(dotted)
        strategy: LoadStrategy
        if explicit and explicit != "auto":
            strategy = explicit
        else:
            strategy = "selectin" if uselist else "joined"

        if strategy == "joined" and uselist:
            raise ValueError(
                f"JOINED strategy is not allowed for to-many relation '{dotted}' "
                f"on {crud_cls.__name__}, use SELECTIN instead"
            )

        prop = source["prop"]
        coll_type, col_key = crud_cls._detect_collection_metadata(prop)
        return _RelInfo(
            name=name,
            dotted=dotted,
            prop=prop,
            uselist=uselist,
            resolved_strategy=strategy,
            target_table=source["target_table"],
            local_cols=source["local_cols"],
            local_names=source["local_names"],
            remote_cols=source["remote_cols"],
            remote_names=source["remote_names"],
            order_by=(prop.order_by if hasattr(prop, "order_by") and prop.order_by else ()),
            collection_type=coll_type,
            collection_key=col_key,
            extra_where=source.get("extra_where", ()),
            innerjoin=source.get("innerjoin", False),
            secondary_table=source.get("secondary_table"),
            secondaryjoin=source.get("secondaryjoin"),
        )

    def parse_rel_paths(self, joinedload: dict[str, LoadStrategy]) -> list[_RelInfo]:
        crud_cls = self.crud_cls
        if not joinedload or not crud_cls._rel_map:
            return []

        paths = list(joinedload.keys())
        strategies = joinedload

        tree: dict[str, _RelInfo] = {}

        for path in paths:
            parts = path.split(".")
            first = parts[0]

            if first not in crud_cls._rel_map:
                raise ValueError(f"unknown relation '{first}' for {crud_cls.__name__}")

            if first not in tree:
                tree[first] = self._build_rel(first, first, crud_cls._rel_map[first], strategies)

            node = tree[first]
            for i in range(1, len(parts)):
                part = parts[i]
                child = next((c for c in node.children if c.name == part), None)
                if not child:
                    child_mapper = sa.inspect(node.prop.entity.class_)
                    if not hasattr(child_mapper, "relationships"):
                        err_msg = "unknown relation '{}' for {}".format(".".join(parts[: i + 1]), crud_cls.__name__)
                        raise ValueError(err_msg)
                    child_prop = child_mapper.relationships.get(part)
                    if child_prop is None:
                        err_msg = "unknown relation '{}' for {}".format(".".join(parts[: i + 1]), crud_cls.__name__)
                        raise ValueError(err_msg)
                    child_dotted = ".".join(parts[: i + 1])
                    child = self._build_rel(part, child_dotted, child_prop, strategies)
                    node.children.append(child)
                node = child

        return list(tree.values())

    def select_from_cache(self, requested: dict[str, LoadStrategy]) -> list[_RelInfo]:
        crud_cls = self.crud_cls
        by_top: dict[str, list[tuple[list[str], LoadStrategy]]] = {}
        for dotted, strategy in requested.items():
            parts = dotted.split(".")
            by_top.setdefault(parts[0], []).append((parts[1:], strategy))
        result: list[_RelInfo] = []
        for first, subs in by_top.items():
            cached = next((r for r in crud_cls._rel_tree if r.name == first), None)
            if cached is None:
                if first not in crud_cls._rel_map:
                    raise ValueError(f"unknown relation '{first}' for {crud_cls.__name__}")
                raise ValueError(f"relation '{first}' is not declared in joinedload for {crud_cls.__name__}")
            result.append(self._select_node(cached, first, subs, requested))
        return result

    def _select_node(
        self,
        cached: _RelInfo,
        dotted: str,
        subs: list[tuple[list[str], LoadStrategy]],
        requested: dict[str, LoadStrategy],
    ) -> _RelInfo:
        crud_cls = self.crud_cls
        exact = requested.get(dotted)
        strategy = cached.resolved_strategy
        if exact is not None and exact != "auto":
            strategy = exact
        if strategy == "joined" and cached.uselist:
            raise ValueError(
                f"JOINED strategy is not allowed for to-many relation '{dotted}' "
                f"on {crud_cls.__name__}, use SELECTIN instead"
            )
        node = replace(cached, resolved_strategy=strategy, children=[])
        grouped: dict[str, list[tuple[list[str], LoadStrategy]]] = {}
        for rest, strategy in subs:
            if rest:
                grouped.setdefault(rest[0], []).append((rest[1:], strategy))
        for part, subsubs in grouped.items():
            child_cached = next((c for c in cached.children if c.name == part), None)
            if child_cached is None:
                raise ValueError(f"relation '{dotted}.{part}' is not declared in joinedload for {crud_cls.__name__}")
            node.children.append(self._select_node(child_cached, f"{dotted}.{part}", subsubs, requested))
        return node

    def add_joined_columns(self, columns: list[Any], rel: _RelInfo) -> None:
        prefix = rel.prefix
        for col in rel.target_table.columns:
            columns.append(col.label(f"{prefix}{col.name}"))
        for child in rel.children:
            if child.resolved_strategy == "joined":
                self.add_joined_columns(columns, child)

    def apply_joins(self, stmt: Any, rel: _RelInfo) -> Any:
        join_fn = stmt.join if rel.innerjoin else stmt.outerjoin
        if rel.secondary_table is not None and rel.secondaryjoin is not None:
            stmt = join_fn(rel.secondary_table, rel.prop.primaryjoin)
            stmt = join_fn(rel.target_table, rel.secondaryjoin)
        else:
            stmt = join_fn(rel.target_table, rel.prop.primaryjoin)
        for child in rel.children:
            if child.resolved_strategy == "joined":
                stmt = self.apply_joins(stmt, child)
        return stmt

    def extract_joined(self, row: Any, rel: _RelInfo) -> dict[str, Any] | None:
        prefix = rel.prefix
        row_data = row._mapping

        values = {}
        all_none = True
        for key in row_data:
            if key.startswith(prefix):
                inner_key = key[len(prefix) :]
                val = row_data[key]
                if val is not None:
                    all_none = False
                values[inner_key] = val

        if all_none:
            return None
        return values

    def init_selectin_columns(self, rel: _RelInfo) -> list[Any]:
        if rel.selectin_columns is not None:
            return rel.selectin_columns
        columns: list[Any] = list(rel.target_table.columns)
        if rel.secondary_table is not None and rel.secondaryjoin is not None:
            for col in rel.remote_cols:
                columns.append(col.label(f"{rel.prefix}{col.name}"))
        for child in rel.children:
            if child.resolved_strategy == "joined":
                self.add_joined_columns(columns, child)
        rel.selectin_columns = columns
        return columns

    def process_selectin_rows(
        self,
        rows: Any,
        rel: _RelInfo,
        composite: bool,
        secondary: bool,
        remote_names: tuple[str, ...],
    ) -> dict[Any, Any]:
        children_by_parent: dict[Any, Any] = {}
        pk_names = tuple(c.name for c in rel.target_table.primary_key.columns)
        seen_by_parent: dict[Any, set[Any]] = {}
        for row in rows:
            row_data = row._mapping
            child_data = {k: v for k, v in row_data.items() if not k.startswith("__")}

            for child in rel.children:
                if child.resolved_strategy == "joined":
                    nested = self.extract_joined(row, child)
                    if nested:
                        grandchildren = self.extract_joinedload_data(row, child.children)
                        if grandchildren:
                            nested.update(grandchildren)
                        child_data[child.name] = nested

            if secondary:
                fk_value = self._parent_key(tuple(f"{rel.prefix}{n}" for n in remote_names), row_data)
            else:
                fk_value = self._parent_key(remote_names, row_data)

            if rel.collection_type == "dict":
                col = children_by_parent.setdefault(fk_value, {})
                if rel.collection_key:
                    key = child_data.get(rel.collection_key)
                    if key is not None:
                        col[key] = child_data
                        continue
                keyfunc = rel._keyfunc
                key = None
                if keyfunc is not None:
                    try:
                        key = keyfunc(SimpleNamespace(**child_data))
                    except Exception as e:
                        raise ValueError(
                            f"dict keyfunc failed for relation '{rel.dotted}'",
                        ) from e
                if key is None:
                    raise ValueError(
                        f"cannot determine dict key for relation '{rel.dotted}', parent key {fk_value!r}",
                    )
                col[key] = child_data
            elif rel.collection_type == "set":
                col = children_by_parent.setdefault(fk_value, [])
                if pk_names:
                    child_pk = tuple(child_data.get(n) for n in pk_names)
                    seen = seen_by_parent.setdefault(fk_value, set())
                    if child_pk not in seen:
                        seen.add(child_pk)
                        col.append(child_data)
                else:
                    col.append(child_data)
            else:
                children_by_parent.setdefault(fk_value, []).append(child_data)

        return children_by_parent

    def _selectin_stmt(self, rel: _RelInfo, columns: list[Any], values: Any) -> Any:
        stmt = select(*columns).select_from(rel.target_table)
        if rel.secondary_table is not None and rel.secondaryjoin is not None:
            stmt = stmt.join(rel.secondary_table, rel.secondaryjoin)
        if len(rel.remote_cols) > 1:
            stmt = stmt.where(sa.tuple_(*rel.remote_cols).in_(values))
        else:
            stmt = stmt.where(rel.remote_cols[0].in_(values))
        if rel.extra_where:
            stmt = stmt.where(*rel.extra_where)
        if rel.order_by:
            stmt = stmt.order_by(*rel.order_by)
        for child in rel.children:
            if child.resolved_strategy == "joined":
                stmt = self.apply_joins(stmt, child)
        return stmt

    async def load_selectin_batch(self, rel: _RelInfo, parent_pk_values: list[Any]) -> dict[Any, Any]:
        if not parent_pk_values:
            return {}

        crud_cls = self.crud_cls
        parent_pk_values = list(dict.fromkeys(parent_pk_values))

        remote_names = rel.remote_names
        remote_cols = rel.remote_cols
        if not remote_cols:
            return {}

        columns = self.init_selectin_columns(rel)
        secondary = rel.secondary_table is not None and rel.secondaryjoin is not None
        num_cols = len(columns)
        chunk_size = crud_cls._chunk_rows(num_cols)
        composite = len(remote_cols) > 1

        children_by_parent: dict[Any, Any] = {}

        for chunk_start in range(0, len(parent_pk_values), chunk_size):
            chunk = parent_pk_values[chunk_start : chunk_start + chunk_size]
            stmt = self._selectin_stmt(rel, columns, chunk)
            async with crud_cls.get_conn() as conn:
                res = await conn.execute(stmt)
                rows_result = res.all()
            chunk_result = self.process_selectin_rows(rows_result, rel, composite, secondary, remote_names)
            for fk_val, items in chunk_result.items():
                if fk_val in children_by_parent:
                    existing = children_by_parent[fk_val]
                    if rel.collection_type == "dict":
                        existing.update(items)
                    elif isinstance(existing, list):
                        existing.extend(items)
                else:
                    children_by_parent[fk_val] = items

        await self._load_nested_children(rel, children_by_parent)
        return children_by_parent

    async def load_selectin_row(self, rel: _RelInfo, row: Any) -> Any:
        key = self._parent_key(rel.local_names, row._mapping)
        children_by_fk = await self.load_selectin_batch(rel, [key])
        return self.pick_value(rel, children_by_fk.get(key))

    async def _load_nested_children(self, rel: _RelInfo, children_by_parent: dict[Any, Any]) -> None:
        for child in rel.children:
            if child.resolved_strategy == "joined":
                continue
            if not child.local_names or not child.remote_cols:
                continue
            if rel.collection_type == "dict":
                grouped = [items.values() for items in children_by_parent.values()]
            else:
                grouped = list(children_by_parent.values())
            child_rows = [item for items in grouped for item in items]
            if not child_rows:
                continue
            pk_values = [self._parent_key_opt(child.local_names, r) for r in child_rows]
            grandchildren = await self.load_selectin_batch(child, pk_values)
            for r in child_rows:
                key = self._parent_key_opt(child.local_names, r)
                r[child.name] = self.pick_value(child, grandchildren.get(key))
            await self._load_nested_children(child, grandchildren)

    def extract_joinedload_data(self, row: Any, rel_list: list[_RelInfo]) -> dict[str, Any]:
        data = {}
        for rel in rel_list:
            if rel.resolved_strategy == "joined":
                nested = self.extract_joined(row, rel)
                if nested:
                    children = self.extract_joinedload_data(row, rel.children)
                    if children:
                        nested.update(children)
                    data[rel.name] = nested
        return data

    @staticmethod
    def empty_value(rel: _RelInfo) -> Any:
        if rel.collection_type == "dict":
            return {}
        if not rel.uselist:
            return None
        return []

    @staticmethod
    def pick_value(rel: _RelInfo, values: Any) -> Any:
        if values is None:
            return _RelationLoader.empty_value(rel)
        if not rel.uselist and isinstance(values, list):
            return values[0] if values else None
        return values

    @staticmethod
    def _attach_children(
        row_data_list: list[tuple[Any, dict[str, Any]]],
        rel: _RelInfo,
        children_by_fk: dict[Any, Any],
    ) -> None:
        for row, data in row_data_list:
            key = _RelationLoader._parent_key(rel.local_names, row._mapping)
            data[rel.name] = _RelationLoader.pick_value(rel, children_by_fk.get(key))

    async def process_joinedload_rows[O: BaseModel](
        self,
        rows: Any,
        output_model: type[O],
        joined_rels: list[_RelInfo],
        selectin_rels: list[_RelInfo],
        prepare: Any,
        exclude_fields: list[str] | None,
    ) -> list[O]:
        crud_cls = self.crud_cls
        row_data_list: list[tuple[Any, dict[str, Any]]] = []
        for row in rows:
            data = self.extract_joinedload_data(row, joined_rels)
            row_data_list.append((row, data))

        for rel in selectin_rels:
            parent_pks = [self._parent_key(rel.local_names, row._mapping) for row, __ in row_data_list]
            children_by_fk = await self.load_selectin_batch(rel, parent_pks)
            self._attach_children(row_data_list, rel, children_by_fk)

        return [
            crud_cls.from_db(
                row,
                model=output_model,
                data=prepare(row, joinedload=data),
                exclude=exclude_fields,
            )
            for row, data in row_data_list
        ]


class _OrderByColNamespace:
    __slots__ = ("_cols_map", "_table_c")

    def __init__(self, cols_map: dict[str, Any], table_c: Any) -> None:
        self._cols_map = cols_map
        self._table_c = table_c

    def __getattr__(self, name: str) -> Any:
        cols_map = self._cols_map
        if name in cols_map:
            return cols_map[name]
        table_c = self._table_c
        if hasattr(table_c, name):
            return getattr(table_c, name)
        raise AttributeError(name)

    def __getitem__(self, name: str) -> Any:
        cols_map = self._cols_map
        if name in cols_map:
            return cols_map[name]
        return self._table_c[name]


Key = (
    str
    | Column[Any]
    | QueryableAttribute[Any]
    | ColumnElement[Any]
    | tuple[str | Column[Any] | QueryableAttribute[Any] | ColumnElement[Any], ...]
    | None
)

_BATCH_UPDATE_STMT_CACHE_CAP = 32


class CRUD[DB: DeclarativeBase, Out: BaseModel]:
    """
    Base class for async PostgreSQL CRUD operations.

    Subclass and configure class-level attributes to define the database
    table, Pydantic models, and available operations.

    The Out type parameter binds the default output model: subclassing as
    CRUD[UserTable, UserOut] automatically sets cls.model to UserOut
    unless model is assigned explicitly.

    Attributes:
        model_db: SQLAlchemy Table or declarative model class.
        model: Default output Pydantic model.
        model_create: Model(s) for create operations.
        model_upsert: Model(s) for upsert operations.
        model_update: Model(s) for update operations.
        key: Primary key column name(s). Use a string for a single column
            or a tuple of strings for a composite key.
        conflict_target: Columns for conflict detection.
        order_by: Default ordering for queries.
        joinedload: Relations to eagerly load.
        _max_batch_params: Maximum parameters per batch query.
        _max_batch_rows: Maximum rows per create/upsert executemany statement.
        _max_update_rows: Maximum rows per batch update statement.
    """

    model_db: ClassVar[type[DB]]
    model: ClassVar[type[Out] | ModelAdapter | None] = None
    model_create: ClassVar[type[BaseModel] | tuple[type[BaseModel], ...] | None] = None
    model_upsert: ClassVar[type[BaseModel] | tuple[type[BaseModel], ...] | None] = None
    model_update: ClassVar[type[BaseModel] | tuple[type[BaseModel], ...] | None] = None
    key: ClassVar[Key] = None
    conflict_target: ClassVar[list[Any] | None] = None
    engine_name: ClassVar[str | None] = None
    order_by: ClassVar[
        OrderBy | list[OrderBy] | list[OrderBy | ColumnElement[Any]] | ColumnElement[Any] | Callable[..., Any] | None
    ] = None
    joinedload: ClassVar[list[str] | dict[str, str | LoadStrategy] | None] = None

    _rel_map: ClassVar[dict[str, Any]]
    _rel_tree: ClassVar[list[_RelInfo]]
    _joinedload: ClassVar[dict[str, LoadStrategy]]

    _fields_create: ClassVar[dict[type[BaseModel], set[str]]]
    _fields_upsert: ClassVar[dict[type[BaseModel], set[str]]]
    _fields_update: ClassVar[dict[type[BaseModel], set[str]]]
    _ops_enabled: ClassVar[dict[str, bool]]
    _build_cached: ClassVar[Callable[[tuple[Any, ...]], Any]]
    _returning_columns_cache: ClassVar[weakref.WeakKeyDictionary[type[BaseModel], tuple[Column[Any], ...]]]
    _table: ClassVar[sa.Table]
    _resolved_key: ClassVar[tuple[str | ColumnElement[Any], ...] | None] = None
    _resolved_conflict_target: ClassVar[list[Any] | None] = None

    _max_batch_params: ClassVar[int] = 30000
    _max_batch_rows: ClassVar[int] = 1000
    _max_update_rows: ClassVar[int] = 10000

    _relation_loader: ClassVar[_RelationLoader]

    def __init__(self, *args: Any, **kwds: Any) -> None:
        raise TypeError(f"{type(self).__name__} cannot be instantiated, use classmethods")

    def __init_subclass__(cls, **kwds: Any) -> None:
        super().__init_subclass__(**kwds)
        cls._resolved_key = None
        cls._resolved_conflict_target = None
        cls._returning_columns_cache = weakref.WeakKeyDictionary()
        cls._rel_tree = []
        cls._joinedload = {}
        cls._init_default_model_db()
        cls._init_default_model()
        cls._validate_model_db()
        cls._build_cached = cls._make_template_cache()
        cls._relation_loader = _RelationLoader(cls)
        cls._init_field_maps()
        cls._init_table_config()
        cls._init_relations()

    @classmethod
    def _init_default_model_db(cls) -> None:
        if getattr(cls, "model_db", None) is not None:
            return
        for base in getattr(cls, "__orig_bases__", ()):
            args = typing.get_args(base)
            if len(args) >= 1 and isinstance(args[0], type) and issubclass(args[0], DeclarativeBase):
                cls.model_db = typing.cast(type[DB], args[0])
                return

    @classmethod
    def _init_default_model(cls) -> None:
        if cls.model is not None:
            return
        for base in getattr(cls, "__orig_bases__", ()):
            args = typing.get_args(base)
            if len(args) >= 2 and (
                isinstance(args[1], type) and issubclass(args[1], BaseModel) or isinstance(args[1], ModelAdapter)
            ):
                cls.model = typing.cast(type[Out], args[1])
                return

    @classmethod
    def _validate_model_db(cls) -> None:
        model_db = getattr(cls, "model_db", None)
        if model_db is None:
            raise ValueError(f"{cls.__name__}.model_db is required")
        cls._table = getattr(model_db, "__table__", model_db)

    @classmethod
    def _init_table_config(cls) -> None:
        cls._resolved_key = cls._resolve_key(None)

        if cls.conflict_target is not None:
            cls._resolved_conflict_target = [
                getattr(cls._table.c, e) if isinstance(e, str) else e for e in cls.conflict_target
            ]
        else:
            cls._resolved_conflict_target = None

    @staticmethod
    def _ensure_tuple(val: Any) -> tuple[Any, ...] | Literal[False]:
        if val is False or val is None:
            return False
        if isinstance(val, tuple):
            return val
        if isinstance(val, list):
            return tuple(val)
        return (val,)

    @staticmethod
    def _field_candidates(field_name: str, field_info: Any) -> tuple[str, ...]:
        candidates: list[str] = []
        for alias in (
            getattr(field_info, "serialization_alias", None),
            getattr(field_info, "validation_alias", None),
        ):
            if isinstance(alias, str):
                candidates.append(alias)
            elif isinstance(alias, AliasChoices):
                candidates.extend(c for c in alias.choices if isinstance(c, str))
            elif isinstance(alias, AliasPath):
                head = alias.path[0] if alias.path else None
                if isinstance(head, str):
                    candidates.append(head)
        if not hasattr(field_info, "serialization_alias") and not hasattr(field_info, "validation_alias"):
            alias = getattr(field_info, "alias", None)
            if isinstance(alias, str):
                candidates.append(alias)
        candidates.append(field_name)
        return tuple(candidates)

    @staticmethod
    def _output_column(field_name: str, field_info: Any, db_columns: set[str]) -> str | None:
        alias = getattr(field_info, "serialization_alias", None)
        if alias is None and not hasattr(field_info, "validation_alias"):
            alias = getattr(field_info, "alias", None)
        if isinstance(alias, str) and alias in db_columns:
            return alias
        if field_name in db_columns:
            return field_name
        return None

    @staticmethod
    def _model_field_info(model: type[BaseModel], field_name: str) -> Any | None:
        fields = getattr(model, "model_fields", {})
        if field_name in fields:
            return fields[field_name]
        return getattr(model, "model_computed_fields", {}).get(field_name)

    @classmethod
    def _field_column(cls, field_name: str, field_info: Any, db_columns: set[str]) -> str | None:
        for candidate in cls._field_candidates(field_name, field_info):
            if candidate in db_columns:
                return candidate
        return None

    @classmethod
    def _resolve_field_column(
        cls,
        model: type[BaseModel],
        field_name: str,
        db_columns: set[str],
    ) -> str | None:
        field_info = cls._model_field_info(model, field_name)
        if field_info is None:
            return field_name if field_name in db_columns else None
        return cls._output_column(field_name, field_info, db_columns)

    @classmethod
    def _intersect_fields(
        cls,
        table: sa.Table,
        models: type[BaseModel] | tuple[type[BaseModel], ...],
    ) -> dict[type[BaseModel], set[str]]:
        result: dict[type[BaseModel], set[str]] = {}
        db_columns = set(table.columns.keys())
        if isinstance(models, type) and issubclass(models, BaseModel):
            models = (models,)
        for model in models:
            fields: set[str] = set()
            model_fields: dict[str, Any] = dict(model.model_fields)
            model_fields.update(model.model_computed_fields.items())
            for field_name, field_info in model_fields.items():
                if cls._output_column(field_name, field_info, db_columns) is not None:
                    fields.add(field_name)
            result[model] = fields
        return result

    @classmethod
    def _init_field_maps(cls) -> None:
        for attr in ("model_create", "model_upsert", "model_update"):
            setattr(cls, attr, cls._ensure_tuple(getattr(cls, attr)))

        cls._fields_create = cls._intersect_fields(cls._table, cls.model_create or ())
        cls._fields_upsert = cls._intersect_fields(cls._table, cls.model_upsert or ())
        cls._fields_update = cls._intersect_fields(cls._table, cls.model_update or ())

        cls._validate_model_schema()

        has_model = cls.model is not None
        cls._returning_columns_cache = weakref.WeakKeyDictionary()

        cls._ops_enabled = {
            "get": has_model,
            "get_many": has_model,
            "create": has_model and bool(cls._fields_create),
            "create_many": has_model and bool(cls._fields_create),
            "upsert": has_model and bool(cls._fields_upsert),
            "upsert_many": has_model and bool(cls._fields_upsert),
            "update": has_model and bool(cls._fields_update),
            "update_many": has_model and bool(cls._fields_update),
            "delete": has_model,
        }

    @classmethod
    def _validate_model_schema(cls) -> None:
        db_columns = set(cls._table.columns.keys())
        for attr in ("model_create", "model_upsert", "model_update"):
            models: list[type[BaseModel]] = list(getattr(cls, attr) or [])
            for model in models:
                missing: list[str] = []
                misdeclared: list[str] = []
                for field_name, field_info in model.model_fields.items():
                    if field_info.is_required() and cls._field_column(field_name, field_info, db_columns) is None:
                        missing.append(field_name)
                    if cls._output_column(field_name, field_info, db_columns) is None and any(
                        c != field_name and c in db_columns for c in cls._field_candidates(field_name, field_info)
                    ):
                        misdeclared.append(field_name)
                if missing:
                    raise ValueError(
                        f"{cls.__name__}.{attr}={model.__name__}: required field(s) {sorted(missing)} "
                        f"not present in table '{cls._table.name}'. "
                        "Check that the model matches the table columns."
                    )
                if misdeclared:
                    raise ValueError(
                        f"{cls.__name__}.{attr}={model.__name__}: field(s) {sorted(misdeclared)} "
                        "map to a column only via validation_alias; declare "
                        "serialization_alias='<column>' for writing. "
                        "Validation aliases are input-only."
                    )

    @staticmethod
    def _load_strategy(value: str) -> LoadStrategy:
        load_strategies = typing.get_args(LoadStrategy)
        if value not in load_strategies:
            raise ValueError(f"invalid load strategy {value!r}, expected one of {list(load_strategies)}")
        return typing.cast(LoadStrategy, value)

    @classmethod
    def _normalize_joinedload(
        cls, joinedload: list[str] | dict[str, str | LoadStrategy] | None
    ) -> dict[str, LoadStrategy]:
        if joinedload is None:
            return {}
        if isinstance(joinedload, list):
            auto: LoadStrategy = "auto"
            return {p: auto for p in joinedload}
        if isinstance(joinedload, dict):
            return {k: cls._load_strategy(v) for k, v in joinedload.items()}
        raise TypeError(f"joinedload must be list, dict, or None, got {type(joinedload).__name__}")

    @staticmethod
    def _extract_join_parts(prop: Any) -> tuple[tuple[tuple[Column[Any], Column[Any]], ...], tuple[Any, ...]]:
        pj = prop.primaryjoin
        eq_pairs: list[tuple[Column[Any], Column[Any]]] = []
        extra: list[Any] = []

        def _handle(clause: Any) -> None:
            if (
                isinstance(clause, BinaryExpression)
                and clause.operator.__name__ == "eq"
                and isinstance(clause.left, Column)
                and isinstance(clause.right, Column)
            ):
                eq_pairs.append((clause.left, clause.right))
            else:
                extra.append(clause)

        if isinstance(pj, BinaryExpression):
            _handle(pj)
        elif isinstance(pj, BooleanClauseList):
            for c in pj.clauses:
                _handle(c)
        else:
            extra.append(pj)

        lrp = list(getattr(prop, "local_remote_pairs", None) or [])
        if getattr(prop, "secondary", None) is None and lrp and len(lrp) == len(eq_pairs):
            return tuple(typing.cast(tuple[Column[Any], Column[Any]], p) for p in lrp), tuple(extra)

        return tuple(eq_pairs), tuple(extra)

    @classmethod
    def _init_relations(cls) -> None:
        cls._rel_map = {}
        cls._joinedload = cls._normalize_joinedload(cls.joinedload)
        mapper: Any = sa.inspect(cls.model_db)
        if hasattr(mapper, "relationships"):
            for name, prop in mapper.relationships.items():
                join_pairs, extra_where = cls._extract_join_parts(prop)
                local_cols = tuple(p[0] for p in join_pairs)
                remote_cols = tuple(p[1] for p in join_pairs)
                coll_type, col_key = cls._detect_collection_metadata(prop)
                cls._rel_map[name] = cls._relation_loader.build_rel_dict(
                    prop,
                    local_cols,
                    remote_cols,
                    extra_where,
                    coll_type=coll_type,
                    col_key=col_key,
                )

        for name, rel_info in cls._rel_map.items():
            if name in cls._joinedload:
                continue
            lazy = getattr(rel_info["prop"], "lazy", None)
            if lazy == "selectin":
                cls._joinedload[name] = "selectin"
            elif lazy == "joined":
                cls._joinedload[name] = "joined"

        cls._rel_tree = cls._relation_loader.parse_rel_paths(cls._joinedload)

    @staticmethod
    def _detect_collection_metadata(prop: Any) -> tuple[str, str | None]:
        cc = prop.collection_class
        if cc is set:
            return "set", None
        if cc is None or cc is list:
            return "list", None
        if not issubclass(cc, dict):
            return "list", None
        try:
            kf = cc().keyfunc
        except Exception:
            return "dict", None
        if hasattr(kf, "attr_name"):
            return "dict", kf.attr_name
        if hasattr(kf, "cols") and kf.cols and not getattr(kf, "composite", False):
            return "dict", kf.cols[0].name
        return "dict", None

    @classmethod
    def _check_op(cls, name: str) -> None:
        if not cls._ops_enabled.get(name, True):
            raise OperationDisabledError(f"operation '{name}' is disabled for {cls.__name__}")

    @classmethod
    def _check_model_type[I: BaseModel](cls, item: I, attr: str) -> None:
        types = getattr(cls, attr)
        if not types:
            raise TypeError(f"{attr} is not defined, operation disabled")
        if not isinstance(item, types):
            raise TypeError(f"incorrect input type {item.__class__}, expect one of {types}")

    @staticmethod
    def _check_homogeneous[I: BaseModel](items: list[I]) -> None:
        if len(items) <= 1:
            return
        first = items[0].__class__
        for item in items[1:]:
            if item.__class__ is not first:
                raise TypeError("mix of different models not supported")

    @staticmethod
    def _check_unique_keys(key_values: list[Any]) -> None:
        if len(set(key_values)) != len(key_values):
            raise ValueError("duplicate keys in update_many")

    @classmethod
    def _chunk_rows(cls, num_cols: int) -> int:
        return max(1, cls._max_batch_params // num_cols)

    @classmethod
    def _batch_size(cls, num_cols: int) -> int:
        return max(1, min(cls._max_batch_rows, cls._chunk_rows(num_cols)))

    @classmethod
    def _update_batch_size(cls, num_cols: int) -> int:
        return max(1, min(cls._max_update_rows, cls._chunk_rows(num_cols)))

    @classmethod
    def _chunk_items(cls, items: Any, fields: dict[Any, Any] | None = None) -> list[list[Any]]:
        if not items:
            return []
        if isinstance(items[0], dict):
            num_cols = max(len(d) for d in items)
        else:
            fields = fields if fields is not None else cls._fields_create
            num_cols = len(fields.get(type(items[0]), {})) or 1
        chunk_size = cls._batch_size(num_cols)
        return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]

    # ========================================================================
    # SQL construction
    # ========================================================================

    @staticmethod
    def _batch_key_param(row: int, key: int) -> str:
        return f"_bmk_{key}_{row}"

    @staticmethod
    def _batch_val_param(col: str, row: int) -> str:
        return f"_bm_{col}_{row}"

    @staticmethod
    def _batch_key_arr_param(key: int) -> str:
        return f"_bka_{key}"

    @staticmethod
    def _batch_val_arr_param(col: str) -> str:
        return f"_bva_{col}"

    @staticmethod
    def _batch_set_arr_param(col: str) -> str:
        return f"_bna_{col}"

    @staticmethod
    def _batch_set_flag_col(col: str) -> str:
        return f"{col}__set"

    @staticmethod
    def _append_where(conditions: list[Any], where: Any) -> None:
        if where is not None:
            if isinstance(where, list):
                conditions.extend(where)
            else:
                conditions.append(where)

    @staticmethod
    def _with_returning(stmt: Any, returning: Sequence[Column[Any]] | None) -> Any:
        if not returning:
            return stmt
        return stmt.returning(*returning)

    @staticmethod
    def _insert_base(table: Any, values_list: list[dict[str, Any]], raise_missing_fk: bool) -> Insert:
        if not values_list:
            raise ValueError("values_list must not be empty")
        if raise_missing_fk or not table.foreign_key_constraints:
            return pg_insert(table).values(values_list[0] if len(values_list) == 1 else values_list)
        col_names = list(values_list[0].keys())
        col_set = set(col_names)
        table_cols = [table.c[c] for c in col_names]
        v = sa.values(*table_cols, name="v").data([tuple(values[c] for c in col_names) for values in values_list])
        subq = select(*[v.c[c] for c in col_names]).select_from(v)
        for i, fk in enumerate(table.foreign_key_constraints):
            child_names = [el.parent.name for el in fk.elements]
            if any(name not in col_set for name in child_names):
                continue
            referred = fk.referred_table.alias(f"__fk_{i}")
            condition = sa.and_(*(getattr(v.c, el.parent.name) == referred.c[el.column.name] for el in fk.elements))
            subq = subq.join(referred, condition)
        return pg_insert(table).from_select(table_cols, subq)

    @classmethod
    def _finalize_insert(
        cls,
        stmt: Insert,
        raise_already_exists: bool,
        conflict_target: list[Any] | None,
        returning: Sequence[Column[Any]] | None,
    ) -> Insert:
        if raise_already_exists is False:
            index_elements = cls._prepare_conflict_target(conflict_target) if conflict_target is not None else None
            stmt = stmt.on_conflict_do_nothing(index_elements=index_elements)
        return typing.cast(Insert, cls._with_returning(stmt, returning))

    @classmethod
    def _upsert_stmt[I: BaseModel](
        cls,
        items: list[I],
        conflict_target: list[Any] | None = None,
        returning: Sequence[Column[Any]] | None = None,
        where: Any = None,
    ) -> Insert:
        stmt = pg_insert(cls._table).values([cls._get_values_for_upsert(item) for item in items])
        set_ = cls._get_upsert_set(stmt.excluded, type(items[0]), conflict_target)
        if not set_:
            # No non-key columns to update. When RETURNING is requested the
            # caller still wants the row back on conflict, so use a noop
            # DO UPDATE SET pk=pk (RETURNING yields the existing row). When
            # no data is needed DO NOTHING is cheaper (no UPDATE triggers).
            index_elements = cls._resolve_conflict_index_or_pk(conflict_target)
            if returning is not None:
                noop_col = list(cls._table.primary_key.columns)[0]
                stmt = stmt.on_conflict_do_update(
                    index_elements=index_elements,
                    set_={noop_col.name: noop_col},
                )
            else:
                stmt = stmt.on_conflict_do_nothing(index_elements=index_elements)
        else:
            stmt = stmt.on_conflict_do_update(
                index_elements=cls._prepare_conflict_target(conflict_target),
                set_=set_,
                where=where,
            )
        return typing.cast(Insert, cls._with_returning(stmt, returning))

    @classmethod
    def _resolve_conflict_index_or_pk(cls, conflict_target: list[Any] | None = None) -> list[Any]:
        try:
            return typing.cast(list[Any], cls._prepare_conflict_target(conflict_target))
        except ValueError:
            return list(cls._table.primary_key.columns)

    @staticmethod
    def _union_set_columns(all_values: list[dict[str, Any]], key_names: set[str]) -> list[str]:
        return sorted(set().union(*[v.keys() for v in all_values]) - key_names)

    @classmethod
    def _batch_update_params[I: BaseModel](
        cls,
        items: list[I],
        str_keys: tuple[str, ...],
        set_columns: list[str],
        all_values: list[dict[str, Any]] | None = None,
    ) -> tuple[dict[str, Any], bool]:
        key_arrays: list[list[Any]] = [[] for _ in str_keys]
        val_arrays: dict[str, list[Any]] = {col: [] for col in set_columns}
        present: dict[str, list[bool]] = {col: [] for col in set_columns}
        has_expr = False
        for i, item in enumerate(items):
            item_vals = all_values[i] if all_values else None
            for j, k in enumerate(str_keys):
                key_arrays[j].append(getattr(item, k))
            for col in set_columns:
                if item_vals is not None and col not in item_vals:
                    val_arrays[col].append(None)
                    present[col].append(False)
                    continue
                v = getattr(item, col) if item_vals is None else item_vals[col]
                if isinstance(v, ClauseElement):
                    has_expr = True
                    continue
                val_arrays[col].append(v)
                present[col].append(True)
        if has_expr:
            return {}, True
        params: dict[str, Any] = {}
        for j in range(len(str_keys)):
            params[cls._batch_key_arr_param(j)] = key_arrays[j]
        for col in set_columns:
            params[cls._batch_val_arr_param(col)] = val_arrays[col]
            if not all(present[col]):
                params[cls._batch_set_arr_param(col)] = present[col]
        return params, False

    @classmethod
    def _finalize_batch_update(
        cls,
        table: Any,
        values: dict[str, Any],
        conditions: list[Any],
        returning: Sequence[Column[Any]] | None,
        where: Any,
    ) -> Update:
        stmt = update(table).values(**values)
        cls._append_where(conditions, where)
        stmt = stmt.where(sa.and_(*conditions))
        return typing.cast(Update, cls._with_returning(stmt, returning))

    @classmethod
    def _order_by_to_column_element(cls, order_by: list[OrderBy], c: Any = None) -> list[ColumnElement[Any]]:
        c = c or cls._table.c
        result = []
        for ob in order_by:
            by = ob.by
            if isinstance(by, str):
                if not hasattr(c, by):
                    raise ValueError(f"invalid order by {by}")
                by = getattr(c, by)
            expr = sa.collate(by, ob.collate) if ob.collate else by
            result.append(getattr(sa, ob.order)(expr))
        return result

    @staticmethod
    def _keyset_col_name(by: Any) -> str | None:
        if isinstance(by, str):
            return by
        if isinstance(by, Column):
            return by.name
        return getattr(by, "name", None) or getattr(by, "key", None)

    # ========================================================================
    # Connection
    # ========================================================================

    @classmethod
    @asynccontextmanager
    async def get_conn(cls) -> AsyncGenerator[AsyncConnection]:
        async with get_conn(engine_name=cls.engine_name) as conn:
            try:
                yield conn
            except IntegrityError as e:
                orig = e.orig
                unique_error = orig if isinstance(orig, UniqueViolationError) else getattr(orig, "__cause__", None)
                is_unique = isinstance(unique_error, UniqueViolationError) or (
                    getattr(orig, "sqlstate", None) == "23505"
                )
                if is_unique:
                    constraint_name = getattr(unique_error, "constraint_name", None)
                    raise AlreadyExistsError(
                        f"record already exists in {cls.__name__}",
                        constraint_name=constraint_name,
                        _original=e,
                    ) from None
                raise

    # ========================================================================
    # Utilities
    # ========================================================================

    @classmethod
    def _resolve_key(cls, key: Key = None) -> tuple[str | ColumnElement[Any], ...]:
        if key is None:
            if cls._resolved_key is not None:
                return cls._resolved_key
            key = cls.key

        if key is None:
            pk = cls._table.primary_key
            if not pk:
                raise ValueError("key is None, set cls.key explicitly or define a primary key")
            pk_names = tuple(c.name for c in pk)
            if cls.model_update:
                db_columns = set(cls._table.columns.keys())
                for pk_name in pk_names:
                    pk_in_fields = False
                    for model, fields in cls._fields_update.items():
                        if any(cls._resolve_field_column(model, f, db_columns) == pk_name for f in fields):
                            pk_in_fields = True
                            break
                    if not pk_in_fields:
                        raise TypeError(f"primary key '{pk_name}' must be included in model_update")
            return pk_names

        if isinstance(key, str):
            if key not in cls._table.c:
                raise ValueError(f"invalid key column {key}")
            return (key,)

        if isinstance(key, Column):
            return (key.name,)

        if isinstance(key, QueryableAttribute):
            return (key.key,)

        if isinstance(key, ColumnElement):
            return (key,)

        if isinstance(key, tuple):
            if not key:
                raise ValueError("key tuple must not be empty")
            result: list[str | ColumnElement[Any]] = []
            for k in key:
                if isinstance(k, Column):
                    result.append(k.name)
                elif isinstance(k, QueryableAttribute):
                    result.append(k.key)
                elif isinstance(k, str):
                    if k not in cls._table.c:
                        raise ValueError(f"invalid key column {k}")
                    result.append(k)
                elif isinstance(k, ColumnElement):
                    result.append(k)
                else:
                    raise TypeError(f"unexpected key element type {type(k).__name__}")
            return tuple(result)

        raise TypeError(f"unexpected key type {type(key).__name__}")

    @classmethod
    def _key_sql(cls, k: str | ColumnElement[Any]) -> ColumnElement[Any]:
        if isinstance(k, str):
            return typing.cast(ColumnElement[Any], getattr(cls._table.c, k))
        return k

    @staticmethod
    def _key_name(k: str | ColumnElement[Any] | QueryableAttribute[Any]) -> str:
        if isinstance(k, str):
            return k
        if isinstance(k, Column):
            return k.name
        if isinstance(k, QueryableAttribute):
            return k.key
        name = getattr(k, "key", None) or getattr(k, "name", None)
        if name is None:
            raise TypeError(f"expression key {k} has no .key or .name, use .label('field_name')")
        return typing.cast(str, name)

    @classmethod
    def _resolve_where_columns(cls, keys: tuple[str | ColumnElement[Any], ...]) -> list[Any]:
        resolved = []
        for k in keys:
            if isinstance(k, str):
                resolved.append(cls._key_sql(k))
            else:
                resolved.append(k)
        return resolved

    @classmethod
    def _make_where_conditions(
        cls,
        keys: tuple[str | ColumnElement[Any], ...],
        key_value: Any,
        op: Literal["eq", "ne"] = "eq",
    ) -> list[Any]:
        op_ = getattr(operator, op)
        resolved_keys = cls._resolve_where_columns(keys)

        if len(resolved_keys) == 1:
            return [op_(resolved_keys[0], key_value)]

        if isinstance(key_value, dict):
            missing = [k for k, rk in zip(keys, resolved_keys, strict=True) if cls._key_name(k) not in key_value]
            if missing:
                raise TypeError(
                    f"composite key requires values for all columns, missing {[cls._key_name(k) for k in missing]}",
                )
            return [op_(rk, key_value[cls._key_name(k)]) for k, rk in zip(keys, resolved_keys, strict=True)]

        if isinstance(key_value, tuple | list):
            if len(key_value) != len(resolved_keys):
                raise TypeError(
                    f"composite key requires {len(resolved_keys)} values, got {len(key_value)}",
                )
            return [op_(rk, v) for rk, v in zip(resolved_keys, key_value, strict=True)]

        raise TypeError(
            f"composite key requires a dict or a tuple of {len(resolved_keys)} values, got {type(key_value).__name__}",
        )

    @classmethod
    def _dict_key_value(cls, key_value: dict[str, Any], k: str | ColumnElement[Any]) -> Any:
        try:
            name = cls._key_name(k)
        except TypeError:
            return "?"
        return key_value.get(name, "?")

    @classmethod
    def _key_display_name(cls, k: str | ColumnElement[Any]) -> str:
        try:
            name = cls._key_name(k)
            if isinstance(k, str | Column | QueryableAttribute):
                return f"{cls.__name__}.{name}"
            return f"{cls.__name__}.{name} (expression)"
        except TypeError:
            return f"<{type(k).__name__}>"

    @classmethod
    def _format_key(cls, keys: tuple[str | ColumnElement[Any], ...], key_value: Any) -> str:
        if len(keys) == 1:
            return f"{cls._key_display_name(keys[0])} '{key_value}'"
        display_names = [cls._key_display_name(k) for k in keys]
        if isinstance(key_value, dict):
            vals = tuple(cls._dict_key_value(key_value, k) for k in keys)
        elif isinstance(key_value, tuple | list):
            vals = tuple(key_value)
        else:
            vals = (key_value,)
        return f"{display_names} '{vals}'"

    @classmethod
    def _prepare_conflict_target(cls, conflict_target: list[Any] | None = None) -> Any:
        if conflict_target is None:
            if cls._resolved_conflict_target is not None:
                return list(cls._resolved_conflict_target)
            conflict_target = cls.conflict_target
        if conflict_target is None:
            raise ValueError("conflict_target is None")
        table = cls._table
        return [getattr(table.c, e) if isinstance(e, str) else e for e in conflict_target]

    @classmethod
    def _resolve_output_model[O: BaseModel](cls, model: type[O] | None = None) -> type[O]:
        return typing.cast(type[O], model or cls.model)

    @classmethod
    async def _execute_single[O: BaseModel](
        cls,
        op_name: str,
        build_stmt: Callable[[Sequence[Column[Any]] | None], Any],
        model: type[O] | None = None,
        *,
        raise_not_found: bool | None = None,
        not_found_msg: str | None = None,
        exclude: list[str] | None = None,
        enrich: Callable[[Any], Coroutine[Any, Any, dict[str, Any] | None]] | None = None,
    ) -> O | None:
        cls._check_op(op_name)
        output_model = cls._resolve_output_model(model)
        ret_cols = cls._returning_columns(output_model)
        async with cls.get_conn() as conn:
            res = await conn.execute(build_stmt(ret_cols))
            row = res.one_or_none()
        if row is None:
            if raise_not_found:
                raise NotFoundError(not_found_msg or f"{op_name}() did not return a row for {cls.__name__}")
            return None
        joined = await enrich(row) if enrich is not None else None
        return cls.from_db(
            row,
            model=output_model,
            data=cls.from_db_data(row, joinedload=joined),
            exclude=exclude,
        )

    @classmethod
    async def _execute_no_returning(
        cls,
        build_stmt: Callable[[], Any],
        raise_not_found: bool | None,
        not_found_msg: str | None,
    ) -> None:
        async with cls.get_conn() as conn:
            res = await conn.execute(build_stmt())
            rowcount = res.rowcount
        if raise_not_found and rowcount == 0 and not_found_msg is not None:
            raise NotFoundError(not_found_msg)

    @classmethod
    async def _execute_many_chunked[I: BaseModel](
        cls,
        chunks: list[list[I]],
        make_stmt: Callable[[list[I]], Any],
        collect: bool,
    ) -> list[Any]:
        results: list[Any] = []
        async with transaction(engine_name=cls.engine_name):
            if collect:
                for chunk in chunks:
                    async with cls.get_conn() as conn:
                        res = await conn.execute(make_stmt(chunk))
                        results.extend(res.all())
            else:
                for chunk in chunks:
                    async with cls.get_conn() as conn:
                        await conn.execute(make_stmt(chunk))
        return results

    @classmethod
    def _require_lock_in_transaction(cls, lock: LockMode | None, op_name: str) -> None:
        if lock is not None and not is_in_transaction(engine_name=cls.engine_name):
            raise RuntimeError(f"{op_name}(lock=...) requires transaction() or isolated_transaction()")

    @classmethod
    def _rows_to_models[O: BaseModel](
        cls,
        rows: Sequence[Any],
        output_model: type[O],
        *,
        exclude: list[str] | None = None,
    ) -> list[O]:
        from_db_data = cls.from_db_data
        from_db = cls.from_db
        return [from_db(row, model=output_model, data=from_db_data(row), exclude=exclude) for row in rows]

    @classmethod
    def _uniform_update_values(
        cls,
        set_columns: list[str],
        all_values: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        if not set_columns or not all_values:
            return None
        first = all_values[0]
        uniform: dict[str, Any] = {}
        for col in set_columns:
            try:
                val = first[col]
            except KeyError:
                return None
            if isinstance(val, ClauseElement):
                return None
            uniform[col] = val
        for vals in all_values[1:]:
            for col in set_columns:
                try:
                    val = vals[col]
                except KeyError:
                    return None
                if isinstance(val, ClauseElement) or val != uniform[col]:
                    return None
        return uniform

    @classmethod
    async def _execute_uniform_update_many(
        cls,
        str_keys: tuple[str, ...],
        key_values: list[Any],
        set_values: dict[str, Any],
        chunk_rows: int,
        returning: Sequence[Column[Any]] | None,
        where: Any,
    ) -> tuple[list[Any] | None, int]:
        table = cls._table
        key_cols = [table.c[k] for k in str_keys]
        single_key = len(key_cols) == 1
        key_col = key_cols[0] if single_key else None

        async with transaction(engine_name=cls.engine_name):
            if returning is not None:
                results: list[Any] = []
                for start in range(0, len(key_values), chunk_rows):
                    chunk_keys = key_values[start : start + chunk_rows]
                    params = None
                    if single_key:
                        key_cond = key_col == sa.any_(sa.bindparam("_um_keys"))
                        params = {"_um_keys": chunk_keys}
                    else:
                        key_cond = sa.tuple_(*key_cols).in_(chunk_keys)
                    if where is None:
                        stmt = update(table).values(**set_values).where(key_cond)
                    else:
                        stmt = update(table).values(**set_values).where(sa.and_(key_cond, where))
                    stmt = typing.cast(Update, cls._with_returning(stmt, returning))
                    async with cls.get_conn() as conn:
                        res = await conn.execute(stmt, params) if params is not None else await conn.execute(stmt)
                        results.extend(res.all())
                return results, 0
            rowcount_total = 0
            for start in range(0, len(key_values), chunk_rows):
                chunk_keys = key_values[start : start + chunk_rows]
                params = None
                if single_key:
                    key_cond = key_col == sa.any_(sa.bindparam("_um_keys"))
                    params = {"_um_keys": chunk_keys}
                else:
                    key_cond = sa.tuple_(*key_cols).in_(chunk_keys)
                if where is None:
                    stmt = update(table).values(**set_values).where(key_cond)
                else:
                    stmt = update(table).values(**set_values).where(sa.and_(key_cond, where))
                async with cls.get_conn() as conn:
                    res = await conn.execute(stmt, params) if params is not None else await conn.execute(stmt)
                    rowcount_total += res.rowcount
            return None, rowcount_total

    @classmethod
    async def _execute_update_chunks[I: BaseModel](
        cls,
        kind: Literal["single", "composite"],
        keys: tuple[str, ...],
        items: list[I],
        all_values: list[dict[str, Any]],
        set_columns: list[str],
        chunk_rows: int,
        returning: Sequence[Column[Any]] | None,
        where: Any,
        make_expr_stmt: Callable[[list[I], list[dict[str, Any]], Sequence[Column[Any]] | None], Any],
    ) -> tuple[list[Any] | None, int]:
        async with transaction(engine_name=cls.engine_name):
            if returning is not None:
                results: list[Any] = []
                for start in range(0, len(items), chunk_rows):
                    chunk = items[start : start + chunk_rows]
                    chunk_values = all_values[start : start + chunk_rows]
                    stmt, params = cls._fetch_batch_chunk(
                        kind, keys, chunk, chunk_values, set_columns, returning, where, make_expr_stmt
                    )
                    async with cls.get_conn() as conn:
                        res = await conn.execute(stmt, params)
                        results.extend(res.all())
                return results, 0
            rowcount_total = 0
            for start in range(0, len(items), chunk_rows):
                chunk = items[start : start + chunk_rows]
                chunk_values = all_values[start : start + chunk_rows]
                stmt, params = cls._fetch_batch_chunk(
                    kind, keys, chunk, chunk_values, set_columns, None, where, make_expr_stmt
                )
                async with cls.get_conn() as conn:
                    res = await conn.execute(stmt, params)
                    rowcount_total += res.rowcount
            return None, rowcount_total

    @classmethod
    def _get_order_by(
        cls,
        order_by: (
            OrderBy
            | ColumnElement[Any]
            | list[OrderBy]
            | list[OrderBy | ColumnElement[Any]]
            | Callable[..., Any]
            | None
        ) = None,
    ) -> list[OrderBy]:
        if order_by is None:
            order_by = cls.order_by
        if callable(order_by):
            order_by = order_by(cls._table.c)
        match order_by:
            case None:
                return []
            case OrderBy():
                return [order_by]
            case list():
                result = []
                for x in order_by:
                    match x:
                        case OrderBy():
                            result.append(x)
                        case ColumnElement():
                            result.append(OrderBy(by=x, order="asc"))
                        case _:
                            raise TypeError(
                                f"order_by item must be an OrderBy or ColumnElement, got {type(x).__name__}"
                            )
                return result
            case ColumnElement():
                return [OrderBy(by=order_by, order="asc")]
            case _:
                raise TypeError(f"order_by must be an OrderBy or ColumnElement, got {type(order_by).__name__}")

    @classmethod
    def _resolve_order_by(
        cls,
        order_by: list[OrderBy],
        c: Any = None,
    ) -> list[tuple[ColumnElement[Any], OrderBy]]:
        return list(zip(cls._order_by_to_column_element(order_by, c=c), order_by, strict=False))

    @classmethod
    def _returning_columns(cls, output_model: type[BaseModel] | None) -> tuple[Column[Any], ...]:
        if output_model is None or isinstance(output_model, ModelAdapter):
            return tuple(cls._table.columns)
        cache = cls._returning_columns_cache
        if output_model not in cache:
            table = cls._table
            db_columns = set(table.columns.keys())
            model_keys = output_model.model_fields.keys() | output_model.model_computed_fields.keys()
            cols = [table.columns[c.name] for c in table.columns if c.name in model_keys]
            model_fields: dict[str, Any] = dict(output_model.model_fields)
            model_fields.update(output_model.model_computed_fields.items())
            for field_name, field_info in model_fields.items():
                column = cls._field_column(field_name, field_info, db_columns)
                if column is not None and table.columns[column] not in cols:
                    cols.append(table.columns[column])
            cache[output_model] = tuple(cols) if cols else tuple(table.columns)
        return cache[output_model]

    # ========================================================================
    # Hooks
    # ========================================================================

    @classmethod
    def from_db_data(cls, row: Any, joinedload: dict[str, Any] | None = None) -> dict[str, Any] | None:
        return joinedload

    @classmethod
    def from_db_prepare(
        cls,
        row: Any,
        data: dict[str, Any] | None = None,
        exclude: list[Any] | None = None,
        suffix: str | None = None,
    ) -> dict[str, Any]:
        exclude_set = set(exclude) if exclude else None
        if suffix:
            result = {
                k[: -len(suffix)]: v
                for k, v in row._mapping.items()
                if (exclude_set is None or k not in exclude_set) and k.endswith(suffix) and not k.startswith("__")
            }
        else:
            result = {
                k: v
                for k, v in row._mapping.items()
                if (exclude_set is None or k not in exclude_set) and not k.startswith("__")
            }
        if data:
            result.update(data)
        return result

    @overload
    @classmethod
    def from_db(
        cls,
        row: Any,
        data: dict[str, Any] | None = None,
        exclude: list[Any] | None = None,
        suffix: str | None = None,
        model: None = None,
    ) -> Out: ...

    @overload
    @classmethod
    def from_db[O: BaseModel](
        cls,
        row: Any,
        data: dict[str, Any] | None = None,
        exclude: list[Any] | None = None,
        suffix: str | None = None,
        model: type[O] = ...,
    ) -> O: ...

    @classmethod
    def from_db[O: BaseModel](
        cls,
        row: Any,
        data: dict[str, Any] | None = None,
        exclude: list[Any] | None = None,
        suffix: str | None = None,
        model: type[O] | None = None,
    ) -> O | None:
        output_model = cls._resolve_output_model(model)
        exclude_clean = exclude if exclude else None
        if exclude_clean is None and suffix is None and not data:
            return output_model.model_validate(row._mapping, extra="ignore")
        obj = cls.from_db_prepare(row, data=data, exclude=exclude_clean, suffix=suffix)
        return output_model.model_validate(obj, extra="ignore")

    # ========================================================================
    # Field extraction
    # ========================================================================

    @staticmethod
    def _resolve_fields(fields: dict[type[BaseModel], set[str]], model_cls: type[BaseModel]) -> set[str]:
        cached = fields.get(model_cls)
        if cached is not None:
            return cached
        for klass in model_cls.__mro__[: model_cls.__mro__.index(BaseModel)]:
            if klass in fields:
                return fields[klass]
        raise KeyError(model_cls)

    @classmethod
    def _get_values_for_create[I: BaseModel](cls, item: I) -> dict[str, Any]:
        return item.model_dump(
            include=cls._resolve_fields(cls._fields_create, item.__class__),
            by_alias=True,
            context={"schema": "crud_create"},
        )

    @classmethod
    def _get_values_for_upsert[I: BaseModel](cls, item: I) -> dict[str, Any]:
        if cls.model_create and isinstance(item, cls.model_create):
            return item.model_dump(
                include=cls._resolve_fields(cls._fields_create, item.__class__),
                by_alias=True,
                context={"schema": "crud_create"},
            )
        return item.model_dump(
            include=cls._resolve_fields(cls._fields_upsert, item.__class__),
            by_alias=True,
            context={"schema": "crud_upsert"},
        )

    @classmethod
    def _upsert_set_columns[I: BaseModel](
        cls,
        model_cls: type[I],
        conflict_target: list[Any] | None = None,
    ) -> list[str]:
        try:
            fields = cls._resolve_fields(cls._fields_create, model_cls)
        except KeyError:
            fields = cls._resolve_fields(cls._fields_upsert, model_cls)
        db_columns = set(cls._table.columns.keys())
        key_names = {c.name for c in cls._table.primary_key.columns}
        try:
            resolved_index = cls._prepare_conflict_target(conflict_target)
        except ValueError:
            resolved_index = []
        for e in resolved_index:
            name = getattr(e, "name", None)
            if name is not None:
                key_names.add(name)
        update_columns: list[str] = []
        for f in fields:
            column = cls._resolve_field_column(model_cls, f, db_columns)
            if column is not None and column not in key_names and column not in update_columns:
                update_columns.append(column)
        return update_columns

    @classmethod
    def _get_upsert_set[I: BaseModel](
        cls,
        excluded: Any,
        model_cls: type[I],
        conflict_target: list[Any] | None = None,
    ) -> dict[str, Any]:
        update_columns = cls._upsert_set_columns(model_cls, conflict_target)
        return {c: getattr(excluded, c) for c in update_columns}

    @classmethod
    def _get_values_for_update[I: BaseModel](cls, item: I) -> dict[str, Any]:
        return item.model_dump(
            include=cls._resolve_fields(cls._fields_update, item.__class__),
            exclude_unset=True,
            by_alias=True,
            context={"schema": "crud_update"},
        )

    # ========================================================================
    # Create
    # ========================================================================

    @classmethod
    def _make_create_stmt[I: BaseModel](
        cls,
        item: I,
        raise_already_exists: bool = True,
        raise_missing_fk: bool = True,
        conflict_target: list[Any] | None = None,
        returning: Sequence[Column[Any]] | None = None,
    ) -> Insert:
        values = cls._get_values_for_create(item)
        stmt = cls._insert_base(cls._table, [values], raise_missing_fk)
        return cls._finalize_insert(stmt, raise_already_exists, conflict_target, returning)

    @overload
    @classmethod
    async def create[I: BaseModel](
        cls,
        item: I,
        *,
        raise_already_exists: bool = True,
        raise_missing_fk: bool = True,
        model: type[BaseModel] | None = None,
        conflict_target: list[Any] | None = None,
        returning: Literal[False] = False,
    ) -> None: ...

    @overload
    @classmethod
    async def create[I: BaseModel, O: BaseModel](
        cls,
        item: I,
        *,
        raise_already_exists: bool = True,
        raise_missing_fk: bool = True,
        model: type[O],
        conflict_target: list[Any] | None = None,
        returning: Literal[True],
    ) -> O: ...

    @overload
    @classmethod
    async def create[I: BaseModel](
        cls,
        item: I,
        *,
        raise_already_exists: bool = True,
        raise_missing_fk: bool = True,
        model: None = None,
        conflict_target: list[Any] | None = None,
        returning: Literal[True],
    ) -> Out: ...

    @overload
    @classmethod
    async def create[I: BaseModel, O: BaseModel](
        cls,
        item: I,
        *,
        raise_already_exists: bool = True,
        raise_missing_fk: bool = True,
        model: type[O],
        conflict_target: list[Any] | None = None,
        returning: bool | None = None,
    ) -> O | None: ...

    @overload
    @classmethod
    async def create[I: BaseModel](
        cls,
        item: I,
        *,
        raise_already_exists: bool = True,
        raise_missing_fk: bool = True,
        model: None = None,
        conflict_target: list[Any] | None = None,
        returning: bool | None = None,
    ) -> Out | None: ...

    @overload
    @classmethod
    async def create[I: BaseModel, O: BaseModel](
        cls,
        item: I,
        *,
        raise_already_exists: bool = True,
        raise_missing_fk: bool = True,
        model: type[O] | None = None,
        conflict_target: list[Any] | None = None,
        returning: bool | None = None,
    ) -> O | None: ...

    @classmethod
    async def create[I: BaseModel](
        cls,
        item: I,
        *,
        raise_already_exists: bool = True,
        raise_missing_fk: bool = True,
        model: type[BaseModel] | None = None,
        conflict_target: list[Any] | None = None,
        returning: bool | None = None,
    ) -> Any:
        cls._check_op("create")
        cls._check_model_type(item, "model_create")
        if not returning:
            await cls._execute_no_returning(
                lambda: cls._make_create_stmt(
                    item,
                    raise_already_exists=raise_already_exists,
                    raise_missing_fk=raise_missing_fk,
                    conflict_target=conflict_target,
                    returning=None,
                ),
                None,
                None,
            )
            return None
        return await cls._execute_single(
            "create",
            lambda ret_cols: cls._make_create_stmt(
                item,
                raise_already_exists=raise_already_exists,
                raise_missing_fk=raise_missing_fk,
                conflict_target=conflict_target,
                returning=ret_cols,
            ),
            model,
        )

    @classmethod
    def _make_create_many_stmt[I: BaseModel](
        cls,
        items: list[I],
        raise_already_exists: bool = True,
        raise_missing_fk: bool = True,
        conflict_target: list[Any] | None = None,
        returning: Sequence[Column[Any]] | None = None,
    ) -> Insert:
        values_list = [cls._get_values_for_create(item) for item in items]
        stmt = cls._insert_base(cls._table, values_list, raise_missing_fk)
        return cls._finalize_insert(stmt, raise_already_exists, conflict_target, returning)

    @overload
    @classmethod
    async def create_many[I: BaseModel](
        cls,
        items: list[I],
        *,
        raise_already_exists: bool = True,
        raise_missing_fk: bool = True,
        conflict_target: list[Any] | None = None,
        model: type[BaseModel] | None = None,
        returning: Literal[False] = False,
    ) -> None: ...

    @overload
    @classmethod
    async def create_many[I: BaseModel, O: BaseModel](
        cls,
        items: list[I],
        *,
        raise_already_exists: bool = True,
        raise_missing_fk: bool = True,
        conflict_target: list[Any] | None = None,
        model: type[O],
        returning: Literal[True],
    ) -> list[O]: ...

    @overload
    @classmethod
    async def create_many[I: BaseModel](
        cls,
        items: list[I],
        *,
        raise_already_exists: bool = True,
        raise_missing_fk: bool = True,
        conflict_target: list[Any] | None = None,
        model: None = None,
        returning: Literal[True],
    ) -> list[Out]: ...

    @overload
    @classmethod
    async def create_many[I: BaseModel, O: BaseModel](
        cls,
        items: list[I],
        *,
        raise_already_exists: bool = True,
        raise_missing_fk: bool = True,
        conflict_target: list[Any] | None = None,
        model: type[O],
        returning: bool | None = None,
    ) -> list[O] | None: ...

    @overload
    @classmethod
    async def create_many[I: BaseModel](
        cls,
        items: list[I],
        *,
        raise_already_exists: bool = True,
        raise_missing_fk: bool = True,
        conflict_target: list[Any] | None = None,
        model: None = None,
        returning: bool | None = None,
    ) -> list[Out] | None: ...

    @overload
    @classmethod
    async def create_many[I: BaseModel, O: BaseModel](
        cls,
        items: list[I],
        *,
        raise_already_exists: bool = True,
        raise_missing_fk: bool = True,
        conflict_target: list[Any] | None = None,
        model: type[O] | None = None,
        returning: bool | None = None,
    ) -> list[O] | None: ...

    @classmethod
    async def create_many[I: BaseModel, O: BaseModel](
        cls,
        items: list[I],
        *,
        raise_already_exists: bool = True,
        raise_missing_fk: bool = True,
        conflict_target: list[Any] | None = None,
        model: type[O] | None = None,
        returning: bool | None = None,
    ) -> list[O] | None:
        cls._check_op("create_many")
        if not items:
            return []
        cls._check_homogeneous(items)
        cls._check_model_type(items[0], "model_create")

        chunks = cls._chunk_items(items)
        if not returning:
            await cls._execute_many_chunked(
                chunks,
                lambda chunk: cls._make_create_many_stmt(
                    chunk,
                    raise_already_exists=raise_already_exists,
                    raise_missing_fk=raise_missing_fk,
                    conflict_target=conflict_target,
                    returning=None,
                ),
                collect=False,
            )
            return None

        output_model = cls._resolve_output_model(model)
        ret_cols = cls._returning_columns(output_model)
        results = await cls._execute_many_chunked(
            chunks,
            lambda chunk: cls._make_create_many_stmt(
                chunk,
                raise_already_exists=raise_already_exists,
                raise_missing_fk=raise_missing_fk,
                conflict_target=conflict_target,
                returning=ret_cols,
            ),
            collect=True,
        )
        return cls._rows_to_models(results, output_model)

    # ========================================================================
    # COPY (bulk load)
    # ========================================================================

    @classmethod
    async def _copy_records(
        cls,
        adapter_conn: Any,
        driver_conn: Any,
        rows: list[list[Any]],
        column_names: list[str],
    ) -> None:
        if driver_conn is None:
            raise RuntimeError("asyncpg driver connection is not available")
        async with adapter_conn._execute_mutex:
            try:
                await driver_conn.copy_records_to_table(
                    cls._table.name,
                    records=rows,
                    columns=column_names,
                    schema_name=cls._table.schema,
                )
            except Exception as e:
                with suppress(Exception):
                    await driver_conn.reset()
                if isinstance(e, UniqueViolationError):
                    raise AlreadyExistsError(
                        f"record already exists in {cls.__name__}",
                        constraint_name=getattr(e, "constraint_name", None),
                        _original=e,
                    ) from None
                raise

    @classmethod
    async def copy_records[I: BaseModel](
        cls,
        records: list[I],
        *,
        columns: list[str] | None = None,
        chunk_size: int | None = None,
        isolated: bool | None = None,
    ) -> None:
        if not records:
            return

        model_cls = records[0].__class__
        context = {"schema": "crud_create"}
        first_vals: dict[str, Any] | None = None
        create_fields: set[str] | None = None

        if columns is not None:
            column_names = list(columns)
        else:
            create_fields = cls._resolve_fields(cls._fields_create, model_cls)
            first_vals = records[0].model_dump(include=create_fields, by_alias=True, context=context)
            column_names = [c.name for c in cls._table.columns if c.name in first_vals]

        if not column_names:
            raise ValueError(f"{cls.__name__}: no columns to copy")
        if chunk_size is not None and chunk_size < 1:
            raise ValueError(f"{cls.__name__}: chunk_size must be >= 1, got {chunk_size}")

        if chunk_size is None:
            chunk_size = cls._chunk_rows(len(column_names))

        single = len(records) <= chunk_size
        chunks = (records,) if single else (records[i : i + chunk_size] for i in range(0, len(records), chunk_size))

        async with isolated_transaction(engine_name=cls.engine_name) if isolated else cls.get_conn() as conn:
            adapter_conn, driver_conn = await conn.run_sync(lambda c: (c.connection, c.connection.driver_connection))
            for chunk_start, chunk in enumerate(chunks):
                rows = []
                for idx, item in enumerate(chunk):
                    if first_vals is not None and chunk_start == 0 and idx == 0:
                        vals = first_vals
                    elif create_fields is not None:
                        vals = item.model_dump(include=create_fields, by_alias=True, context=context)
                    else:
                        vals = item.model_dump(
                            include=set(item.__class__.model_fields),
                            by_alias=True,
                            context=context,
                        )
                    rows.append([vals[c] for c in column_names])
                await cls._copy_records(adapter_conn, driver_conn, rows, column_names)

    @classmethod
    async def copy_records_fast(
        cls,
        records: list[dict[str, Any]],
        isolated: bool | None = None,
    ) -> None:
        if not records:
            return

        columns = [c.name for c in cls._table.columns if c.name in records[0]]

        if not columns:
            raise ValueError(f"{cls.__name__}: no columns to copy")

        if len(columns) == 1:
            key = columns[0]
            rows = [[item[key]] for item in records]
        else:
            getters = operator.itemgetter(*columns)
            rows = [list(getters(item)) for item in records]

        async with isolated_transaction(engine_name=cls.engine_name) if isolated else cls.get_conn() as conn:
            adapter_conn, driver_conn = await conn.run_sync(lambda c: (c.connection, c.connection.driver_connection))
            await cls._copy_records(adapter_conn, driver_conn, rows, columns)

    # ========================================================================
    # Upsert
    # ========================================================================

    @classmethod
    def _make_upsert_stmt[I: BaseModel](
        cls,
        item: I,
        conflict_target: list[Any] | None = None,
        returning: Sequence[Column[Any]] | None = None,
        where: Any = None,
    ) -> Insert:
        return cls._upsert_stmt([item], conflict_target, returning, where)

    @overload
    @classmethod
    async def upsert[I: BaseModel, O: BaseModel](
        cls,
        item: I,
        *,
        conflict_target: list[Any] | None = None,
        where: Any = None,
        model: type[O],
        returning: Literal[True],
    ) -> O: ...

    @overload
    @classmethod
    async def upsert[I: BaseModel](
        cls,
        item: I,
        *,
        conflict_target: list[Any] | None = None,
        where: Any = None,
        model: None = None,
        returning: Literal[True],
    ) -> Out: ...

    @overload
    @classmethod
    async def upsert[I: BaseModel, O: BaseModel](
        cls,
        item: I,
        *,
        conflict_target: list[Any] | None = None,
        where: Any = None,
        model: type[O] | None = None,
        returning: Literal[False] = False,
    ) -> None: ...

    @overload
    @classmethod
    async def upsert[I: BaseModel, O: BaseModel](
        cls,
        item: I,
        *,
        conflict_target: list[Any] | None = None,
        where: Any = None,
        model: type[O],
        returning: bool | None = None,
    ) -> O | None: ...

    @overload
    @classmethod
    async def upsert[I: BaseModel](
        cls,
        item: I,
        *,
        conflict_target: list[Any] | None = None,
        where: Any = None,
        model: None = None,
        returning: bool | None = None,
    ) -> Out | None: ...

    @overload
    @classmethod
    async def upsert[I: BaseModel, O: BaseModel](
        cls,
        item: I,
        *,
        conflict_target: list[Any] | None = None,
        where: Any = None,
        model: type[O] | None = None,
        returning: bool | None = None,
    ) -> O | None: ...

    @classmethod
    async def upsert[I: BaseModel, O: BaseModel](
        cls,
        item: I,
        *,
        conflict_target: list[Any] | None = None,
        where: Any = None,
        model: type[O] | None = None,
        returning: bool | None = None,
    ) -> O | None:
        cls._check_op("upsert")
        cls._check_model_type(item, "model_upsert")
        if not returning:
            await cls._execute_no_returning(
                lambda: cls._make_upsert_stmt(item, conflict_target=conflict_target, returning=None, where=where),
                None,
                None,
            )
            return None

        return await cls._execute_single(
            "upsert",
            lambda ret_cols: cls._make_upsert_stmt(
                item, conflict_target=conflict_target, returning=ret_cols, where=where
            ),
            model,
            raise_not_found=where is None,
        )

    @classmethod
    def _make_upsert_many_stmt[I: BaseModel](
        cls,
        items: list[I],
        conflict_target: list[Any] | None = None,
        returning: Sequence[Column[Any]] | None = None,
        where: Any = None,
    ) -> Insert:
        return cls._upsert_stmt(items, conflict_target, returning, where)

    @overload
    @classmethod
    async def upsert_many[I: BaseModel, O: BaseModel](
        cls,
        items: list[I],
        *,
        conflict_target: list[Any] | None = None,
        where: Any = None,
        model: type[O] | None = None,
        returning: Literal[False] = False,
    ) -> None: ...

    @overload
    @classmethod
    async def upsert_many[I: BaseModel, O: BaseModel](
        cls,
        items: list[I],
        *,
        conflict_target: list[Any] | None = None,
        where: Any = None,
        model: type[O],
        returning: Literal[True],
    ) -> list[O]: ...

    @overload
    @classmethod
    async def upsert_many[I: BaseModel](
        cls,
        items: list[I],
        *,
        conflict_target: list[Any] | None = None,
        where: Any = None,
        model: None = None,
        returning: Literal[True],
    ) -> list[Out]: ...

    @overload
    @classmethod
    async def upsert_many[I: BaseModel, O: BaseModel](
        cls,
        items: list[I],
        *,
        conflict_target: list[Any] | None = None,
        where: Any = None,
        model: type[O],
        returning: bool | None = None,
    ) -> list[O] | None: ...

    @overload
    @classmethod
    async def upsert_many[I: BaseModel](
        cls,
        items: list[I],
        *,
        conflict_target: list[Any] | None = None,
        where: Any = None,
        model: None = None,
        returning: bool | None = None,
    ) -> list[Out] | None: ...

    @overload
    @classmethod
    async def upsert_many[I: BaseModel, O: BaseModel](
        cls,
        items: list[I],
        *,
        conflict_target: list[Any] | None = None,
        where: Any = None,
        model: type[O] | None = None,
        returning: bool | None = None,
    ) -> list[O] | None: ...

    @classmethod
    async def upsert_many[I: BaseModel, O: BaseModel](
        cls,
        items: list[I],
        *,
        conflict_target: list[Any] | None = None,
        where: Any = None,
        model: type[O] | None = None,
        returning: bool | None = None,
    ) -> list[O] | None:
        cls._check_op("upsert_many")
        if not items:
            return []
        cls._check_homogeneous(items)
        cls._check_model_type(items[0], "model_upsert")

        chunks = cls._chunk_items(items, cls._fields_upsert)
        if not returning:
            await cls._execute_many_chunked(
                chunks,
                lambda chunk: cls._make_upsert_many_stmt(
                    chunk,
                    conflict_target=conflict_target,
                    returning=None,
                    where=where,
                ),
                collect=False,
            )
            return None

        output_model = cls._resolve_output_model(model)
        ret_cols = cls._returning_columns(output_model)
        results = await cls._execute_many_chunked(
            chunks,
            lambda chunk: cls._make_upsert_many_stmt(
                chunk,
                conflict_target=conflict_target,
                returning=ret_cols,
                where=where,
            ),
            collect=True,
        )
        return cls._rows_to_models(results, output_model)

    # ========================================================================
    # Update
    # ========================================================================

    @classmethod
    def _make_update_stmt[I: BaseModel](
        cls,
        item: I,
        keys: tuple[str | ColumnElement[Any], ...],
        returning: Sequence[Column[Any]] | None = None,
        where: Any = None,
    ) -> Update:
        for k in keys:
            if not isinstance(k, str):
                raise TypeError(
                    f"update() is not supported for expression-based key '{k}', use a simple column key",
                )
        str_keys: tuple[str, ...] = typing.cast("tuple[str, ...]", keys)
        values = cls._get_values_for_update(item)
        missing = [k for k in str_keys if k not in values]
        if missing:
            raise ValueError(f"invalid update key, missing columns {missing}")
        table = cls._table
        conditions = [getattr(table.c, k) == values[k] for k in str_keys]
        cls._append_where(conditions, where)
        stmt = update(cls._table).values(values).where(sa.and_(*conditions))
        if returning:
            stmt = stmt.returning(*returning)
        return stmt

    @overload
    @classmethod
    async def update[I: BaseModel, O: BaseModel](
        cls,
        item: I,
        *,
        key: Key = None,
        model: type[O] | None = None,
        raise_not_found: Literal[False] = False,
        returning: Literal[False] = False,
        where: Any = None,
    ) -> None: ...

    @overload
    @classmethod
    async def update[I: BaseModel, O: BaseModel](
        cls,
        item: I,
        *,
        key: Key = None,
        model: type[O],
        raise_not_found: bool | None = None,
        returning: Literal[True],
        where: Any = None,
    ) -> O: ...

    @overload
    @classmethod
    async def update[I: BaseModel](
        cls,
        item: I,
        *,
        key: Key = None,
        model: None = None,
        raise_not_found: bool | None = None,
        returning: Literal[True],
        where: Any = None,
    ) -> Out: ...

    @overload
    @classmethod
    async def update[I: BaseModel, O: BaseModel](
        cls,
        item: I,
        *,
        key: Key = None,
        model: type[O],
        raise_not_found: bool | None = None,
        returning: bool | None = None,
        where: Any = None,
    ) -> O | None: ...

    @overload
    @classmethod
    async def update[I: BaseModel](
        cls,
        item: I,
        *,
        key: Key = None,
        model: None = None,
        raise_not_found: bool | None = None,
        returning: bool | None = None,
        where: Any = None,
    ) -> Out | None: ...

    @overload
    @classmethod
    async def update[I: BaseModel, O: BaseModel](
        cls,
        item: I,
        *,
        key: Key = None,
        model: type[O] | None = None,
        raise_not_found: bool | None = None,
        returning: bool | None = None,
        where: Any = None,
    ) -> O | None: ...

    @classmethod
    async def update[I: BaseModel, O: BaseModel](
        cls,
        item: I,
        *,
        key: Key = None,
        model: type[O] | None = None,
        raise_not_found: bool | None = None,
        returning: bool | None = None,
        where: Any = None,
    ) -> O | None:
        cls._check_op("update")
        cls._check_model_type(item, "model_update")
        keys = cls._resolve_key(key)
        key_values = {cls._key_name(k): getattr(item, cls._key_name(k)) for k in keys}
        if not returning:
            await cls._execute_no_returning(
                lambda: cls._make_update_stmt(item, keys, returning=None, where=where),
                raise_not_found,
                f"item with {cls._format_key(keys, key_values)} not found" if where is None else None,
            )
            return None

        return await cls._execute_single(
            "update",
            lambda ret_cols: cls._make_update_stmt(item, keys, returning=ret_cols, where=where),
            model,
            raise_not_found=bool(raise_not_found and where is None),
            not_found_msg=f"item with {cls._format_key(keys, key_values)} not found",
        )

    @classmethod
    def _per_item_set_columns(
        cls,
        set_columns: list[str],
        all_values: list[dict[str, Any]],
    ) -> tuple[tuple[str, ...], ...]:
        col_set = set(set_columns)
        if all(col_set.issubset(v) for v in all_values):
            return ()
        return tuple(tuple(sorted(col_set.intersection(v))) for v in all_values)

    @classmethod
    def _make_batch_update_relation_stmt(
        cls,
        str_keys: tuple[str, ...],
        set_columns: list[str],
        per_item_set_columns: tuple[tuple[str, ...], ...] | None = None,
        returning: Sequence[Column[Any]] | None = None,
        where: Any = None,
    ) -> Update:
        table = cls._table
        key_attrs = [table.c[k] for k in str_keys]
        dense = {
            col: per_item_set_columns is None or all(col in row for row in per_item_set_columns) for col in set_columns
        }
        reserved = {key_attr.name for key_attr in key_attrs} | set(set_columns)
        names: list[str] = []
        exprs: list[Any] = []
        flag_cols: dict[str, str] = {}
        for j, key_attr in enumerate(key_attrs):
            names.append(key_attr.name)
            exprs.append(sa.bindparam(cls._batch_key_arr_param(j), type_=sa.ARRAY(key_attr.type)))
        for col in set_columns:
            names.append(col)
            exprs.append(sa.bindparam(cls._batch_val_arr_param(col), type_=sa.ARRAY(table.c[col].type)))
            if not dense[col]:
                flag = cls._batch_set_flag_col(col)
                while flag in reserved:  # keep the presence column distinct from every real name
                    flag = f"_{flag}"
                reserved.add(flag)
                flag_cols[col] = flag
                names.append(flag)
                exprs.append(sa.bindparam(cls._batch_set_arr_param(col), type_=sa.ARRAY(sa.Boolean)))
        relation = sa.func.unnest(*exprs).table_valued(*names).render_derived()
        values = {
            col: (
                relation.c[col]
                if dense[col]
                else sa.case((relation.c[flag_cols[col]], relation.c[col]), else_=table.c[col])
            )
            for col in set_columns
        }
        conditions = [table.c[k] == relation.c[table.c[k].name] for k in str_keys]
        stmt = update(table).values(**values)
        cls._append_where(conditions, where)
        stmt = stmt.where(sa.and_(*conditions))
        return typing.cast(Update, cls._with_returning(stmt, returning))

    @classmethod
    def _make_batch_update_stmt[I: BaseModel](
        cls,
        items: list[I],
        key_name: str,
        set_columns: list[str],
        returning: Sequence[Column[Any]] | None = None,
        *,
        all_values: list[dict[str, Any]] | None = None,
        where: Any = None,
    ) -> Update:
        if not isinstance(key_name, str):
            raise TypeError(f"update_many() is not supported for expression-based key '{key_name}'")
        table = cls._table
        key_attr = getattr(table.c, key_name)
        key_binds = []
        whens_by_col: dict[str, dict[Any, tuple[int, Any]]] = {}
        for i, item in enumerate(items):
            kv = getattr(item, key_name)
            key_binds.append(sa.bindparam(cls._batch_key_param(i, 0), kv, type_=key_attr.type))
            item_vals = all_values[i] if all_values else None
            for col in set_columns:
                if item_vals is not None and col not in item_vals:
                    continue
                val = getattr(item, col) if item_vals is None else item_vals[col]
                whens_by_col.setdefault(col, {})[kv] = (i, val)

        values = {}
        for col, whens in whens_by_col.items():
            col_type = getattr(table.c, col).type
            pairs = []
            for i, val in whens.values():
                cond = key_attr == key_binds[i]
                if isinstance(val, ClauseElement):
                    v = val
                else:
                    v = sa.bindparam(cls._batch_val_param(col, i), val, type_=col_type)
                pairs.append((cond, v))
            values[col] = sa.case(*pairs, else_=getattr(table.c, col))

        conditions = [key_attr.in_(key_binds)]
        stmt = update(cls._table).values(**values)
        cls._append_where(conditions, where)
        stmt = stmt.where(sa.and_(*conditions))
        return typing.cast(Update, cls._with_returning(stmt, returning))

    @classmethod
    def _make_template_cache(cls) -> Callable[[tuple[Any, ...]], Any]:

        @functools.lru_cache(maxsize=_BATCH_UPDATE_STMT_CACHE_CAP)
        def _cached(cache_key: tuple[Any, ...]) -> Any:
            _kind, keys, _n, cols, per_item, ret_names = cache_key
            returning = tuple(cls._table.c[c] for c in ret_names) if ret_names else None
            return cls._make_batch_update_relation_stmt(
                keys,
                list(cols),
                per_item if per_item else None,
                returning=returning,
            )

        return _cached

    @classmethod
    def _batch_update_cached[I: BaseModel](
        cls,
        kind: str,
        keys: tuple[str, ...],
        items: list[I],
        set_columns: list[str],
        returning: Sequence[Column[Any]] | None,
        all_values: list[dict[str, Any]],
        where: Any,
        build: Callable[[], Any],
    ) -> tuple[Any, dict[str, Any] | None]:
        params, has_expr = cls._batch_update_params(items, keys, set_columns, all_values)
        if has_expr:
            return build(), None
        per_item_set_columns = cls._per_item_set_columns(set_columns, all_values)
        if where is not None:
            stmt = cls._make_batch_update_relation_stmt(
                keys, set_columns, per_item_set_columns, returning=returning, where=where
            )
            return stmt, params
        cols_key = tuple(sorted(set_columns))
        ret_names = tuple(c.name for c in returning) if returning else None
        cache_key = (kind, keys, len(items), cols_key, per_item_set_columns, ret_names)
        return cls._build_cached(cache_key), params

    @classmethod
    def _fetch_batch_chunk[I: BaseModel](
        cls,
        kind: Literal["single", "composite"],
        keys: tuple[str, ...],
        chunk: list[I],
        chunk_values: list[dict[str, Any]],
        set_columns: list[str],
        returning: Sequence[Column[Any]] | None,
        where: Any,
        make_expr_stmt: Callable[[list[I], list[dict[str, Any]], Sequence[Column[Any]] | None], Any],
    ) -> tuple[Any, dict[str, Any] | None]:
        def build(
            _chunk: list[I] = chunk,
            _chunk_values: list[dict[str, Any]] = chunk_values,
        ) -> Any:
            return make_expr_stmt(_chunk, _chunk_values, returning)

        return cls._batch_update_cached(kind, keys, chunk, set_columns, returning, chunk_values, where, build)

    @overload
    @classmethod
    async def update_many[I: BaseModel, O: BaseModel](
        cls,
        items: list[I],
        *,
        key: Key = None,
        model: type[O] | None = None,
        raise_not_found: Literal[False] = False,
        returning: Literal[False] = False,
        where: Any = None,
    ) -> None: ...

    @overload
    @classmethod
    async def update_many[I: BaseModel, O: BaseModel](
        cls,
        items: list[I],
        *,
        key: Key = None,
        model: type[O],
        raise_not_found: bool | None = None,
        returning: Literal[True],
        where: Any = None,
    ) -> list[O]: ...

    @overload
    @classmethod
    async def update_many[I: BaseModel](
        cls,
        items: list[I],
        *,
        key: Key = None,
        model: None = None,
        raise_not_found: bool | None = None,
        returning: Literal[True],
        where: Any = None,
    ) -> list[Out]: ...

    @overload
    @classmethod
    async def update_many[I: BaseModel, O: BaseModel](
        cls,
        items: list[I],
        *,
        key: Key = None,
        model: type[O],
        raise_not_found: bool | None = None,
        returning: bool | None = None,
        where: Any = None,
    ) -> list[O] | None: ...

    @overload
    @classmethod
    async def update_many[I: BaseModel](
        cls,
        items: list[I],
        *,
        key: Key = None,
        model: None = None,
        raise_not_found: bool | None = None,
        returning: bool | None = None,
        where: Any = None,
    ) -> list[Out] | None: ...

    @overload
    @classmethod
    async def update_many[I: BaseModel, O: BaseModel](
        cls,
        items: list[I],
        *,
        key: Key = None,
        model: type[O] | None = None,
        raise_not_found: bool | None = None,
        returning: bool | None = None,
        where: Any = None,
    ) -> list[O] | None: ...

    @classmethod
    async def update_many[I: BaseModel, O: BaseModel](
        cls,
        items: list[I],
        *,
        key: Key = None,
        model: type[O] | None = None,
        raise_not_found: bool | None = None,
        returning: bool | None = None,
        where: Any = None,
    ) -> list[O] | None:
        cls._check_op("update_many")
        if not items:
            return []
        cls._check_homogeneous(items)
        cls._check_model_type(items[0], "model_update")
        keys = cls._resolve_key(key)

        if len(keys) > 1:
            return await cls._update_many_composite(items, keys, model, raise_not_found, returning, where=where)

        key_name = keys[0]
        if not isinstance(key_name, str):
            raise TypeError(f"update_many() is not supported for expression-based key '{key_name}'")

        update_fields = cls._resolve_fields(cls._fields_update, items[0].__class__)
        include = update_fields
        ctx = {"schema": "crud_update"}
        key_values: list[Any] = []
        all_values: list[dict[str, Any]] = []
        seen_keys: set[Any] = set()
        set_col_set: set[str] = set()
        first_set_vals: dict[str, Any] | None = None
        uniform = True
        for item in items:
            kv = getattr(item, key_name)
            if kv in seen_keys:
                raise ValueError("duplicate keys in update_many")
            seen_keys.add(kv)
            key_values.append(kv)
            vals = item.model_dump(include=include, exclude_unset=True, by_alias=True, context=ctx)
            all_values.append(vals)
            for col, val in vals.items():
                if col == key_name:
                    continue
                set_col_set.add(col)
                if not uniform:
                    continue
                if isinstance(val, ClauseElement):
                    uniform = False
                    continue
                if first_set_vals is None:
                    first_set_vals = {col: val}
                elif col not in first_set_vals or first_set_vals[col] != val:
                    uniform = False

        set_columns = sorted(set_col_set)
        if not set_columns:
            return []

        chunk_rows = cls._update_batch_size(len(set_columns) + 1)
        uniform_values = None
        if (
            uniform
            and first_set_vals is not None
            and set(first_set_vals) == set(set_columns)
            and len(first_set_vals) == len(set_columns)
            and not any(col not in vals for vals in all_values for col in set_columns)
        ):
            uniform_values = first_set_vals

        if returning:
            output_model = cls._resolve_output_model(model)
            ret_cols = cls._returning_columns(output_model)
            key_col = cls._table.c[key_name]
            ret_names = {c.name for c in ret_cols}
            internal_returning = list(ret_cols) + ([key_col] if key_col.name not in ret_names else [])
            if uniform_values is not None:
                rows, _ = await cls._execute_uniform_update_many(
                    (key_name,),
                    key_values,
                    uniform_values,
                    chunk_rows,
                    internal_returning,
                    where,
                )
            else:
                rows, _ = await cls._execute_update_chunks(
                    "single",
                    (key_name,),
                    items,
                    all_values,
                    set_columns,
                    chunk_rows,
                    internal_returning,
                    where,
                    lambda c, v, ret: cls._make_batch_update_stmt(
                        c,
                        key_name,
                        set_columns,
                        returning=ret,
                        all_values=v,
                        where=where,
                    ),
                )
            by_key: dict[Any, Any] = {row._mapping[key_name]: row for row in (rows or [])}
            if raise_not_found and where is None and len(by_key) != len(items):
                raise NotFoundError("not all items found during batch update")
            return cls._rows_to_models(
                [by_key[kv] for kv in key_values if kv in by_key],
                output_model,
            )

        if uniform_values is not None:
            _, rowcount_total = await cls._execute_uniform_update_many(
                (key_name,),
                key_values,
                uniform_values,
                chunk_rows,
                None,
                where,
            )
        else:
            _, rowcount_total = await cls._execute_update_chunks(
                "single",
                (key_name,),
                items,
                all_values,
                set_columns,
                chunk_rows,
                None,
                where,
                lambda c, v, ret: cls._make_batch_update_stmt(
                    c,
                    key_name,
                    set_columns,
                    returning=ret,
                    all_values=v,
                    where=where,
                ),
            )
        if raise_not_found and where is None and rowcount_total != len(items):
            raise NotFoundError("not all items found during batch update")
        return None

    @classmethod
    def _make_batch_update_composite_stmt[I: BaseModel](
        cls,
        items: list[I],
        str_keys: tuple[str, ...],
        set_columns: list[str],
        returning: Sequence[Column[Any]] | None = None,
        *,
        all_values: list[dict[str, Any]] | None = None,
        where: Any = None,
    ) -> Update:
        table = cls._table
        key_attrs = [table.c[k] for k in str_keys]
        whens_by_col: dict[str, list[tuple[tuple[Any, ...], Any]]] = {}
        key_binds_by_row: list[tuple[Any, ...]] = []
        for i, item in enumerate(items):
            item_vals = all_values[i] if all_values else None
            key_binds = tuple(
                sa.bindparam(cls._batch_key_param(i, j), getattr(item, k), type_=key_attr.type)
                for j, (k, key_attr) in enumerate(zip(str_keys, key_attrs, strict=True))
            )
            key_binds_by_row.append(key_binds)
            for col in set_columns:
                if item_vals is not None and col not in item_vals:
                    continue
                val = getattr(item, col) if item_vals is None else item_vals[col]
                if isinstance(val, ClauseElement):
                    pass
                else:
                    val = sa.bindparam(cls._batch_val_param(col, i), val, type_=table.c[col].type)
                whens_by_col.setdefault(col, []).append((key_binds, val))

        values = {}
        for col, pairs in whens_by_col.items():
            col_attr = table.c[col]
            values[col] = sa.case(
                *((sa.tuple_(*key_attrs) == sa.tuple_(*key_binds), v) for key_binds, v in pairs),
                else_=col_attr,
            )

        row_in = sa.tuple_(*key_attrs).in_([sa.tuple_(*key_binds) for key_binds in key_binds_by_row])
        return cls._finalize_batch_update(table, values, [row_in], returning, where)

    @classmethod
    async def _update_many_composite[I: BaseModel, O: BaseModel](
        cls,
        items: list[I],
        keys: tuple[str | ColumnElement[Any], ...],
        model: type[O] | None = None,
        raise_not_found: bool | None = None,
        returning: bool | None = None,
        where: Any = None,
    ) -> list[O] | None:
        for k in keys:
            if not isinstance(k, str):
                raise TypeError(f"update_many() is not supported for expression-based key '{k}'")
        str_keys: tuple[str, ...] = typing.cast("tuple[str, ...]", keys)
        key_tuples = [tuple(getattr(item, k) for k in str_keys) for item in items]
        cls._check_unique_keys(key_tuples)
        all_values = [cls._get_values_for_update(item) for item in items]
        set_columns = cls._union_set_columns(all_values, set(str_keys))
        if not set_columns:
            return []

        chunk_rows = cls._update_batch_size(len(set_columns) + len(str_keys))
        uniform_values = cls._uniform_update_values(set_columns, all_values)

        if returning:
            output_model = cls._resolve_output_model(model)
            ret_cols = cls._returning_columns(output_model)
            key_cols = [cls._table.c[k] for k in str_keys]
            ret_names = {c.name for c in ret_cols}
            internal_returning = list(ret_cols) + [c for c in key_cols if c.name not in ret_names]
            if uniform_values is not None:
                rows, _ = await cls._execute_uniform_update_many(
                    str_keys,
                    key_tuples,
                    uniform_values,
                    chunk_rows,
                    internal_returning,
                    where,
                )
            else:
                rows, _ = await cls._execute_update_chunks(
                    "composite",
                    str_keys,
                    items,
                    all_values,
                    set_columns,
                    chunk_rows,
                    internal_returning,
                    where,
                    lambda c, v, ret: cls._make_batch_update_composite_stmt(
                        c,
                        str_keys,
                        set_columns,
                        returning=ret,
                        all_values=v,
                        where=where,
                    ),
                )
            by_key: dict[tuple[Any, ...], Any] = {
                tuple(row._mapping[k] for k in str_keys): row for row in (rows or [])
            }
            if raise_not_found and where is None:
                missing = [kt for kt in key_tuples if kt not in by_key]
                if missing:
                    key_vals = dict(zip(str_keys, missing[0], strict=True))
                    raise NotFoundError(
                        f"item with {cls._format_key(str_keys, key_vals)} not found",
                    )
            return cls._rows_to_models(
                [by_key[kt] for kt in key_tuples if kt in by_key],
                output_model,
            )

        if uniform_values is not None:
            _, rowcount_total = await cls._execute_uniform_update_many(
                str_keys,
                key_tuples,
                uniform_values,
                chunk_rows,
                None,
                where,
            )
        else:
            _, rowcount_total = await cls._execute_update_chunks(
                "composite",
                str_keys,
                items,
                all_values,
                set_columns,
                chunk_rows,
                None,
                where,
                lambda c, v, ret: cls._make_batch_update_composite_stmt(
                    c,
                    str_keys,
                    set_columns,
                    returning=ret,
                    all_values=v,
                    where=where,
                ),
            )
        if raise_not_found and where is None and rowcount_total != len(items):
            raise NotFoundError(
                "not all items found during batch update",
            )
        return None

    # ========================================================================
    # Get
    # ========================================================================

    @classmethod
    def _apply_lock(cls, stmt: Any, lock: LockMode) -> Any:
        if lock == "update":
            return stmt.with_for_update(of=cls._table)
        if lock == "nowait":
            return stmt.with_for_update(of=cls._table, nowait=True)
        if lock == "skip_locked":
            return stmt.with_for_update(of=cls._table, skip_locked=True)
        raise ValueError(f"unknown lock mode {lock!r}, expected one of 'update', 'nowait', 'skip_locked'")

    @classmethod
    def _selectin_local_columns(
        cls,
        base_columns: Sequence[Column[Any]],
        rel_list: list[_RelInfo],
    ) -> list[Column[Any]]:
        present = {c.name for c in base_columns}
        extra: list[Column[Any]] = []
        for rel in rel_list:
            for name in rel.local_names:
                if name and name not in present and name in cls._table.c:
                    present.add(name)
                    extra.append(cls._table.c[name])
        return extra

    @classmethod
    def _prepare_eager(
        cls,
        stmt: Any,
        base_cols: Sequence[Column[Any]],
        joined_rels: list[_RelInfo],
        eager_rels: list[_RelInfo],
    ) -> Any:
        extra_columns: list[Any] = cls._selectin_local_columns(base_cols, eager_rels)
        for rel in joined_rels:
            cls._relation_loader.add_joined_columns(extra_columns, rel)
        if extra_columns:
            stmt = stmt.add_columns(*extra_columns)
        for rel in joined_rels:
            stmt = cls._relation_loader.apply_joins(stmt, rel)
        return stmt

    @classmethod
    def _make_get_stmt(
        cls,
        keys: tuple[str | ColumnElement[Any], ...],
        key_value: Any,
        model: type[BaseModel] | None = None,
        **kwds: Any,
    ) -> Select[Any]:
        conditions = cls._make_where_conditions(keys, key_value, op="eq")
        output_model = cls._resolve_output_model(model)
        cols = cls._returning_columns(output_model)
        stmt = select(*cols).where(*conditions)
        lock = kwds.pop("lock", None)
        if lock is not None:
            stmt = cls._apply_lock(stmt, lock)
        return stmt

    @classmethod
    async def _exists_unlocked(cls, keys: tuple[str | ColumnElement[Any], ...], key_value: Any) -> bool:
        conditions = cls._make_where_conditions(keys, key_value, op="eq")
        stmt = select(sa.literal(1)).select_from(cls._table).where(sa.and_(*conditions))
        async with cls.get_conn() as conn:
            res = await conn.execute(stmt)
            return res.one_or_none() is not None

    @overload
    @classmethod
    async def get[O: BaseModel](
        cls,
        key_value: Any,
        *,
        key: Key = None,
        joinedload: list[str] | dict[str, str | LoadStrategy] | None = None,
        model: type[O],
        exclude_fields: list[str] | None = None,
        raise_not_found: Literal[True],
        lock: LockMode | None = None,
        **kwds: Any,
    ) -> O: ...

    @overload
    @classmethod
    async def get(
        cls,
        key_value: Any,
        *,
        key: Key = None,
        joinedload: list[str] | dict[str, str | LoadStrategy] | None = None,
        model: None = None,
        exclude_fields: list[str] | None = None,
        raise_not_found: Literal[True],
        lock: LockMode | None = None,
        **kwds: Any,
    ) -> Out: ...

    @overload
    @classmethod
    async def get[O: BaseModel](
        cls,
        key_value: Any,
        *,
        key: Key = None,
        joinedload: list[str] | dict[str, str | LoadStrategy] | None = None,
        model: type[O],
        exclude_fields: list[str] | None = None,
        raise_not_found: bool | None = None,
        lock: LockMode | None = None,
        **kwds: Any,
    ) -> O | None: ...

    @overload
    @classmethod
    async def get(
        cls,
        key_value: Any,
        *,
        key: Key = None,
        joinedload: list[str] | dict[str, str | LoadStrategy] | None = None,
        model: None = None,
        exclude_fields: list[str] | None = None,
        raise_not_found: bool | None = None,
        lock: LockMode | None = None,
        **kwds: Any,
    ) -> Out | None: ...

    @overload
    @classmethod
    async def get[O: BaseModel](
        cls,
        key_value: Any,
        *,
        key: Key = None,
        joinedload: list[str] | dict[str, str | LoadStrategy] | None = None,
        model: type[O] | None = None,
        exclude_fields: list[str] | None = None,
        raise_not_found: bool | None = None,
        lock: LockMode | None = None,
        **kwds: Any,
    ) -> O | None: ...

    @classmethod
    async def get[O: BaseModel](
        cls,
        key_value: Any,
        *,
        key: Key = None,
        joinedload: list[str] | dict[str, str | LoadStrategy] | None = None,
        model: type[O] | None = None,
        exclude_fields: list[str] | None = None,
        raise_not_found: bool | None = None,
        lock: LockMode | None = None,
        **kwds: Any,
    ) -> O | None:
        cls._check_op("get")
        cls._require_lock_in_transaction(lock, "get")
        keys = cls._resolve_key(key)

        if joinedload is not None:
            rel_tree = cls._relation_loader.select_from_cache(cls._normalize_joinedload(joinedload))
        else:
            rel_tree = []

        not_found_msg = f"item with {cls._format_key(keys, key_value)} not found"

        if not rel_tree:

            def build_stmt(ret_cols: Any) -> Any:
                return cls._make_get_stmt(keys, key_value, model=model, lock=lock, **kwds)

            enrich = None
        else:
            joined_rels = [r for r in rel_tree if r.resolved_strategy == "joined"]
            selectin_rels = [r for r in rel_tree if r.resolved_strategy == "selectin"]

            stmt = cls._make_get_stmt(keys, key_value, model=model, lock=lock, **kwds)

            base_cols = cls._returning_columns(cls._resolve_output_model(model))
            stmt = cls._prepare_eager(stmt, base_cols, joined_rels, selectin_rels)

            async def enrich(row: Any) -> dict[str, Any] | None:
                data = cls._relation_loader.extract_joinedload_data(row, joined_rels)
                for rel in selectin_rels:
                    data[rel.name] = await cls._relation_loader.load_selectin_row(rel, row)
                return data

            def build_stmt(ret_cols: Any) -> Any:
                return stmt

        result = await cls._execute_single(
            "get",
            build_stmt,
            model,
            raise_not_found=False,
            not_found_msg=not_found_msg,
            exclude=exclude_fields,
            enrich=enrich,
        )
        if (
            result is None
            and raise_not_found
            and not (lock == "skip_locked" and await cls._exists_unlocked(keys, key_value))
        ):
            raise NotFoundError(not_found_msg)
        return result

    @classmethod
    def _make_get_many_stmt[O: BaseModel](
        cls,
        where: Any = None,
        model: type[O] | None = None,
        **kwds: Any,
    ) -> Select[Any]:
        output_model = cls._resolve_output_model(model)
        cols = cls._returning_columns(output_model)
        stmt = select(*cols)
        if where is not None:
            stmt = stmt.where(where)
        lock = kwds.pop("lock", None)
        if lock is not None:
            stmt = cls._apply_lock(stmt, lock)
        return stmt

    @classmethod
    async def _select_total(
        cls,
        where: Any = None,
        joined_rels: list[_RelInfo] | None = None,
        **kwds: Any,
    ) -> int:
        base = cls._make_get_many_stmt(where=where, **kwds)
        for rel in joined_rels or []:
            base = cls._relation_loader.apply_joins(base, rel)
        stmt = select(func.count().label("value")).select_from(base.subquery())
        async with cls.get_conn() as conn:
            res = await conn.execute(stmt)
            row = res.one()
        return typing.cast(int, row.value)

    @classmethod
    def _apply_keyset_cursor(
        cls,
        stmt: Any,
        cursor: dict[str, Any],
        order_by: Any,
        table: Any = None,
    ) -> Any:
        if not cursor:
            return stmt
        table = cls._table if table is None else table
        required = [cls._keyset_col_name(ob.by) for __, ob in order_by]
        conditions: list[Any] = []
        eq_chain: list[Any] = []
        for col_name, (__, ob) in zip(required, order_by, strict=True):
            if col_name is None:
                raise ValueError(
                    f"Column {ob.by!r} is a complex expression; use .label('name') for keyset cursor pagination"
                )
            if col_name not in cursor:
                raise KeyError(
                    f"Cursor must include column {col_name!r} for keyset pagination, "
                    f"order_by requires {required}, cursor has {sorted(cursor)}",
                )
            try:
                col = table.c[col_name]
            except KeyError:
                raise KeyError(
                    f"order_by column {col_name!r} not in table '{table.name}', available: {sorted(table.c.keys())}",
                ) from None
            col_cmp = sa.collate(col, ob.collate) if ob.collate else col
            is_desc = ob.order == "desc"
            cursor_value = cursor[col_name]
            if cursor_value is None:
                after: Any = col_cmp.is_not(None) if is_desc else sa.false()
                equal: Any = col_cmp.is_(None)
            elif is_desc:
                after = col_cmp < cursor_value
                equal = col_cmp == cursor_value
            else:
                after = sa.or_(col_cmp > cursor_value, col_cmp.is_(None))
                equal = col_cmp == cursor_value
            conditions.append(sa.and_(*eq_chain, after))
            eq_chain.append(equal)
        if conditions:
            stmt = stmt.where(sa.or_(*conditions))
        return stmt

    @classmethod
    def _apply_keyset_to_stmt(
        cls,
        base: Any,
        cursor: dict[str, Any],
        resolved_order_by: Any,
    ) -> Any:
        base_cte = base.cte(cls._table.name)
        total_subq = select(func.count()).select_from(base_cte).scalar_subquery().label("_total")
        data_stmt = select(base_cte, total_subq).select_from(base_cte)
        return cls._apply_keyset_cursor(data_stmt, cursor, resolved_order_by, table=base_cte)

    @overload
    @classmethod
    async def get_many(
        cls,
        page: int | None = None,
        page_size: int | None = None,
        order_by: (
            OrderBy
            | list[OrderBy]
            | list[OrderBy | ColumnElement[Any]]
            | ColumnElement[Any]
            | Callable[..., Any]
            | None
        ) = None,
        where: Any = None,
        cursor: dict[str, Any] | None = None,
        joinedload: list[str] | dict[str, str | LoadStrategy] | None = None,
        model: None = None,
        exclude_fields: list[str] | None = None,
        lock: LockMode | None = None,
        **kwds: Any,
    ) -> tuple[int, list[Out]]: ...

    @overload
    @classmethod
    async def get_many[O: BaseModel](
        cls,
        page: int | None = None,
        page_size: int | None = None,
        order_by: (
            OrderBy
            | list[OrderBy]
            | list[OrderBy | ColumnElement[Any]]
            | ColumnElement[Any]
            | Callable[..., Any]
            | None
        ) = None,
        where: Any = None,
        cursor: dict[str, Any] | None = None,
        joinedload: list[str] | dict[str, str | LoadStrategy] | None = None,
        model: type[O] = ...,
        exclude_fields: list[str] | None = None,
        lock: LockMode | None = None,
        **kwds: Any,
    ) -> tuple[int, list[O]]: ...

    @overload
    @classmethod
    async def get_many[O: BaseModel](
        cls,
        page: int | None = None,
        page_size: int | None = None,
        order_by: (
            OrderBy
            | list[OrderBy]
            | list[OrderBy | ColumnElement[Any]]
            | ColumnElement[Any]
            | Callable[..., Any]
            | None
        ) = None,
        where: Any = None,
        cursor: dict[str, Any] | None = None,
        joinedload: list[str] | dict[str, str | LoadStrategy] | None = None,
        model: type[O] | None = None,
        exclude_fields: list[str] | None = None,
        lock: LockMode | None = None,
        **kwds: Any,
    ) -> tuple[int, list[O]]: ...

    @classmethod
    async def get_many[O: BaseModel](
        cls,
        page: int | None = None,
        page_size: int | None = None,
        order_by: (
            OrderBy
            | list[OrderBy]
            | list[OrderBy | ColumnElement[Any]]
            | ColumnElement[Any]
            | Callable[..., Any]
            | None
        ) = None,
        where: Any = None,
        cursor: dict[str, Any] | None = None,
        joinedload: list[str] | dict[str, str | LoadStrategy] | None = None,
        model: type[O] | None = None,
        exclude_fields: list[str] | None = None,
        lock: LockMode | None = None,
        **kwds: Any,
    ) -> tuple[int, list[O]]:
        cls._check_op("get_many")
        cls._require_lock_in_transaction(lock, "get_many")
        if page is not None and page < 1:
            raise ValueError("page must be >= 1")
        if cursor is not None and page is not None:
            raise ValueError("cursor and page are mutually exclusive, use page_size with cursor")
        output_model = cls._resolve_output_model(model)
        from_db_data = cls.from_db_data

        order_by_specs = cls._get_order_by(order_by)
        if order_by_specs:
            base_stmt = cls._make_get_many_stmt(where=where, model=model, **kwds)
            cols_map = {
                name: col
                for col in base_stmt.exported_columns
                for name in ((getattr(col, "name", None) or getattr(col, "key", None)),)
                if name
            }
            resolved_order_by = cls._resolve_order_by(order_by_specs, c=_OrderByColNamespace(cols_map, cls._table.c))
        else:
            base_stmt = None
            resolved_order_by = []

        if cursor is not None and not resolved_order_by:
            raise ValueError("cursor requires order_by")

        if joinedload is not None:
            rel_tree = cls._relation_loader.select_from_cache(cls._normalize_joinedload(joinedload))
        else:
            rel_tree = []

        joined_rels = [r for r in rel_tree if r.resolved_strategy == "joined"]
        selectin_rels = [r for r in rel_tree if r.resolved_strategy == "selectin"]

        base_cols = cls._returning_columns(output_model)
        eager_rels = list(selectin_rels)

        if cursor is not None:
            base = base_stmt if base_stmt is not None else cls._make_get_many_stmt(
                where=where, model=model, lock=lock, **kwds
            )
            if base_stmt is not None and lock is not None:
                base = cls._apply_lock(base, lock)
            base = cls._prepare_eager(base, base_cols, joined_rels, eager_rels)
            data_stmt = cls._apply_keyset_to_stmt(base, cursor, resolved_order_by)
        else:
            data_stmt = base_stmt if base_stmt is not None else cls._make_get_many_stmt(
                where=where, model=model, **kwds
            )
            if lock is None:
                data_stmt = data_stmt.add_columns(func.count().over().label("_total"))
            data_stmt = cls._prepare_eager(data_stmt, base_cols, joined_rels, eager_rels)
            if page_size:
                page = page or 1
                data_stmt = data_stmt.offset((page - 1) * page_size)

        if resolved_order_by:
            data_stmt = data_stmt.order_by(*[e[0] for e in resolved_order_by])
        if page_size:
            data_stmt = data_stmt.limit(page_size)
        if cursor is None and lock is not None:
            data_stmt = cls._apply_lock(data_stmt, lock)

        async with cls.get_conn() as conn:
            res = await conn.execute(data_stmt)
            rows = res.all()

        if rows and (lock is None or cursor is not None):
            total = rows[0]._total
        else:
            total = await cls._select_total(where=where, joined_rels=joined_rels, model=model, **kwds)

        if not rel_tree:
            result_list = cls._rows_to_models(rows, output_model, exclude=exclude_fields)
            return typing.cast(int, total), result_list

        return typing.cast(int, total), await cls._relation_loader.process_joinedload_rows(
            rows,
            output_model,
            joined_rels,
            selectin_rels,
            from_db_data,
            exclude_fields,
        )

    # ========================================================================
    # Upsert
    # ========================================================================

    @classmethod
    def _make_get_or_create_stmt(
        cls,
        item: BaseModel,
        conflict_target: list[Any] | None = None,
        returning: Sequence[Column[Any]] | None = None,
    ) -> Insert:
        try:
            noop_col = list(cls._table.primary_key.columns)[0]
        except IndexError:
            noop_col = next(iter(cls._table.columns))
        stmt = pg_insert(cls._table).values(cls._get_values_for_upsert(item))
        stmt = stmt.on_conflict_do_update(
            index_elements=cls._prepare_conflict_target(conflict_target),
            set_={noop_col.name: noop_col},
        )
        return typing.cast(Insert, cls._with_returning(stmt, returning))

    @overload
    @classmethod
    async def get_or_create[I: BaseModel](
        cls,
        item: I,
        conflict_target: list[Any] | None = None,
        model: None = None,
    ) -> Out: ...

    @overload
    @classmethod
    async def get_or_create[I: BaseModel, O: BaseModel](
        cls,
        item: I,
        conflict_target: list[Any] | None = None,
        model: type[O] = ...,
    ) -> O: ...

    @classmethod
    async def get_or_create[I: BaseModel, O: BaseModel](
        cls,
        item: I,
        conflict_target: list[Any] | None = None,
        model: type[O] | None = None,
    ) -> O:
        cls._check_op("create")
        output_model = cls._resolve_output_model(model)
        ret_cols = cls._returning_columns(output_model)
        stmt = cls._make_get_or_create_stmt(
            item,
            conflict_target=conflict_target,
            returning=ret_cols,
        )
        async with cls.get_conn() as conn:
            res = await conn.execute(stmt)
            row = res.one()
        return cls.from_db(row, model=output_model, data=cls.from_db_data(row))

    # ========================================================================
    # Delete
    # ========================================================================

    @classmethod
    def _make_delete_stmt(
        cls,
        keys: tuple[str | ColumnElement[Any], ...],
        key_value: Any,
        op: Literal["eq", "ne"] = "eq",
        returning: Sequence[Column[Any]] | None = None,
    ) -> Delete:
        conditions = cls._make_where_conditions(keys, key_value, op=op)
        combine = sa.or_ if op == "ne" and len(keys) > 1 else sa.and_
        stmt = delete(cls._table).where(combine(*conditions))
        return typing.cast(Delete, cls._with_returning(stmt, returning))

    @overload
    @classmethod
    async def delete[O: BaseModel](
        cls,
        key_value: Any,
        *,
        key: Key = None,
        op: Literal["eq", "ne"] = "eq",
        model: type[O] | None = None,
        raise_not_found: Literal[False] = False,
        returning: Literal[False] = False,
    ) -> None: ...

    @overload
    @classmethod
    async def delete[O: BaseModel](
        cls,
        key_value: Any,
        *,
        key: Key = None,
        op: Literal["eq", "ne"] = "eq",
        model: type[O],
        raise_not_found: bool | None = None,
        returning: Literal[True],
    ) -> O: ...

    @overload
    @classmethod
    async def delete(
        cls,
        key_value: Any,
        *,
        key: Key = None,
        op: Literal["eq", "ne"] = "eq",
        model: None = None,
        raise_not_found: bool | None = None,
        returning: Literal[True],
    ) -> Out: ...

    @overload
    @classmethod
    async def delete[O: BaseModel](
        cls,
        key_value: Any,
        *,
        key: Key = None,
        op: Literal["eq", "ne"] = "eq",
        model: type[O],
        raise_not_found: bool | None = None,
        returning: bool | None = None,
    ) -> O | None: ...

    @overload
    @classmethod
    async def delete(
        cls,
        key_value: Any,
        *,
        key: Key = None,
        op: Literal["eq", "ne"] = "eq",
        model: None = None,
        raise_not_found: bool | None = None,
        returning: bool | None = None,
    ) -> Out | None: ...

    @overload
    @classmethod
    async def delete[O: BaseModel](
        cls,
        key_value: Any,
        *,
        key: Key = None,
        op: Literal["eq", "ne"] = "eq",
        model: type[O] | None = None,
        raise_not_found: bool | None = None,
        returning: bool | None = None,
    ) -> O | None: ...

    @classmethod
    async def delete[O: BaseModel](
        cls,
        key_value: Any,
        *,
        key: Key = None,
        op: Literal["eq", "ne"] = "eq",
        raise_not_found: bool | None = None,
        model: type[O] | None = None,
        returning: bool | None = None,
    ) -> O | None:
        cls._check_op("delete")
        keys = cls._resolve_key(key)
        if not returning:
            await cls._execute_no_returning(
                lambda: cls._make_delete_stmt(keys, key_value, op=op, returning=None),
                raise_not_found,
                f"item with {cls._format_key(keys, key_value)} not found",
            )
            return None

        return await cls._execute_single(
            "delete",
            lambda ret_cols: cls._make_delete_stmt(keys, key_value, op=op, returning=ret_cols),
            model,
            raise_not_found=raise_not_found,
            not_found_msg=f"item with {cls._format_key(keys, key_value)} not found",
        )
