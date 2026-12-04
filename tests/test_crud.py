"""
Unit tests: pure logic without a database.

Conventions: test classes group related checks; all variable names are
abstract and depersonalized (item, data, result, model, fields, key, stmt,
rows, values, table, output, params). No live PostgreSQL is required.
"""

import typing
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest
import sqlalchemy as sa
from pydantic import BaseModel, Field, ValidationError
from pydantic.aliases import AliasChoices, AliasPath
from sqlalchemy import ForeignKey, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from pgcrud import CRUD, ModelAdapter, OperationDisabledError, OrderBy
from pgcrud.crud import (
    _RelationLoader,
    _RelInfo,
)


class Base(DeclarativeBase):
    pass


class RecordTable(Base):
    __tablename__ = "records"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    label: Mapped[str] = mapped_column(String(100))
    count: Mapped[int] = mapped_column(default=0)


class RecordIn(BaseModel):
    label: str
    count: int = 0


class RecordOut(BaseModel):
    id: int
    label: str
    count: int = 0


class OtherIn(BaseModel):
    label: str


class RecordCRUD(CRUD[RecordTable, RecordOut]):
    model_db = RecordTable
    model_create = RecordIn
    key = "id"


TABLE = typing.cast(sa.Table, RecordTable.__table__)


class AuthorTable(Base):
    __tablename__ = "authors"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100), default="")
    books: Mapped[list["BookTable"]] = relationship(back_populates="author")


class BookTable(Base):
    __tablename__ = "books"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    author_id: Mapped[int] = mapped_column(ForeignKey("authors.id"))
    title: Mapped[str] = mapped_column(String(100), default="")
    author: Mapped[AuthorTable] = relationship(back_populates="books")


class AuthorOut(BaseModel):
    id: int
    name: str = ""


class AuthorCRUD(CRUD[AuthorTable, AuthorOut]):
    model_db = AuthorTable
    key = "id"


class AuthorBooksCRUD(CRUD[AuthorTable, AuthorOut]):
    model_db = AuthorTable
    key = "id"
    joinedload = ["books"]


class BookCreate(BaseModel):
    author_id: int
    title: str = ""


class BookOut(BaseModel):
    id: int
    author_id: int
    title: str = ""


class BookCRUD(CRUD[BookTable, BookOut]):
    model_db = BookTable
    model_create = BookCreate
    key = "id"


class AliasIn(BaseModel):
    label_text: str = Field(validation_alias="label", serialization_alias="label")
    count: int = 0


class AliasUpdate(BaseModel):
    id: int
    label_text: str | None = Field(default=None, validation_alias="label", serialization_alias="label")
    count: int | None = None


class AliasCRUD(CRUD[RecordTable, RecordOut]):
    model_db = RecordTable
    model_create = AliasIn
    model_upsert = AliasIn
    model_update = AliasUpdate
    key = "id"


class ChoicesIn(BaseModel):
    thing: str = Field(validation_alias=AliasChoices("label", "lab"), serialization_alias="label")
    count: int = 0


class ChoicesOut(BaseModel):
    id: int
    thing: str = Field(validation_alias=AliasChoices("label", "lab"))


class ChoicesCRUD(CRUD[RecordTable, ChoicesOut]):
    model_db = RecordTable
    model_create = ChoicesIn
    key = "id"


class SerIn(BaseModel):
    text: str = Field(serialization_alias="label")
    count: int = 0


class SerCRUD(CRUD[RecordTable, RecordOut]):
    model_db = RecordTable
    model_create = SerIn
    key = "id"


class PathIn(BaseModel):
    text: str = Field(validation_alias=AliasPath("label", 0), serialization_alias="label")


class PathCRUD(CRUD[RecordTable, RecordOut]):
    model_db = RecordTable
    model_create = PathIn
    key = "id"


class PkAliasUpdate(BaseModel):
    id_: int = Field(validation_alias="id", serialization_alias="id")
    label: str | None = None


class PkAliasCRUD(CRUD[RecordTable, RecordOut]):
    model_db = RecordTable
    model_update = PkAliasUpdate


class TestEnsureTuple:
    def test_false_maps_to_false(self) -> None:
        assert CRUD._ensure_tuple(False) is False

    def test_none_maps_to_false(self) -> None:
        assert CRUD._ensure_tuple(None) is False

    def test_tuple_passthrough(self) -> None:
        item = (RecordIn, OtherIn)
        assert CRUD._ensure_tuple(item) is item

    def test_list_maps_to_tuple(self) -> None:
        assert CRUD._ensure_tuple([RecordIn, OtherIn]) == (RecordIn, OtherIn)

    def test_scalar_wraps_to_tuple(self) -> None:
        assert CRUD._ensure_tuple(RecordIn) == (RecordIn,)


class TestIntersectFields:
    def test_single_model(self) -> None:
        result = CRUD._intersect_fields(TABLE, RecordIn)
        assert result == {RecordIn: {"label", "count"}}

    def test_tuple_of_models(self) -> None:
        result = CRUD._intersect_fields(TABLE, (RecordIn, OtherIn))
        assert result[OtherIn] == {"label"}

    def test_unknown_field_ignored(self) -> None:
        class ExtraIn(BaseModel):
            missing: str

        result = CRUD._intersect_fields(TABLE, ExtraIn)
        assert result == {ExtraIn: set()}


class TestUnionSetColumns:
    def test_sorted_union_minus_keys(self) -> None:
        values = [{"id": 1, "label": "a"}, {"id": 2, "count": 2, "label": "b"}]
        assert CRUD._union_set_columns(values, {"id"}) == ["count", "label"]

    def test_empty(self) -> None:
        assert CRUD._union_set_columns([{"id": 1}], {"id"}) == []


class TestModelAdapter:
    def test_model_validate(self) -> None:
        adapter = ModelAdapter(RecordOut)
        result = adapter.model_validate({"id": 1, "label": "a", "count": 2})
        assert isinstance(result, RecordOut)
        assert result.id == 1

    def test_model_validate_defaults(self) -> None:
        adapter = ModelAdapter(RecordOut)
        result = adapter.model_validate({"id": 3, "label": "b"})
        assert isinstance(result, RecordOut)
        assert result.label == "b"

    def test_forwards_kwargs(self) -> None:
        adapter = ModelAdapter(RecordOut)
        result = adapter.model_validate({"id": 1, "label": "a"}, context={"k": "v"})
        assert isinstance(result, RecordOut)
        with pytest.raises(ValidationError):
            adapter.model_validate({"id": 1})


class TestInitDefaultModel:
    def test_auto_populated_from_binding(self) -> None:
        assert getattr(RecordCRUD, "model") is RecordOut

    def test_explicit_model_untouched(self) -> None:
        class ExplicitCRUD(CRUD[RecordTable, RecordOut]):
            model_db = RecordTable
            model = OtherIn  # type: ignore[assignment]
            model_create = RecordIn
            key = "id"

        assert ExplicitCRUD.model is OtherIn

    def test_ops_enabled(self) -> None:
        assert RecordCRUD._ops_enabled["get"]
        assert RecordCRUD._ops_enabled["create"]
        assert not RecordCRUD._ops_enabled["update"]

    def test_instantiation_forbidden(self) -> None:
        with pytest.raises(TypeError, match="cannot be instantiated"):
            RecordCRUD()


class TestResolveOutputModel:
    def test_none_returns_default(self) -> None:
        assert RecordCRUD._resolve_output_model(None) is RecordOut

    def test_explicit_returns_arg(self) -> None:
        assert RecordCRUD._resolve_output_model(OtherIn) is OtherIn

    def test_output_model_and_returning_columns(self) -> None:
        output = RecordCRUD._resolve_output_model(None)
        cols = RecordCRUD._returning_columns(output)
        assert output is RecordOut
        assert isinstance(cols, tuple) and len(cols) > 0


class TestCheckOp:
    def test_enabled_passes(self) -> None:
        RecordCRUD._check_op("get")

    def test_disabled_raises(self) -> None:
        with pytest.raises(OperationDisabledError, match="disabled"):
            RecordCRUD._check_op("update")


class TestCheckModelType:
    def test_valid_passes(self) -> None:
        RecordCRUD._check_model_type(RecordIn(label="a"), "model_create")

    def test_invalid_raises(self) -> None:
        with pytest.raises(TypeError, match="incorrect input type"):
            RecordCRUD._check_model_type(OtherIn(label="a"), "model_create")


class TestValidateModelSchema:
    def test_missing_required_field_raises(self) -> None:
        class BadIn(BaseModel):
            absent: str

        with pytest.raises(ValueError, match="not present in table"):

            class BadCRUD(CRUD[RecordTable, RecordOut]):
                model_db = RecordTable
                model_create = BadIn
                key = "id"


class TestResolveKey:
    def test_none_uses_default(self) -> None:
        assert RecordCRUD._resolve_key(None) == ("id",)

    def test_str_key(self) -> None:
        assert RecordCRUD._resolve_key("label") == ("label",)

    def test_invalid_str_raises(self) -> None:
        with pytest.raises(ValueError, match="invalid key column"):
            RecordCRUD._resolve_key("absent")

    def test_tuple_keys(self) -> None:
        assert RecordCRUD._resolve_key(("id", "label")) == ("id", "label")

    def test_empty_tuple_raises(self) -> None:
        with pytest.raises(ValueError, match="must not be empty"):
            RecordCRUD._resolve_key(())

    def test_column_key(self) -> None:
        col = TABLE.c["id"]
        assert RecordCRUD._resolve_key(col) == ("id",)


class TestFormatKey:
    def test_single(self) -> None:
        assert RecordCRUD._format_key(("id",), 7) == "RecordCRUD.id '7'"

    def test_composite_dict(self) -> None:
        result = RecordCRUD._format_key(("id", "label"), {"id": 1, "label": "a"})
        assert "RecordCRUD.id" in result and "RecordCRUD.label" in result


class TestKeyHelpers:
    def test_key_sql_str(self) -> None:
        result = RecordCRUD._key_sql("id")
        assert result.name == "id"

    def test_key_name_variants(self) -> None:
        assert RecordCRUD._key_name("id") == "id"
        assert RecordCRUD._key_name(TABLE.c["label"]) == "label"
        assert RecordCRUD._key_name(RecordTable.id) == "id"

    def test_key_display_name(self) -> None:
        assert RecordCRUD._key_display_name("id") == "RecordCRUD.id"


class TestMakeWhereConditions:
    def test_single_eq(self) -> None:
        result = RecordCRUD._make_where_conditions(("id",), 5)
        assert len(result) == 1
        assert "records.id" in str(result[0])

    def test_composite_dict(self) -> None:
        result = RecordCRUD._make_where_conditions(("id", "label"), {"id": 1, "label": "a"})
        assert len(result) == 2

    def test_composite_dict_missing_raises(self) -> None:
        with pytest.raises(TypeError, match="missing"):
            RecordCRUD._make_where_conditions(("id", "label"), {"id": 1})

    def test_composite_tuple(self) -> None:
        result = RecordCRUD._make_where_conditions(("id", "label"), (1, "a"))
        assert len(result) == 2

    def test_composite_tuple_bad_len_raises(self) -> None:
        with pytest.raises(TypeError, match="composite key requires 2 values"):
            RecordCRUD._make_where_conditions(("id", "label"), (1,))

    def test_composite_scalar_raises(self) -> None:
        with pytest.raises(TypeError, match="composite key requires"):
            RecordCRUD._make_where_conditions(("id", "label"), 5)


class TestFromDb:
    def test_row_maps_to_model(self) -> None:
        row = SimpleNamespace(_mapping={"id": 1, "label": "a", "count": 2})
        result = RecordCRUD.from_db(row)
        assert isinstance(result, RecordOut)
        assert result.label == "a"

    def test_explicit_model(self) -> None:
        row = SimpleNamespace(_mapping={"label": "b"})
        result = RecordCRUD.from_db(row, model=OtherIn)
        assert isinstance(result, OtherIn)

    def test_exclude_and_suffix(self) -> None:
        row = SimpleNamespace(_mapping={"id": 1, "label": "a", "count": 2, "__x": 9})
        result = RecordCRUD.from_db_prepare(row, exclude=["count"])
        assert "count" not in result and "__x" not in result
        row2 = SimpleNamespace(_mapping={"id__s": 4, "label__s": "c"})
        result2 = RecordCRUD.from_db_prepare(row2, suffix="__s")
        assert result2 == {"id": 4, "label": "c"}

    def test_from_db_data_hook(self) -> None:
        row = SimpleNamespace(_mapping={})
        assert RecordCRUD.from_db_data(row) is None
        data: dict[str, Any] = {"id": 1}
        assert RecordCRUD.from_db_data(row, data) is data


class TestFieldValues:
    def test_create_values(self) -> None:
        result = RecordCRUD._get_values_for_create(RecordIn(label="a", count=1))
        assert result == {"label": "a", "count": 1}

    def test_upsert_values_fallback(self) -> None:
        result = RecordCRUD._get_values_for_upsert(RecordIn(label="a", count=1))
        assert "label" in result

    def test_upsert_set(self) -> None:
        excluded = SimpleNamespace(label="a", count=1)
        result = RecordCRUD._get_upsert_set(excluded, RecordIn)
        assert result == {"label": "a", "count": 1}

    def test_resolve_fields_key_error(self) -> None:
        with pytest.raises(KeyError):
            RecordCRUD._resolve_fields(RecordCRUD._fields_create, OtherIn)


class TestPrepareIndexElements:
    def test_none_without_default_raises(self) -> None:
        with pytest.raises(ValueError, match="conflict_target is None"):
            RecordCRUD._prepare_conflict_target(None)

    def test_explicit_list(self) -> None:
        result = RecordCRUD._prepare_conflict_target(["id"])
        assert [c.name for c in result] == ["id"]


class TestFinalizeInsert:
    def test_do_nothing_without_conflict_target(self) -> None:
        stmt = RecordCRUD._finalize_insert(
            RecordCRUD._make_create_stmt(RecordIn(label="a")),
            raise_already_exists=False,
            conflict_target=None,
            returning=None,
        )
        sql = str(stmt).upper()
        assert "ON CONFLICT" in sql
        assert "DO NOTHING" in sql
        # No target clause: PostgreSQL ignores any unique/PK violation.
        assert "ON CONFLICT DO NOTHING" in sql

    def test_do_nothing_with_explicit_target(self) -> None:
        stmt = RecordCRUD._finalize_insert(
            RecordCRUD._make_create_stmt(RecordIn(label="a")),
            raise_already_exists=False,
            conflict_target=["label"],
            returning=None,
        )
        sql = str(stmt).upper()
        assert "ON CONFLICT" in sql
        assert "DO NOTHING" in sql
        assert "LABEL" in sql

    def test_raise_default_keeps_stmt(self) -> None:
        stmt = RecordCRUD._finalize_insert(
            RecordCRUD._make_create_stmt(RecordIn(label="a")),
            raise_already_exists=True,
            conflict_target=None,
            returning=None,
        )
        sql = str(stmt).upper()
        assert "ON CONFLICT" not in sql


class TestNormalizeJoinedLoad:
    def test_none(self) -> None:
        assert RecordCRUD._normalize_joinedload(None) == {}

    def test_list(self) -> None:
        assert RecordCRUD._normalize_joinedload(["a", "b"]) == {"a": "auto", "b": "auto"}

    def test_dict_values(self) -> None:
        result = RecordCRUD._normalize_joinedload({"a": "joined", "b": "selectin"})
        assert result == {"a": "joined", "b": "selectin"}

    def test_invalid_raises(self) -> None:
        with pytest.raises(TypeError, match="joinedload must be"):
            RecordCRUD._normalize_joinedload(42)  # type: ignore[arg-type]


class TestStatementBuilders:
    def test_make_get_compiles(self) -> None:
        stmt = RecordCRUD._make_get_stmt(("id",), 5)
        assert "records" in str(stmt) and "records.id" in str(stmt)

    def test_make_delete_compiles(self) -> None:
        stmt = RecordCRUD._make_delete_stmt(("id",), 5)
        assert "DELETE" in str(stmt).upper()

    def test_get_order_by_variants(self) -> None:
        assert RecordCRUD._get_order_by(None) == []
        item = OrderBy(by="label")
        assert RecordCRUD._get_order_by(item) == [item]
        col = TABLE.c["id"]
        result = RecordCRUD._get_order_by(col)
        assert len(result) == 1
        with pytest.raises(TypeError, match="order_by item must be"):
            RecordCRUD._get_order_by([42])  # type: ignore[arg-type]

    def test_per_call_callable_order_by(self) -> None:
        assert RecordCRUD._get_order_by(lambda c: OrderBy(by="label")) == [OrderBy(by="label")]

    def test_class_attr_callable_order_by(self) -> None:
        class CallableOrderCRUD(CRUD[RecordTable, RecordOut]):
            model_db = RecordTable
            key = "id"
            order_by = lambda c: [OrderBy(by="label")]  # noqa: E731

        assert CallableOrderCRUD._get_order_by(None) == [OrderBy(by="label")]

    def test_chunk_items(self) -> None:
        assert RecordCRUD._chunk_items([]) == []
        params = [RecordIn(label="a"), RecordIn(label="b"), RecordIn(label="c")]
        result = RecordCRUD._chunk_items(params)
        assert len(result) == 1
        assert len(result[0]) == 3
        rows = [{"label": "a"}, {"label": "b"}]
        assert len(RecordCRUD._chunk_items(rows)[0]) == 2

    def test_batch_size_row_cap(self) -> None:
        capped = type("Capped", (RecordCRUD,), {"_max_batch_rows": 1000})
        assert capped._batch_size(2) == 1000
        narrow = type("Narrow", (RecordCRUD,), {"_max_batch_params": 50, "_max_batch_rows": 1000})
        assert narrow._batch_size(50) == 1
        tight = type("Tight", (RecordCRUD,), {"_max_batch_rows": 2})
        rows = [RecordIn(label=x) for x in "abcde"]
        assert [len(c) for c in tight._chunk_items(rows)] == [2, 2, 1]

    def test_update_batch_size_uses_update_cap(self) -> None:
        crud = type("Upd", (RecordCRUD,), {"_max_batch_rows": 10, "_max_update_rows": 5000})
        assert crud._batch_size(2) == 10
        assert crud._update_batch_size(2) == 5000
        narrow = type("UpdNarrow", (RecordCRUD,), {"_max_update_rows": 5000, "_max_batch_params": 50})
        assert narrow._update_batch_size(50) == 1


class TestRelationLoader:
    def _prop(self) -> Any:
        return SimpleNamespace(
            uselist=True,
            innerjoin=False,
            secondary=None,
            secondaryjoin=None,
            entity=SimpleNamespace(class_=RecordTable),
        )

    def test_build_rel_dict(self) -> None:
        loader = _RelationLoader(RecordCRUD)
        source = loader.build_rel_dict(self._prop(), (), (), ())
        assert source["uselist"]
        assert source["target_table"] is TABLE

    def test_normalize_dict_passthrough(self) -> None:
        loader = _RelationLoader(RecordCRUD)
        source: dict[str, Any] = {"uselist": True}
        assert loader.normalize_rel_source(source) is source


class TestRelInfo:
    def _info(self, dotted: str) -> _RelInfo:
        return _RelInfo(
            name="rel",
            dotted=dotted,
            prop=None,
            uselist=True,
            resolved_strategy="selectin",
            target_table=TABLE,
        )

    def test_prefix_auto(self) -> None:
        assert self._info("a.b").prefix == "__a.b__"

    def test_prefix_kept(self) -> None:
        info = self._info("a")
        info.prefix = "p_"
        assert info.prefix == "p_"


class TestDetectCollectionMetadata:
    def test_variants(self) -> None:
        assert RecordCRUD._detect_collection_metadata(SimpleNamespace(collection_class=set)) == ("set", None)
        assert RecordCRUD._detect_collection_metadata(SimpleNamespace(collection_class=list)) == ("list", None)
        assert RecordCRUD._detect_collection_metadata(SimpleNamespace(collection_class=None)) == ("list", None)

    def test_dict_keyfunc(self) -> None:
        class KeyedDict(dict):  # type: ignore[type-arg]
            def __init__(self, *args: Any, **kwds: Any) -> None:
                self.keyfunc = SimpleNamespace(attr_name="code")

        assert RecordCRUD._detect_collection_metadata(SimpleNamespace(collection_class=KeyedDict)) == ("dict", "code")


class TestParseRelPaths:
    def test_single_auto_selectin(self) -> None:
        tree = AuthorCRUD._relation_loader.parse_rel_paths({"books": "auto"})
        assert len(tree) == 1
        assert tree[0].dotted == "books"
        assert tree[0].resolved_strategy == "selectin"
        assert tree[0].collection_type == "list"

    def test_nested_to_one(self) -> None:
        tree = AuthorCRUD._relation_loader.parse_rel_paths({"books.author": "auto"})
        assert len(tree) == 1
        parent, (child,) = tree[0], tree[0].children
        assert parent.dotted == "books"
        assert child.dotted == "books.author"
        assert child.resolved_strategy == "joined"
        assert child.collection_type == "list"

    def test_explicit_override(self) -> None:
        tree = AuthorCRUD._relation_loader.parse_rel_paths({"books.author": "selectin"})
        assert tree[0].children[0].resolved_strategy == "selectin"

    def test_unknown_first(self) -> None:
        with pytest.raises(ValueError, match="unknown relation 'nope'"):
            AuthorCRUD._relation_loader.parse_rel_paths({"nope": "auto"})

    def test_unknown_nested(self) -> None:
        with pytest.raises(ValueError, match=r"unknown relation 'books\.nope'"):
            AuthorCRUD._relation_loader.parse_rel_paths({"books.nope": "auto"})

    def test_joined_to_many_forbidden(self) -> None:
        with pytest.raises(ValueError, match="JOINED strategy is not allowed"):
            AuthorCRUD._relation_loader.parse_rel_paths({"books": "joined"})

    def test_empty(self) -> None:
        assert AuthorCRUD._relation_loader.parse_rel_paths({}) == []

    def test_class_default_tree(self) -> None:
        tree = AuthorBooksCRUD._rel_tree
        assert len(tree) == 1
        assert tree[0].dotted == "books"
        assert tree[0].resolved_strategy == "selectin"

    def test_nested_to_one_oriented_to_parent(self) -> None:
        tree = AuthorCRUD._relation_loader.parse_rel_paths({"books.author": "auto"})
        child = tree[0].children[0]
        assert child.local_names == ("author_id",)
        assert child.remote_names == ("id",)


class TestExtractJoinParts:
    def test_many_to_one_oriented_to_parent(self) -> None:
        prop = sa.inspect(BookTable).relationships["author"]
        pairs, extra = RecordCRUD._extract_join_parts(prop)
        assert [(c.table.name, c.name) for c, _ in pairs] == [("books", "author_id")]
        assert [(c.table.name, c.name) for _, c in pairs] == [("authors", "id")]
        assert extra == ()

    def test_one_to_many_unchanged(self) -> None:
        prop = sa.inspect(AuthorTable).relationships["books"]
        pairs, _ = RecordCRUD._extract_join_parts(prop)
        assert [(c.table.name, c.name) for c, _ in pairs] == [("authors", "id")]
        assert [(c.table.name, c.name) for _, c in pairs] == [("books", "author_id")]

    def test_fallback_without_mapper_pairs(self) -> None:
        left = TABLE.c["label"]
        right = TABLE.c["id"]
        prop = SimpleNamespace(primaryjoin=(left == right))
        pairs, extra = RecordCRUD._extract_join_parts(prop)
        assert len(pairs) == 1
        assert pairs[0][0] is left and pairs[0][1] is right
        assert extra == ()


class TestSelectFromCache:
    def test_hit_returns_copy(self) -> None:
        cached = AuthorBooksCRUD._rel_tree[0]
        tree = AuthorBooksCRUD._relation_loader.select_from_cache({"books": "auto"})
        assert len(tree) == 1
        assert tree[0].dotted == "books"
        assert tree[0].resolved_strategy == "selectin"
        assert tree[0] is not cached

    def test_undeclared_top(self) -> None:
        class StrictCRUD(CRUD[AuthorTable, AuthorOut]):
            model_db = AuthorTable
            key = "id"

        with pytest.raises(ValueError, match="not declared in joinedload"):
            StrictCRUD._relation_loader.select_from_cache({"books": "auto"})

    def test_unknown_top(self) -> None:
        with pytest.raises(ValueError, match="unknown relation 'nope'"):
            AuthorBooksCRUD._relation_loader.select_from_cache({"nope": "auto"})

    def test_override_rebuilds(self) -> None:
        class AuthorRefCRUD(CRUD[BookTable, BookOut]):
            model_db = BookTable
            key = "id"
            joinedload = ["author"]

        tree = AuthorRefCRUD._relation_loader.select_from_cache({"author": "selectin"})
        assert tree[0].resolved_strategy == "selectin"

    def test_nested_pruned(self) -> None:
        class PrunedCRUD(CRUD[AuthorTable, AuthorOut]):
            model_db = AuthorTable
            key = "id"
            joinedload = ["books.author"]

        tree = PrunedCRUD._relation_loader.select_from_cache({"books": "auto"})
        assert tree[0].children == []

    def test_nested_hit(self) -> None:
        class NestedAuthorCRUD(CRUD[AuthorTable, AuthorOut]):
            model_db = AuthorTable
            key = "id"
            joinedload = ["books.author"]

        tree = NestedAuthorCRUD._relation_loader.select_from_cache({"books.author": "auto"})
        assert len(tree[0].children) == 1
        assert tree[0].children[0].dotted == "books.author"
        assert tree[0].children[0].resolved_strategy == "joined"

    def test_nested_miss(self) -> None:
        with pytest.raises(ValueError, match="not declared in joinedload"):
            AuthorBooksCRUD._relation_loader.select_from_cache({"books.author": "auto"})


class TestSelectinColumns:
    def test_init_caches(self) -> None:
        loader = _RelationLoader(RecordCRUD)
        info = _RelInfo(
            name="rel",
            dotted="rel",
            prop=None,
            uselist=True,
            resolved_strategy="selectin",
            target_table=TABLE,
        )
        first = loader.init_selectin_columns(info)
        assert len(first) >= 3
        assert loader.init_selectin_columns(info) is first

    def test_extract_joined_none(self) -> None:
        loader = _RelationLoader(RecordCRUD)
        info = _RelInfo(
            name="rel",
            dotted="rel",
            prop=None,
            uselist=False,
            resolved_strategy="joined",
            target_table=TABLE,
        )
        row = SimpleNamespace(_mapping={"__rel__id": None})
        assert loader.extract_joined(row, info) is None

    def test_extract_joined_values(self) -> None:
        loader = _RelationLoader(RecordCRUD)
        info = _RelInfo(
            name="rel",
            dotted="rel",
            prop=None,
            uselist=False,
            resolved_strategy="joined",
            target_table=TABLE,
        )
        row = SimpleNamespace(_mapping={"__rel__id": 1, "other": 2})
        assert loader.extract_joined(row, info) == {"id": 1}


PAIR_TABLE = sa.Table(
    "pairs",
    sa.MetaData(),
    sa.Column("a", sa.Integer),
    sa.Column("b", sa.String(10)),
    sa.Column("v", sa.Integer, default=0),
)


class PairOut(BaseModel):
    a: int
    b: str = ""
    v: int = 0


class PairCRUD(CRUD[PAIR_TABLE, PairOut]):  # type: ignore[valid-type]
    model_db = PAIR_TABLE
    key = ("a", "b")


FLAG_TABLE = sa.Table(
    "flag_clash",
    sa.MetaData(),
    sa.Column("a", sa.Integer),
    sa.Column("v", sa.Integer, default=0),
    sa.Column("v__set", sa.Boolean, default=False),
)


class FlagOut(BaseModel):
    a: int
    v: int = 0


class FlagCRUD(CRUD[FLAG_TABLE, FlagOut]):  # type: ignore[valid-type]
    model_db = FLAG_TABLE
    key = "a"


class TestBatchUpdateComposite:
    def test_delete_composite_ne_uses_or(self) -> None:
        stmt = PairCRUD._make_delete_stmt(("a", "b"), {"a": 1, "b": "x"}, op="ne")
        sql = str(stmt).upper()
        assert " OR " in sql
        assert " AND " not in sql

    def test_delete_composite_eq_uses_and(self) -> None:
        stmt = PairCRUD._make_delete_stmt(("a", "b"), {"a": 1, "b": "x"}, op="eq")
        sql = str(stmt).upper()
        assert " AND " in sql and " OR " not in sql

    def test_delete_single_ne_unchanged(self) -> None:
        stmt = RecordCRUD._make_delete_stmt(("id",), 5, op="ne")
        assert "!=" in str(stmt)

    def test_expr_fallback_shape(self) -> None:
        # _make_batch_update_composite_stmt is only reached through the expression
        # fallback; plain values go through _make_batch_update_relation_stmt instead.
        items = [SimpleNamespace(a=1, b="x"), SimpleNamespace(a=2, b="y")]
        values = [{"a": 1, "b": "x", "v": 10}, {"a": 2, "b": "y", "v": 20}]
        stmt = PairCRUD._make_batch_update_composite_stmt(items, ("a", "b"), ["v"], returning=None, all_values=values)
        sql = str(stmt)
        upper = sql.upper()
        assert "CASE" in upper and upper.count(" WHEN ") == 2
        assert " IN " in upper and " OR " not in upper
        assert "ELSE" in upper
        assert "RETURNING" not in upper

    def test_filter_is_relation_not_in_list(self) -> None:
        n = 200
        items = [SimpleNamespace(a=i, b=f"x{i}", v=i) for i in range(n)]
        values = [{"a": i, "b": f"x{i}", "v": i} for i in range(n)]
        stmt = PairCRUD._make_batch_update_relation_stmt(("a", "b"), ["v"])
        upper = str(stmt).upper()
        assert "FROM UNNEST(" in upper
        assert upper.count(" IN ") == 0
        assert upper.count(" CASE ") == 0
        params, has_expr = PairCRUD._batch_update_params(items, ("a", "b"), ["v"], values)
        assert not has_expr
        assert set(params) == set(stmt.compile().params)
        assert len(params["_bka_0"]) == n

    def test_returning_passthrough(self) -> None:
        items = [SimpleNamespace(a=1, b="x")]
        values = [{"a": 1, "b": "x", "v": 10}]
        stmt = PairCRUD._make_batch_update_composite_stmt(
            items, ("a", "b"), ["v"], returning=[PAIR_TABLE.c.v], all_values=values
        )
        assert "RETURNING" in str(stmt).upper()

    def test_sparse_keeps_missing(self) -> None:
        items = [SimpleNamespace(a=1, b="x"), SimpleNamespace(a=2, b="y")]
        values = [{"a": 1, "b": "x", "v": 10}, {"a": 2, "b": "y"}]
        stmt = PairCRUD._make_batch_update_composite_stmt(items, ("a", "b"), ["v"], returning=None, all_values=values)
        sql = str(stmt)
        assert sql.upper().count(" WHEN ") == 1
        assert "ELSE" in sql.upper()

    def test_single_key_else(self) -> None:
        items = [SimpleNamespace(id=1), SimpleNamespace(id=2)]
        stmt = RecordCRUD._make_batch_update_stmt(
            items,
            "id",
            ["label", "count"],
            returning=None,
            all_values=[{"id": 1, "label": "a", "count": 1}, {"id": 2, "label": "b"}],
        )
        sql = str(stmt)
        assert "ELSE" in sql.upper()

    def test_params_match_compiled_binds(self) -> None:
        items = [SimpleNamespace(a=1, b="x"), SimpleNamespace(a=2, b="y")]
        values = [{"a": 1, "b": "x", "v": 10}, {"a": 2, "b": "y", "v": 20}]
        stmt = PairCRUD._make_batch_update_relation_stmt(("a", "b"), ["v"])
        params, has_expr = PairCRUD._batch_update_params(items, ("a", "b"), ["v"], values)
        assert not has_expr
        assert set(params) == set(stmt.compile().params)

    def test_single_params_match_compiled_binds(self) -> None:
        items = [SimpleNamespace(id=1), SimpleNamespace(id=2)]
        values = [{"id": 1, "label": "a"}, {"id": 2, "label": "b"}]
        stmt = RecordCRUD._make_batch_update_relation_stmt(("id",), ["label"])
        params, has_expr = RecordCRUD._batch_update_params(items, ("id",), ["label"], values)
        assert not has_expr
        assert set(params) == set(stmt.compile().params)

    def test_params_skip_expr(self) -> None:
        items = [SimpleNamespace(a=1, b="x")]
        values = [{"a": 1, "b": "x", "v": sa.literal("x")}]
        params, has_expr = PairCRUD._batch_update_params(items, ("a", "b"), ["v"], values)
        assert has_expr
        assert params == {}

    def test_sparse_marks_presence(self) -> None:
        items = [SimpleNamespace(a=1, b="x", v=10), SimpleNamespace(a=2, b="y", v=None)]
        values = [{"a": 1, "b": "x", "v": 10}, {"a": 2, "b": "y"}]
        per_item = PairCRUD._per_item_set_columns(["v"], values)
        stmt = PairCRUD._make_batch_update_relation_stmt(("a", "b"), ["v"], per_item)
        upper = str(stmt).upper()
        assert "CASE WHEN" in upper and "__SET" in upper
        params, has_expr = PairCRUD._batch_update_params(items, ("a", "b"), ["v"], values)
        assert not has_expr
        assert set(params) == set(stmt.compile().params)
        assert params["_bva_v"] == [10, None]
        assert params["_bna_v"] == [True, False]

    def test_relation_alias_declares_columns(self) -> None:
        dense = str(PairCRUD._make_batch_update_relation_stmt(("a", "b"), ["v"]))
        assert "(a, b, v)" in dense

        sparse_values = [{"a": 1, "b": "x", "v": 10}, {"a": 2, "b": "y"}]
        per_item = PairCRUD._per_item_set_columns(["v"], sparse_values)
        sparse = str(PairCRUD._make_batch_update_relation_stmt(("a", "b"), ["v"], per_item))
        assert "(a, b, v, v__set)" in sparse

        single = str(RecordCRUD._make_batch_update_relation_stmt(("id",), ["label"]))
        assert "(id, label)" in single

    def test_presence_flag_avoids_name_clash(self) -> None:
        # A real column that already ends in "__set" must not be mistaken for (or
        # collide with) the presence marker of a sparse column.
        items = [SimpleNamespace(a=1), SimpleNamespace(a=2)]
        values = [{"a": 1, "v": 10, "v__set": True}, {"a": 2}]
        per_item = FlagCRUD._per_item_set_columns(["v", "v__set"], values)
        stmt = FlagCRUD._make_batch_update_relation_stmt(("a",), ["v", "v__set"], per_item)
        assert "(a, v, _v__set, v__set, v__set__set)" in str(stmt)

        params, has_expr = FlagCRUD._batch_update_params(items, ("a",), ["v", "v__set"], values)
        assert not has_expr
        assert set(params) == set(stmt.compile().params)
        assert params["_bna_v"] == [True, False]
        assert params["_bna_v__set"] == [True, False]

    def test_cache_hit_returns_same_object(self) -> None:
        RecordCRUD._build_cached.cache_clear()
        items = [SimpleNamespace(id=1), SimpleNamespace(id=2)]
        values = [{"id": 1, "label": "a"}, {"id": 2, "label": "b"}]

        first, params_first = RecordCRUD._batch_update_cached(
            "single", ("id",), items, ["label"], None, values, None, lambda: object()
        )
        second, params_second = RecordCRUD._batch_update_cached(
            "single", ("id",), items, ["label"], None, values, None, lambda: object()
        )
        assert first is second
        assert params_first == params_second
        assert params_second["_bva_label"] == ["a", "b"]
        assert params_second["_bka_0"] == [1, 2]

    def test_cache_miss_on_shape_change(self) -> None:
        RecordCRUD._build_cached.cache_clear()
        items = [SimpleNamespace(id=1)]
        values = [{"id": 1, "label": "a", "count": 1}]

        first, _ = RecordCRUD._batch_update_cached(
            "single", ("id",), items, ["label"], None, values, None, lambda: object()
        )
        second, _ = RecordCRUD._batch_update_cached(
            "single", ("id",), items, ["label", "count"], None, values, None, lambda: object()
        )
        assert first is not second

    def test_cache_miss_on_per_item_columns(self) -> None:
        RecordCRUD._build_cached.cache_clear()
        items = [SimpleNamespace(id=1), SimpleNamespace(id=2)]
        dense = [{"id": 1, "label": "a", "count": 1}, {"id": 2, "label": "b", "count": 2}]
        sparse = [{"id": 1, "label": "a"}, {"id": 2, "count": 2}]

        first, params_first = RecordCRUD._batch_update_cached(
            "single", ("id",), items, ["label", "count"], None, dense, None, lambda: object()
        )
        second, params_second = RecordCRUD._batch_update_cached(
            "single", ("id",), items, ["label", "count"], None, sparse, None, lambda: object()
        )
        assert first is not second
        assert set(params_second) == {"_bka_0", "_bva_label", "_bna_label", "_bva_count", "_bna_count"}
        assert set(second.compile().params) == set(params_second)
        assert params_second["_bva_label"] == ["a", None]
        assert params_second["_bna_label"] == [True, False]
        third, _ = RecordCRUD._batch_update_cached(
            "single", ("id",), items, ["label", "count"], None, dense, None, lambda: object()
        )
        assert first is third

    def test_cached_template_has_no_baked_values(self) -> None:
        RecordCRUD._build_cached.cache_clear()
        items = [SimpleNamespace(id=1), SimpleNamespace(id=2)]
        values = [{"id": 1, "label": "a"}, {"id": 2, "label": "b"}]

        stmt, _ = RecordCRUD._batch_update_cached(
            "single", ("id",), items, ["label"], None, values, None, lambda: object()
        )
        assert set(stmt.compile().params) == {"_bka_0", "_bva_label"}
        assert all(v is None for v in stmt.compile().params.values())

    def test_cache_bypass_with_where(self) -> None:
        RecordCRUD._build_cached.cache_clear()
        items = [SimpleNamespace(id=1)]
        values = [{"id": 1, "label": "a"}]
        cond = TABLE.c.label == "a"

        first, params = RecordCRUD._batch_update_cached(
            "single", ("id",), items, ["label"], None, values, cond, lambda: object()
        )
        second, _ = RecordCRUD._batch_update_cached(
            "single", ("id",), items, ["label"], None, values, cond, lambda: object()
        )
        assert first is not second
        assert "FROM UNNEST(" in str(first).upper()
        assert "LABEL = " in str(first).upper()
        assert params is not None and "_bka_0" in params
        assert RecordCRUD._build_cached.cache_info().currsize == 0

    def _cached_by_n(self, crud: Any, n: int) -> Any:
        items = [SimpleNamespace(id=i, label="a") for i in range(n)]
        values = [{"id": i, "label": "a"} for i in range(n)]
        stmt, _ = crud._batch_update_cached("single", ("id",), items, ["label"], None, values, None, lambda: object())
        return stmt

    def test_cache_cap_evicts_oldest(self) -> None:
        RecordCRUD._build_cached.cache_clear()
        first = self._cached_by_n(RecordCRUD, 1)
        for n in range(2, 34):
            self._cached_by_n(RecordCRUD, n)
        info = RecordCRUD._build_cached.cache_info()
        assert info.currsize == 32
        assert info.maxsize == 32
        latest = self._cached_by_n(RecordCRUD, 1)
        assert latest is not first

    def test_cache_hit_refreshes_recency(self) -> None:
        RecordCRUD._build_cached.cache_clear()
        seen = {n: self._cached_by_n(RecordCRUD, n) for n in range(1, 33)}
        refreshed = self._cached_by_n(RecordCRUD, 1)
        self._cached_by_n(RecordCRUD, 33)
        assert self._cached_by_n(RecordCRUD, 1) is refreshed
        assert self._cached_by_n(RecordCRUD, 2) is not seen[2]
        assert RecordCRUD._build_cached.cache_info().currsize == 32

    def test_cache_isolated_per_class(self) -> None:
        class OtherCRUD(CRUD[RecordTable, RecordOut]):
            model_db = RecordTable
            key = "id"

        RecordCRUD._build_cached.cache_clear()
        OtherCRUD._build_cached.cache_clear()
        for n in range(1, 33):
            self._cached_by_n(RecordCRUD, n)
        other_stmt = self._cached_by_n(OtherCRUD, 1)
        assert RecordCRUD._build_cached.cache_info().currsize == 32
        assert OtherCRUD._build_cached.cache_info().currsize == 1
        assert self._cached_by_n(OtherCRUD, 1) is other_stmt

    def test_no_bind_objects_in_params(self) -> None:
        from sqlalchemy.sql.elements import BindParameter

        items = [SimpleNamespace(a=1, b="x"), SimpleNamespace(a=2, b="y")]
        values = [{"a": 1, "b": "x", "v": 10}, {"a": 2, "b": "y", "v": 20}]

        def _has_bind(value: Any) -> bool:
            if isinstance(value, BindParameter):
                return True
            if isinstance(value, (list, tuple)):
                return any(_has_bind(v) for v in value)
            if isinstance(value, dict):
                return any(_has_bind(v) for v in value.values())
            return False

        stmt = PairCRUD._make_batch_update_composite_stmt(
            items, ("a", "b"), ["v"], returning=[PAIR_TABLE.c.v], all_values=values
        )
        bad = sorted(k for k, v in stmt.compile().params.items() if _has_bind(v))
        assert bad == []


class TestToOneSelectin:
    def _rel(self, uselist: bool, collection_type: str = "list") -> _RelInfo:
        return _RelInfo(
            name="author",
            dotted="author",
            prop=None,
            uselist=uselist,
            resolved_strategy="selectin",
            target_table=TABLE,
            local_names=("author_id",),
            remote_names=("id",),
            collection_type=collection_type,
        )

    def test_empty_value(self) -> None:
        loader = _RelationLoader(RecordCRUD)
        assert loader.empty_value(self._rel(True, "dict")) == {}
        assert loader.empty_value(self._rel(True)) == []
        assert loader.empty_value(self._rel(False)) is None

    def test_pick_value(self) -> None:
        loader = _RelationLoader(RecordCRUD)
        item: dict[str, Any] = {"id": 1}
        assert loader.pick_value(self._rel(False), [item]) == item
        assert loader.pick_value(self._rel(False), []) is None
        assert loader.pick_value(self._rel(False), None) is None
        assert loader.pick_value(self._rel(True), [item]) == [item]
        assert loader.pick_value(self._rel(True, "dict"), {"a": item}) == {"a": item}

    def test_attach_children_to_one(self) -> None:
        rel = self._rel(False)
        item: dict[str, Any] = {"id": 1}
        rows = [
            (SimpleNamespace(_mapping={"author_id": 1}), {}),
            (SimpleNamespace(_mapping={"author_id": 2}), {}),
        ]
        _RelationLoader._attach_children(rows, rel, {1: [item]})
        assert rows[0][1] == {"author": item}
        assert rows[1][1] == {"author": None}


class TestSelectinLocalColumns:
    def test_missing_local_added(self) -> None:
        class BookOutNoFk(BaseModel):
            id: int
            title: str = ""

        class NoFkCRUD(CRUD[BookTable, BookOutNoFk]):
            model_db = BookTable
            key = "id"
            joinedload = ["author"]

        tree = NoFkCRUD._relation_loader.select_from_cache({"author": "selectin"})
        base = NoFkCRUD._returning_columns(BookOutNoFk)
        extra = NoFkCRUD._selectin_local_columns(base, tree)
        assert [c.name for c in extra] == ["author_id"]

    def test_present_local_skipped(self) -> None:
        tree = AuthorBooksCRUD._relation_loader.select_from_cache({"books": "auto"})
        base = AuthorBooksCRUD._returning_columns(AuthorOut)
        assert AuthorBooksCRUD._selectin_local_columns(base, tree) == []

    def test_unknown_local_ignored(self) -> None:
        rel = _RelInfo(
            name="x",
            dotted="x",
            prop=None,
            uselist=True,
            resolved_strategy="selectin",
            target_table=TABLE,
            local_names=("nope",),
            remote_names=("id",),
        )
        assert RecordCRUD._selectin_local_columns(list(TABLE.columns), [rel]) == []


class TestGetSelectinRouting:
    def _stubs(self, monkeypatch: Any) -> tuple[list[Any], list[Any]]:
        seen: list[Any] = []
        calls: list[Any] = []

        class FakeResult:
            def one_or_none(self) -> Any:
                return SimpleNamespace(_mapping={"id": 1, "name": "a"})

        class FakeConn:
            async def execute(self, stmt: Any, *args: Any, **kwds: Any) -> FakeResult:
                seen.append(stmt)
                return FakeResult()

        @asynccontextmanager
        async def fakeget_conn() -> AsyncGenerator[FakeConn, None]:
            yield FakeConn()

        async def fake_batch(rel: Any, values: Any) -> Any:
            calls.append(("batch", rel.dotted, values))
            return {}

        monkeypatch.setattr(AuthorBooksCRUD, "get_conn", fakeget_conn)
        monkeypatch.setattr(AuthorBooksCRUD._relation_loader, "load_selectin_batch", fake_batch)
        return seen, calls

    @pytest.mark.asyncio
    async def test_selectin_uses_batch_loader(self, monkeypatch: Any) -> None:
        seen, calls = self._stubs(monkeypatch)
        result = await AuthorBooksCRUD.get(1, joinedload=["books"])
        assert result is not None and result.id == 1
        assert calls == [("batch", "books", [1])]
        assert "WITH" not in str(seen[0]).upper()


class TestCreateManyMissingFk:
    def test_returning_silent_builds_join(self) -> None:
        stmt = BookCRUD._make_create_many_stmt(
            [BookCreate(author_id=1, title="t")],
            raise_missing_fk=False,
            returning=[BookCRUD._table.c.id],
        )
        assert "JOIN" in str(stmt).upper()

    def test_returning_default_has_no_join(self) -> None:
        stmt = BookCRUD._make_create_many_stmt(
            [BookCreate(author_id=1, title="t")],
            returning=[BookCRUD._table.c.id],
        )
        assert "JOIN" not in str(stmt).upper()

    @pytest.mark.asyncio
    async def test_create_many_returning_forwards_flag(self, monkeypatch: Any) -> None:
        seen: list[Any] = []

        @asynccontextmanager
        async def fake_transaction(*args: Any, **kwds: Any) -> AsyncGenerator[None]:
            yield None

        class FakeResult:
            def all(self) -> list[Any]:
                return []

        class FakeConn:
            async def execute(self, stmt: Any, *args: Any, **kwds: Any) -> FakeResult:
                seen.append(stmt)
                return FakeResult()

        @asynccontextmanager
        async def fakeget_conn() -> AsyncGenerator[FakeConn, None]:
            yield FakeConn()

        monkeypatch.setattr("pgcrud.crud.transaction", fake_transaction)
        monkeypatch.setattr(BookCRUD, "get_conn", fakeget_conn)
        rows = await BookCRUD.create_many([BookCreate(author_id=1, title="t")], raise_missing_fk=False, returning=True)
        assert rows == []
        assert len(seen) == 1
        assert "JOIN" in str(seen[0]).upper()


class TestFieldAliases:
    def test_create_values_remapped(self) -> None:
        vals = AliasCRUD._get_values_for_create(AliasIn.model_validate({"label": "a", "count": 1}))
        assert vals == {"label": "a", "count": 1}

    def test_update_values_remapped_sparse(self) -> None:
        vals = AliasCRUD._get_values_for_update(AliasUpdate.model_validate({"id": 1, "label": "x"}))
        assert vals == {"id": 1, "label": "x"}

    def test_upsert_set_excludes_aliased_conflict(self) -> None:
        excluded = SimpleNamespace(label="a", count=1)
        result = AliasCRUD._get_upsert_set(excluded, AliasIn, ["label"])
        assert result == {"count": 1}

    def test_upsert_set_without_conflict(self) -> None:
        excluded = SimpleNamespace(label="a", count=1)
        result = AliasCRUD._get_upsert_set(excluded, AliasIn)
        assert result == {"label": "a", "count": 1}

    def test_choices_dump_remapped(self) -> None:
        item = ChoicesIn.model_validate({"lab": "a"})
        vals = ChoicesCRUD._get_values_for_create(item)
        assert vals == {"label": "a", "count": 0}

    def test_serialization_alias_dump_kept(self) -> None:
        vals = SerCRUD._get_values_for_create(SerIn(text="v", count=2))
        assert vals == {"label": "v", "count": 2}

    def test_alias_path_dump_remapped(self) -> None:
        item = PathIn.model_validate({"label": ["v"]})
        vals = PathCRUD._get_values_for_create(item)
        assert vals == {"label": "v"}

    def test_pk_alias_accepted(self) -> None:
        assert PkAliasCRUD._resolve_key(None) == ("id",)

    def test_returning_includes_choice_column(self) -> None:
        cols = ChoicesCRUD._returning_columns(ChoicesOut)
        assert {c.name for c in cols} == {"id", "label"}

    def test_misdeclared_alias_raises(self) -> None:
        class BadIn(BaseModel):
            label_text: str = Field(validation_alias="label")

        with pytest.raises(ValueError, match="serialization_alias"):

            class BadCRUD(CRUD[RecordTable, RecordOut]):
                model_db = RecordTable
                model_create = BadIn
                key = "id"

    def test_extra_field_silent(self) -> None:
        class ExtraIn(BaseModel):
            label: str
            password_confirm: str = ""

        result = CRUD._intersect_fields(TABLE, ExtraIn)
        assert result == {ExtraIn: {"label"}}


NULL_TABLE = sa.Table(
    "nulls",
    sa.MetaData(),
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("name", sa.String(10), nullable=True),
)


class NullOut(BaseModel):
    id: int
    name: str | None = None


class NullCRUD(CRUD[NULL_TABLE, NullOut]):  # type: ignore[valid-type]
    model_db = NULL_TABLE
    key = "id"


class TestKeysetPlainTable:
    def test_cte_name_plain_table(self) -> None:
        base = sa.select(NULL_TABLE)
        order = [OrderBy(by="id")]
        resolved = NullCRUD._resolve_order_by(NullCRUD._get_order_by(order))
        stmt = NullCRUD._apply_keyset_to_stmt(base, {"id": 5}, resolved)
        assert "nulls" in str(stmt).lower()


class TestKeysetNulls:
    def _sql(self, cursor: dict[str, Any], order: list[OrderBy]) -> str:
        stmt = sa.select(NULL_TABLE)
        resolved = [(NULL_TABLE.c[o.by] if isinstance(o.by, str) else o.by, o) for o in order]
        out = RecordCRUD._apply_keyset_cursor(stmt, cursor, resolved, table=NULL_TABLE)
        return str(out.compile(compile_kwargs={"literal_binds": True}))

    def test_asc_non_null_includes_nulls(self) -> None:
        sql = self._sql({"name": "b"}, [OrderBy(by="name")]).upper()
        assert ">" in sql and "IS NULL" in sql

    def test_asc_null_cursor_ties_only(self) -> None:
        sql = self._sql({"name": None}, [OrderBy(by="name")]).upper()
        assert "FALSE" in sql
        tiebreak = self._sql({"name": None, "id": 3}, [OrderBy(by="name"), OrderBy(by="id")]).upper()
        assert "IS NULL" in tiebreak

    def test_desc_non_null_plain(self) -> None:
        sql = self._sql({"name": "b"}, [OrderBy(by="name", order="desc")]).upper()
        assert "<" in sql and "IS NULL" not in sql

    def test_desc_null_cursor_resumes(self) -> None:
        sql = self._sql({"name": None}, [OrderBy(by="name", order="desc")]).upper()
        assert "IS NOT NULL" in sql


class TestCopyConstraintName:
    @pytest.mark.asyncio
    async def test_unique_violation_carries_constraint(self) -> None:
        import asyncio

        from asyncpg.exceptions import UniqueViolationError

        from pgcrud import AlreadyExistsError

        class FakeUniqueError(UniqueViolationError):
            def __init__(self) -> None:
                self.constraint_name = "records_label_key"

        adapter = SimpleNamespace(_execute_mutex=asyncio.Lock())

        async def boom(*args: Any, **kwds: Any) -> None:
            raise FakeUniqueError()

        async def reset() -> None:
            return None

        driver = SimpleNamespace(copy_records_to_table=boom, reset=reset)
        with pytest.raises(AlreadyExistsError) as exc_info:
            await RecordCRUD._copy_records(adapter, driver, [["a"]], ["label"])
        assert "label" in (exc_info.value.constraint_name or "")
        assert isinstance(exc_info.value._original, FakeUniqueError)


class TestJoinedGrandchild:
    def _tree(self) -> _RelInfo:
        grandchild = _RelInfo(
            name="g",
            dotted="p.c.g",
            prop=None,
            uselist=False,
            resolved_strategy="joined",
            target_table=TABLE,
        )
        child = _RelInfo(
            name="c",
            dotted="p.c",
            prop=None,
            uselist=False,
            resolved_strategy="joined",
            target_table=TABLE,
            children=[grandchild],
        )
        return _RelInfo(
            name="p",
            dotted="p",
            prop=None,
            uselist=True,
            resolved_strategy="selectin",
            target_table=TABLE,
            children=[child],
            remote_names=("id",),
        )

    def test_grandchild_extracted(self) -> None:
        loader = _RelationLoader(RecordCRUD)
        row = SimpleNamespace(
            _mapping={
                "id": 1,
                "label": "p",
                "__p.c__id": 2,
                "__p.c__label": "c",
                "__p.c.g__id": 3,
                "__p.c.g__label": "g",
            }
        )
        result = loader.process_selectin_rows([row], self._tree(), False, False, ("id",))
        assert result == {1: [{"id": 1, "label": "p", "c": {"id": 2, "label": "c", "g": {"id": 3, "label": "g"}}}]}


class TeamTable(Base):
    __tablename__ = "teams"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(String(100), default="")
    members: Mapped[list["MemberTable"]] = relationship(secondary="team_members", back_populates="teams")


class MemberTable(Base):
    __tablename__ = "members"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100), default="")
    teams: Mapped[list["TeamTable"]] = relationship(secondary="team_members", back_populates="members")


class TeamMemberTable(Base):
    __tablename__ = "team_members"

    team_id: Mapped[int] = mapped_column(ForeignKey("teams.id"), primary_key=True)
    member_id: Mapped[int] = mapped_column(ForeignKey("members.id"), primary_key=True)


class TeamOut(BaseModel):
    id: int
    title: str = ""


class MemberOut(BaseModel):
    id: int
    name: str = ""


class MemberWithTeams(MemberOut):
    teams: list[TeamOut] = []


class TeamWithNested(TeamOut):
    members: list[MemberWithTeams] = []


class TeamNestedCRUD(CRUD[TeamTable, TeamOut]):
    model_db = TeamTable
    key = "id"
    joinedload = ["members", "members.teams"]


class TestNestedSecondary:
    @pytest.mark.asyncio
    async def test_nested_secondary_attached(self, monkeypatch: Any) -> None:
        parent = SimpleNamespace(_mapping={"id": 1, "title": "t"})
        member_rows = [SimpleNamespace(_mapping={"id": 10, "name": "m", "__members__team_id": 1})]
        team_rows = [SimpleNamespace(_mapping={"id": 1, "title": "t", "__members.teams__member_id": 10})]

        class FakeResult:
            def one_or_none(self) -> Any:
                return parent

            def all(self) -> Any:
                return queue.pop(0) if queue else []

        calls: list[Any] = []
        queue = [member_rows, team_rows]

        class FakeConn:
            async def execute(self, stmt: Any, *args: Any, **kwds: Any) -> FakeResult:
                calls.append(stmt)
                return FakeResult()

        @asynccontextmanager
        async def fakeget_conn() -> AsyncGenerator[FakeConn, None]:
            yield FakeConn()

        monkeypatch.setattr(TeamNestedCRUD, "get_conn", fakeget_conn)
        result = await TeamNestedCRUD.get(
            1, joinedload=["members.teams"], model=TeamWithNested, raise_not_found=True
        )
        assert len(calls) == 3
        assert len(result.members) == 1
        assert result.members[0].name == "m"
        assert len(result.members[0].teams) == 1
        assert result.members[0].teams[0].title == "t"


class TestSingleNoReturning:
    @pytest.mark.asyncio
    async def test_no_fallthrough(self, monkeypatch: Any) -> None:
        calls: list[Any] = []

        class FakeResult:
            rowcount = 0

            def one_or_none(self) -> Any:
                raise AssertionError("returning path must not execute")

        class FakeConn:
            async def execute(self, stmt: Any, *args: Any, **kwds: Any) -> FakeResult:
                calls.append(stmt)
                return FakeResult()

        @asynccontextmanager
        async def fakeget_conn() -> AsyncGenerator[FakeConn, None]:
            yield FakeConn()

        for crud in (RecordCRUD, AliasCRUD):
            monkeypatch.setattr(crud, "get_conn", fakeget_conn)

        assert await RecordCRUD.create(RecordIn(label="a"), returning=False) is None
        assert (
            await AliasCRUD.upsert(AliasIn.model_validate({"label": "a"}), conflict_target=["label"], returning=False)
            is None
        )
        assert await AliasCRUD.update(AliasUpdate.model_validate({"id": 1, "label": "x"}), returning=False) is None
        assert await RecordCRUD.delete(1, returning=False) is None
        assert len(calls) == 4

    @pytest.mark.asyncio
    async def test_missing_raises(self, monkeypatch: Any) -> None:
        from pgcrud import NotFoundError

        class FakeResult:
            rowcount = 0

            def one_or_none(self) -> Any:
                raise AssertionError("returning path must not execute")

        class FakeConn:
            async def execute(self, stmt: Any, *args: Any, **kwds: Any) -> FakeResult:
                return FakeResult()

        @asynccontextmanager
        async def fakeget_conn() -> AsyncGenerator[FakeConn, None]:
            yield FakeConn()

        monkeypatch.setattr(AliasCRUD, "get_conn", fakeget_conn)
        monkeypatch.setattr(RecordCRUD, "get_conn", fakeget_conn)
        with pytest.raises(NotFoundError):
            await AliasCRUD.update(
                AliasUpdate.model_validate({"id": 1, "label": "x"}), returning=False, raise_not_found=True
            )
        with pytest.raises(NotFoundError):
            await RecordCRUD.delete(999, returning=False, raise_not_found=True)


class SlimOut(BaseModel):
    id: int


class SlimCRUD(CRUD[RecordTable, SlimOut]):
    model_db = RecordTable
    key = "id"


class TestGetModelOutColumns:
    @pytest.mark.asyncio
    async def test_parent_stmt_uses_model(self, monkeypatch: Any) -> None:
        seen: list[Any] = []

        class FakeResult:
            def one_or_none(self) -> Any:
                return SimpleNamespace(_mapping={"id": 1, "label": "a", "count": 2})

        class FakeConn:
            async def execute(self, stmt: Any, *args: Any, **kwds: Any) -> FakeResult:
                seen.append(stmt)
                return FakeResult()

        @asynccontextmanager
        async def fakeget_conn() -> AsyncGenerator[FakeConn, None]:
            yield FakeConn()

        monkeypatch.setattr(SlimCRUD, "get_conn", fakeget_conn)
        result = await SlimCRUD.get(1, model=RecordOut, raise_not_found=True)
        names = {getattr(c, "name", None) or getattr(c, "key", None) for c in seen[0].exported_columns}
        assert {"id", "label", "count"} <= names
        assert (result.id, result.label, result.count) == (1, "a", 2)

    @pytest.mark.asyncio
    async def test_parent_stmt_default_unchanged(self, monkeypatch: Any) -> None:
        seen: list[Any] = []

        class FakeResult:
            def one_or_none(self) -> Any:
                return SimpleNamespace(_mapping={"id": 1})

        class FakeConn:
            async def execute(self, stmt: Any, *args: Any, **kwds: Any) -> FakeResult:
                seen.append(stmt)
                return FakeResult()

        @asynccontextmanager
        async def fakeget_conn() -> AsyncGenerator[FakeConn, None]:
            yield FakeConn()

        monkeypatch.setattr(SlimCRUD, "get_conn", fakeget_conn)
        result = await SlimCRUD.get(1, raise_not_found=True)
        names = {getattr(c, "name", None) or getattr(c, "key", None) for c in seen[0].exported_columns}
        assert names == {"id"}
        assert result.id == 1


class TestUpsertEmptySet:
    def test_get_upsert_set_empty_returns_empty_dict(self) -> None:
        # Model with only the PK column: nothing left to update after
        # excluding key columns. _get_upsert_set must return {} (not raise),
        # so _upsert_stmt can fall back to ON CONFLICT DO NOTHING.

        class PkOnlyIn(BaseModel):
            id: int = 0

        class PkOnlyCRUD(CRUD[RecordTable, RecordOut]):
            model_db = RecordTable
            model_upsert = PkOnlyIn
            key = "id"

        excluded = SimpleNamespace(id=7)
        assert PkOnlyCRUD._get_upsert_set(excluded, PkOnlyIn) == {}

    def test_get_upsert_set_with_conflict_target_excludes_it(self) -> None:
        excluded = SimpleNamespace(label="a", count=1)
        result = RecordCRUD._get_upsert_set(excluded, RecordIn, ["label"])
        assert result == {"count": 1}

    def test_get_upsert_set_full_without_conflict(self) -> None:
        excluded = SimpleNamespace(label="a", count=1)
        result = RecordCRUD._get_upsert_set(excluded, RecordIn)
        assert result == {"label": "a", "count": 1}

    def test_resolve_conflict_index_or_pk_falls_back_to_pk(self) -> None:
        # No conflict_target and no class default: falls back to the PK.
        result = RecordCRUD._resolve_conflict_index_or_pk(None)
        assert [c.name for c in result] == ["id"]

    def test_resolve_conflict_index_or_pk_composite(self) -> None:
        comp_table = sa.Table(
            "comp",
            sa.MetaData(),
            sa.Column("a", sa.Integer, primary_key=True),
            sa.Column("b", sa.String(10), primary_key=True),
            sa.Column("v", sa.Integer, default=0),
        )

        class CompOut(BaseModel):
            a: int
            b: str = ""
            v: int = 0

        class CompCRUD(CRUD[comp_table, CompOut]):  # type: ignore[valid-type]
            model_db = comp_table
            key = ("a", "b")

        result = CompCRUD._resolve_conflict_index_or_pk(None)
        assert [c.name for c in result] == ["a", "b"]

    def test_resolve_conflict_index_or_pk_explicit(self) -> None:
        result = RecordCRUD._resolve_conflict_index_or_pk(["label"])
        assert [c.name for c in result] == ["label"]

    def test_upsert_stmt_empty_set_uses_do_nothing(self) -> None:
        class PkOnlyIn(BaseModel):
            id: int = 0

        class PkOnlyCRUD(CRUD[RecordTable, RecordOut]):
            model_db = RecordTable
            model_upsert = PkOnlyIn
            key = "id"

        stmt = PkOnlyCRUD._make_upsert_stmt(PkOnlyIn(id=7))
        sql = str(stmt).upper()
        assert "ON CONFLICT" in sql
        assert "DO NOTHING" in sql
        assert "DO UPDATE" not in sql
        assert "ID" in sql

    def test_upsert_stmt_full_set_uses_do_update(self) -> None:
        stmt = RecordCRUD._make_upsert_stmt(RecordIn(label="a", count=1), conflict_target=["label"])
        sql = str(stmt).upper()
        assert "DO UPDATE" in sql
        assert "DO NOTHING" not in sql
