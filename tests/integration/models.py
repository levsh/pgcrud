"""
Shared tables and CRUD classes for integration tests.

Requires a live PostgreSQL (see conftest postgres/pg_engine fixtures).
The table set is recreated per test: by the autouse clean_tables fixture in
integration tests, and by the pg_engine fixture in benchmarks.
"""

from pydantic import BaseModel
from sqlalchemy import ForeignKey, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.orm.collections import attribute_mapped_collection

from pgcrud import CRUD


class Base(DeclarativeBase):
    pass


class GroupTable(Base):
    __tablename__ = "groups"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(String(100), default="")

    users: Mapped[list["UserTable"]] = relationship(secondary="user_groups", back_populates="groups")


class UserGroupTable(Base):
    __tablename__ = "user_groups"

    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), primary_key=True)
    group_id: Mapped[int] = mapped_column(ForeignKey("groups.id"), primary_key=True)


class UserTable(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    email: Mapped[str] = mapped_column(String(100), unique=True)
    name: Mapped[str] = mapped_column(String(100), default="")

    posts: Mapped[list["PostTable"]] = relationship(back_populates="author")
    tags: Mapped[set["TagTable"]] = relationship(collection_class=set)
    notes_by_code: Mapped[dict[str, "NoteTable"]] = relationship(collection_class=attribute_mapped_collection("code"))
    groups: Mapped[list["GroupTable"]] = relationship(secondary="user_groups", back_populates="users")


class PostTable(Base):
    __tablename__ = "posts"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    title: Mapped[str] = mapped_column(String(100), default="")

    author: Mapped[UserTable] = relationship(back_populates="posts")
    comments: Mapped[list["CommentTable"]] = relationship()


class CommentTable(Base):
    __tablename__ = "comments"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    post_id: Mapped[int] = mapped_column(ForeignKey("posts.id"))
    text: Mapped[str] = mapped_column(String(200), default="")


class TagTable(Base):
    __tablename__ = "tags"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    label: Mapped[str] = mapped_column(String(100), default="")


class NoteTable(Base):
    __tablename__ = "notes"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    code: Mapped[str] = mapped_column(String(50))
    body: Mapped[str] = mapped_column(String(200), default="")


class MembershipTable(Base):
    __tablename__ = "memberships"

    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), primary_key=True)
    room: Mapped[str] = mapped_column(String(50), primary_key=True)
    role: Mapped[str] = mapped_column(String(50), default="member")
    note: Mapped[str] = mapped_column(String(50), default="")


class FlagTable(Base):
    __tablename__ = "flags"

    name: Mapped[str] = mapped_column(String(50), primary_key=True)


class LinkTable(Base):
    __tablename__ = "links"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    a_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    b_id: Mapped[int] = mapped_column(ForeignKey("users.id"))


class UserCreate(BaseModel):
    email: str
    name: str = ""


class UserUpsert(BaseModel):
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


class TagOut(BaseModel):
    id: int
    label: str = ""


class NoteOut(BaseModel):
    id: int
    code: str
    body: str = ""


class AuthorOut(BaseModel):
    id: int
    name: str = ""


class PostOut(BaseModel):
    id: int
    title: str = ""


class PostCreate(BaseModel):
    user_id: int
    title: str = ""


class TagCreate(BaseModel):
    user_id: int
    label: str = ""


class NoteCreate(BaseModel):
    user_id: int
    code: str
    body: str = ""


class PostWithAuthor(PostOut):
    author: AuthorOut | None = None


class CommentOut(BaseModel):
    id: int
    text: str = ""


class CommentCreate(BaseModel):
    post_id: int
    text: str = ""


class PostWithComments(PostOut):
    comments: list[CommentOut] = []


class UserWithNestedPosts(UserOut):
    posts: list[PostWithComments] = []


class UserWithPosts(UserOut):
    posts: list[PostOut] = []


class UserWithTags(UserOut):
    tags: list[TagOut] = []


class UserWithNotes(UserOut):
    notes_by_code: dict[str, NoteOut] = {}


class MembCreate(BaseModel):
    user_id: int
    room: str
    role: str = "member"
    note: str = ""


class MembUpdate(BaseModel):
    user_id: int
    room: str
    role: str | None = None
    note: str | None = None


class MembUpsert(BaseModel):
    user_id: int = 0
    room: str = ""
    role: str = ""


class MembOut(BaseModel):
    user_id: int
    room: str
    role: str = "member"
    note: str = ""


class FlagCreate(BaseModel):
    name: str


class FlagOut(BaseModel):
    name: str


class LinkCreate(BaseModel):
    a_id: int
    b_id: int


class LinkOut(BaseModel):
    id: int
    a_id: int
    b_id: int


class UserCRUD(CRUD[UserTable, UserOut]):
    model_db = UserTable
    model_create = UserCreate
    model_upsert = UserUpsert
    model_update = UserUpdate
    key = "id"
    conflict_target = ["email"]
    joinedload = ["posts", "tags", "notes_by_code", "posts.comments"]


class PostCRUD(CRUD[PostTable, PostOut]):
    model_db = PostTable
    model_create = PostCreate
    key = "id"
    joinedload = ["author"]


class TagCRUD(CRUD[TagTable, TagOut]):
    model_db = TagTable
    model_create = TagCreate
    key = "id"


class NoteCRUD(CRUD[NoteTable, NoteOut]):
    model_db = NoteTable
    model_create = NoteCreate
    key = "id"


class MembCRUD(CRUD[MembershipTable, MembOut]):
    model_db = MembershipTable
    model_create = MembCreate
    model_update = MembUpdate
    key = ("user_id", "room")


class FlagCRUD(CRUD[FlagTable, FlagOut]):
    model_db = FlagTable
    model_create = FlagCreate
    key = "name"


class LinkCRUD(CRUD[LinkTable, LinkOut]):
    model_db = LinkTable
    model_create = LinkCreate
    key = "id"


class ChunkedUserCRUD(CRUD[UserTable, UserOut]):
    model_db = UserTable
    model_create = UserCreate
    model_update = UserUpdate
    key = "id"
    conflict_target = ["email"]

    _max_batch_params = 4


class CommentCRUD(CRUD[CommentTable, CommentOut]):
    model_db = CommentTable
    model_create = CommentCreate
    key = "id"


class UserPostsOnlyCRUD(CRUD[UserTable, UserOut]):
    model_db = UserTable
    model_create = UserCreate
    key = "id"
    joinedload = ["posts"]


class GroupCreate(BaseModel):
    title: str = ""


class GroupOut(BaseModel):
    id: int
    title: str = ""


class UserGroupCreate(BaseModel):
    user_id: int
    group_id: int


class UserGroupOut(BaseModel):
    user_id: int
    group_id: int


class GroupWithUsers(GroupOut):
    users: list[UserOut] = []


class UserWithGroups(UserOut):
    groups: list[GroupWithUsers] = []


class GroupCRUD(CRUD[GroupTable, GroupOut]):
    model_db = GroupTable
    model_create = GroupCreate
    key = "id"


class UserGroupCRUD(CRUD[UserGroupTable, UserGroupOut]):
    model_db = UserGroupTable
    model_create = UserGroupCreate
    key = ("user_id", "group_id")


class UserGroupsCRUD(CRUD[UserTable, UserOut]):
    model_db = UserTable
    model_create = UserCreate
    key = "id"
    joinedload = ["groups", "groups.users"]


class EventTable(Base):
    __tablename__ = "events"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    name: Mapped[str | None] = mapped_column(String(100))


class EventCreate(BaseModel):
    name: str | None = None


class EventOut(BaseModel):
    id: int
    name: str | None = None


class EventCRUD(CRUD[EventTable, EventOut]):
    model_db = EventTable
    model_create = EventCreate
    key = "id"
