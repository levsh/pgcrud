import pytest

from pgcrud.db import transaction
from tests.integration.models import (
    CommentCreate,
    CommentCRUD,
    GroupCreate,
    GroupCRUD,
    NoteCreate,
    NoteCRUD,
    PostCreate,
    PostCRUD,
    PostWithAuthor,
    TagCreate,
    TagCRUD,
    UserCreate,
    UserCRUD,
    UserGroupCreate,
    UserGroupCRUD,
    UserGroupsCRUD,
    UserPostsOnlyCRUD,
    UserWithGroups,
    UserWithNestedPosts,
    UserWithNotes,
    UserWithPosts,
    UserWithTags,
)

pytestmark = pytest.mark.integration


async def _seed_user_with_children():
    user = await UserCRUD.create(UserCreate(email="r@x.io", name="rick"), returning=True)
    await PostCRUD.create(PostCreate(user_id=user.id, title="t1"))
    await PostCRUD.create(PostCreate(user_id=user.id, title="t2"))
    return user


class TestRelations:
    @pytest.mark.asyncio
    async def test_selectin_list(self, pg_engine):
        user = await _seed_user_with_children()
        fetched = await UserCRUD.get(user.id, joinedload=["posts"], model=UserWithPosts, raise_not_found=True)
        assert sorted(p.title for p in fetched.posts) == ["t1", "t2"]

    @pytest.mark.asyncio
    async def test_selectin_without_joinedload_ignores_children(self, pg_engine):
        user = await _seed_user_with_children()
        fetched = await UserCRUD.get(user.id, model=UserWithPosts, raise_not_found=True)
        assert fetched.posts == []

    @pytest.mark.asyncio
    async def test_selectin_set(self, pg_engine):
        user = await UserCRUD.create(UserCreate(email="s@x.io"), returning=True)
        await TagCRUD.create(TagCreate(user_id=user.id, label="x"))
        await TagCRUD.create(TagCreate(user_id=user.id, label="y"))
        fetched = await UserCRUD.get(user.id, joinedload=["tags"], model=UserWithTags, raise_not_found=True)
        assert sorted(t.label for t in fetched.tags) == ["x", "y"]

    @pytest.mark.asyncio
    async def test_selectin_dict(self, pg_engine):
        user = await UserCRUD.create(UserCreate(email="n@x.io"), returning=True)
        await NoteCRUD.create(NoteCreate(user_id=user.id, code="a", body="first"))
        await NoteCRUD.create(NoteCreate(user_id=user.id, code="b", body="second"))
        fetched = await UserCRUD.get(
            user.id, joinedload=["notes_by_code"], model=UserWithNotes, raise_not_found=True
        )
        assert set(fetched.notes_by_code) == {"a", "b"}
        assert fetched.notes_by_code["a"].body == "first"

    @pytest.mark.asyncio
    async def test_joined_to_one(self, pg_engine):
        user = await UserCRUD.create(UserCreate(email="j@x.io", name="jo"), returning=True)
        post = await PostCRUD.create(PostCreate(user_id=user.id, title="hello"), returning=True)
        fetched = await PostCRUD.get(post.id, joinedload=["author"], model=PostWithAuthor, raise_not_found=True)
        assert fetched.author is not None
        assert fetched.author.name == "jo"

    @pytest.mark.asyncio
    async def test_selectin_to_one(self, pg_engine):
        user = await UserCRUD.create(UserCreate(email="so@x.io", name="so"), returning=True)
        post = await PostCRUD.create(PostCreate(user_id=user.id, title="hello"), returning=True)
        fetched = await PostCRUD.get(
            post.id, joinedload={"author": "selectin"}, model=PostWithAuthor, raise_not_found=True
        )
        assert fetched.author is not None
        assert fetched.author.name == "so"

    @pytest.mark.asyncio
    async def test_selectin_to_one_get_many(self, pg_engine):
        user = await UserCRUD.create(UserCreate(email="sm@x.io", name="sm"), returning=True)
        await PostCRUD.create(PostCreate(user_id=user.id, title="hello"))
        total, rows = await PostCRUD.get_many(joinedload={"author": "selectin"}, model=PostWithAuthor)
        assert total == 1
        assert rows[0].author is not None
        assert rows[0].author.name == "sm"

    @pytest.mark.asyncio
    async def test_unknown_relation(self, pg_engine):
        user = await UserCRUD.create(UserCreate(email="u@x.io"), returning=True)
        with pytest.raises(ValueError, match="unknown relation"):
            await UserCRUD.get(user.id, joinedload=["nope"])

    @pytest.mark.asyncio
    async def test_joined_to_many_forbidden(self, pg_engine):
        user = await UserCRUD.create(UserCreate(email="v@x.io"), returning=True)
        with pytest.raises(ValueError, match="JOINED strategy is not allowed"):
            await UserCRUD.get(user.id, joinedload={"posts": "joined"})

    @pytest.mark.asyncio
    async def test_get_many_joinedload_selectin(self, pg_engine):
        await _seed_user_with_children()
        total, rows = await UserCRUD.get_many(joinedload=["posts"], model=UserWithPosts)
        assert total == 1
        assert sorted(p.title for p in rows[0].posts) == ["t1", "t2"]

    @pytest.mark.asyncio
    async def test_get_many_joinedload_with_lock(self, pg_engine):
        await _seed_user_with_children()
        async with transaction():
            total, rows = await UserCRUD.get_many(joinedload=["posts"], model=UserWithPosts, lock="update")
        assert total == 1
        assert sorted(p.title for p in rows[0].posts) == ["t1", "t2"]

    @pytest.mark.asyncio
    async def test_empty_children(self, pg_engine):
        user = await UserCRUD.create(UserCreate(email="e@x.io"), returning=True)
        fetched = await UserCRUD.get(user.id, joinedload=["posts"], model=UserWithPosts, raise_not_found=True)
        assert fetched.posts == []
        fetched = await UserCRUD.get(
            user.id, joinedload=["notes_by_code"], model=UserWithNotes, raise_not_found=True
        )
        assert fetched.notes_by_code == {}
        total, rows = await UserCRUD.get_many(joinedload=["posts"], model=UserWithPosts)
        assert total == 1
        assert rows[0].posts == []

    @pytest.mark.asyncio
    async def test_declared_unrequested_not_loaded(self, pg_engine):
        user = await _seed_user_with_children()
        fetched = await UserPostsOnlyCRUD.get(user.id, model=UserWithPosts, raise_not_found=True)
        assert fetched.posts == []

    @pytest.mark.asyncio
    async def test_undeclared_relation_forbidden(self, pg_engine):
        user = await UserCRUD.create(UserCreate(email="q@x.io"), returning=True)
        with pytest.raises(ValueError, match="not declared in joinedload"):
            await UserPostsOnlyCRUD.get(user.id, joinedload=["tags"])

    @pytest.mark.asyncio
    async def test_nested_pruned_to_requested(self, pg_engine):
        user = await UserCRUD.create(UserCreate(email="w2@x.io"), returning=True)
        post = await PostCRUD.create(PostCreate(user_id=user.id, title="p"), returning=True)
        await CommentCRUD.create(CommentCreate(post_id=post.id, text="c1"))
        fetched = await UserCRUD.get(user.id, joinedload=["posts"], model=UserWithNestedPosts, raise_not_found=True)
        assert len(fetched.posts) == 1
        assert fetched.posts[0].comments == []

    @pytest.mark.asyncio
    async def test_nested_selectin(self, pg_engine):
        user = await UserCRUD.create(UserCreate(email="w@x.io"), returning=True)
        post = await PostCRUD.create(PostCreate(user_id=user.id, title="p"), returning=True)
        await CommentCRUD.create(CommentCreate(post_id=post.id, text="c1"))
        await CommentCRUD.create(CommentCreate(post_id=post.id, text="c2"))
        fetched = await UserCRUD.get(
            user.id, joinedload=["posts.comments"], model=UserWithNestedPosts, raise_not_found=True
        )
        assert len(fetched.posts) == 1
        assert sorted(c.text for c in fetched.posts[0].comments) == ["c1", "c2"]

    @pytest.mark.asyncio
    async def test_nested_selectin_get_many(self, pg_engine):
        user = await UserCRUD.create(UserCreate(email="x@x.io"), returning=True)
        post = await PostCRUD.create(PostCreate(user_id=user.id, title="p"), returning=True)
        await CommentCRUD.create(CommentCreate(post_id=post.id, text="c1"))
        total, rows = await UserCRUD.get_many(joinedload=["posts.comments"], model=UserWithNestedPosts)
        assert total == 1
        assert sorted(c.text for c in rows[0].posts[0].comments) == ["c1"]

    @pytest.mark.asyncio
    async def test_unknown_nested_relation(self, pg_engine):
        user = await UserCRUD.create(UserCreate(email="y@x.io"), returning=True)
        with pytest.raises(ValueError, match="not declared in joinedload"):
            await UserCRUD.get(user.id, joinedload=["posts.nope"])

    @pytest.mark.asyncio
    async def test_nested_secondary(self, pg_engine):
        user = await UserCRUD.create(UserCreate(email="g1@x.io"), returning=True)
        other = await UserCRUD.create(UserCreate(email="g2@x.io"), returning=True)
        group = await GroupCRUD.create(GroupCreate(title="admins"), returning=True)
        await UserGroupCRUD.create(UserGroupCreate(user_id=user.id, group_id=group.id))
        await UserGroupCRUD.create(UserGroupCreate(user_id=other.id, group_id=group.id))
        fetched = await UserGroupsCRUD.get(
            user.id, joinedload=["groups.users"], model=UserWithGroups, raise_not_found=True
        )
        assert len(fetched.groups) == 1
        assert fetched.groups[0].title == "admins"
        assert sorted(u.email for u in fetched.groups[0].users) == ["g1@x.io", "g2@x.io"]

    @pytest.mark.asyncio
    async def test_nested_secondary_get_many(self, pg_engine):
        user = await UserCRUD.create(UserCreate(email="h1@x.io"), returning=True)
        group = await GroupCRUD.create(GroupCreate(title="team"), returning=True)
        await UserGroupCRUD.create(UserGroupCreate(user_id=user.id, group_id=group.id))
        total, rows = await UserGroupsCRUD.get_many(joinedload=["groups.users"], model=UserWithGroups)
        assert total == 1
        assert [g.title for g in rows[0].groups] == ["team"]
        assert [u.email for u in rows[0].groups[0].users] == ["h1@x.io"]
