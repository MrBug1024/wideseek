"""Personal console views are scoped before counts, pagination, detail reads and exports."""
import csv
import io
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier

import pytest
from fastapi.testclient import TestClient

from wideseek.api.app import create_app
from wideseek.auth import ApiKeyManager
from wideseek.db import ConsoleDB
from wideseek.retrieval.orchestrator import Orchestrator, SearchResponse


def test_personal_console_views_and_usage_filters(isolated_settings):
    db = ConsoleDB.get()
    users = [db.upsert_user_by_sub(f"subject-{i}", name=f"Member {i}") for i in range(2)]
    ids = []
    for index, user in enumerate(users):
        for _ in range(index + 1):
            ids.append(db.record_request(user_id=user["id"], endpoint_group="search", path="/search",
                                         query_text=f"sample {index}", request_payload={"query": f"sample {index}"}))
    db.record_request(endpoint_group="search", path="/search", query_text="unowned")
    app = create_app()
    for index, user in enumerate(users):
        client = TestClient(app)
        client.cookies.set(isolated_settings.session_cookie_name, db.create_session(user["id"]))
        overview = client.get("/api/console/overview").json()
        assert {r["user_id"] for r in overview["recent_requests"]} == {user["id"]}
        assert overview["usage_totals"]["requests"] == index + 1
        history = client.get("/api/console/requests", params={"limit": 1}).json()
        assert history["total"] == index + 1
        rid = history["items"][0]["request_id"]
        detail = client.get(f"/api/console/requests/{rid}").json()
        assert detail["request_payload"] == {"query": f"sample {index}"}
        other_id = ids[0 if index else -1]
        assert client.get(f"/api/console/requests/{other_id}").status_code == 404
        usage = client.get("/api/console/usage").json()
        assert usage["totals"]["requests"] == index + 1
        assert [m["id"] for m in usage["filters"]["members"]] == [user["id"]]
        assert client.get("/api/console/usage", params={"member_id": users[1-index]["id"]}).json()["totals"]["requests"] == 0
        rows = csv.DictReader(io.StringIO(client.get("/api/console/usage/export").text))
        assert sum(int(row["Total_Requests"]) for row in rows) == index + 1
        assert [m["id"] for m in client.get("/api/console/team").json()["members"]] == [user["id"]]


def test_two_workers_keep_both_owners_history_for_the_same_cached_search():
    primary = ConsoleDB.get()
    ready = Barrier(2)

    def record_with_owner(args):
        conn, owner = args
        ready.wait(timeout=5)
        return conn.record_request(user_id=owner, request_id="shared-response-id", query_text="same question")

    with closing(ConsoleDB(primary.db_path)) as secondary, ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(record_with_owner, [(primary, "member-a"), (secondary, "member-b")])
    assert first != second and "shared-response-id" in (first, second)
    for owner, rid in [("member-a", first), ("member-b", second)]:
        assert primary.query_requests(owner_id=owner)["total"] == 1
        assert primary.get_request_detail(rid, owner_id=owner)["query_text"] == "same question"


def test_telemetry_uses_the_authenticating_key_owner_with_a_session_cookie(isolated_settings, monkeypatch):
    async def fake_search(self, req):
        return SearchResponse(query=req.query, results=[])

    monkeypatch.setattr(Orchestrator, "search", fake_search)
    db = ConsoleDB.get()
    viewer = db.upsert_user_by_sub("browser-session-owner")
    member = db.upsert_user_by_sub("api-key-owner")
    keys = ApiKeyManager.get()
    with TestClient(create_app()) as client:
        client.cookies.set(isolated_settings.session_cookie_name, db.create_session(viewer["id"]))
        for owner in [None, member["id"]]:
            key = keys.create_key("sample", user_id=owner)
            assert client.post("/v1/search", headers={"x-api-key": key["key"]}, json={"query": "key search"}).is_success
        assert client.post("/v1/search", json={"query": "session search"}).is_success
    assert [r["query_text"] for r in db.query_requests(owner_id=viewer["id"])["items"]] == ["session search"]
    assert [r["query_text"] for r in db.query_requests(owner_id=member["id"])["items"]] == ["key search"]


@pytest.mark.parametrize("owner", [None, "another-member"])
def test_account_key_operations_preserve_operator_and_other_keys(owner):
    manager = ApiKeyManager.get()
    key = manager.create_key("sample key", user_id=owner)
    viewer = "current-member"
    assert not manager.list_keys(user_id=viewer)
    assert manager.reveal_key(key["id"], user_id=viewer) is None
    assert manager.update_key(key["id"], user_id=viewer, name="updated") is None
    assert manager.rotate_key(key["id"], user_id=viewer) is None
    assert not manager.revoke_key(key["id"], user_id=viewer)
    assert not manager.delete_key(key["id"], user_id=viewer)
    assert manager.reveal_key(key["id"]) == key["key"]
