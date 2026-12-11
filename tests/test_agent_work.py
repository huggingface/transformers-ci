import io
import json

import pytest

from transformersci.otel import agent_work, claims

NODE = (
    "tests/models/bert/test_modeling_bert.py::BertModelIntegrationTest::test_inference"
)
OTHER = "tests/models/llama/test_modeling_llama.py::LlamaIntegrationTest::test_x[fp16]"


class Handler:
    def __init__(self, body: bytes, token: str = "secret", path: str = agent_work.PATH):
        self.path = path
        self.headers = {
            "Authorization": f"Bearer {token}",
            "Content-Length": str(len(body)),
        }
        self.rfile = io.BytesIO(body)
        self.replies = []

    def _reply_json(self, status, body):
        self.replies.append((status, body))


@pytest.fixture
def store(monkeypatch):
    s = claims.Store(":memory:")
    monkeypatch.setattr(claims, "store", lambda: s)
    monkeypatch.setenv("PYTEST_TRACE_EXPORTER_SERGE_DASHBOARD_TOKEN", "secret")
    return s


def post(body, **kw):
    handler = Handler(json.dumps(body).encode(), **kw)
    assert agent_work.handle(handler, "POST")
    return handler.replies[-1]


def test_start_marks_serge_and_skips_tests_someone_else_is_on(store):
    store.start(OTHER, "alice", "agent")
    status, body = post({"action": "start", "tests": [NODE, OTHER]})
    assert status == 200 and body["done"] == [NODE] and body["skipped"] == [OTHER]
    snap = store.snapshot()
    assert snap[NODE]["login"] == "serge" and snap[NODE]["via"] == "serge"
    assert snap[OTHER]["login"] == "alice"


def test_start_again_with_a_pr_records_it_and_stop_frees_only_serges(store):
    post({"action": "start", "tests": [NODE]})
    url = "https://github.com/huggingface/transformers/pull/123"
    post({"action": "start", "tests": [NODE], "url": url, "number": 123})
    assert (
        store.snapshot()[NODE] | {"number": 123, "work_url": url}
        == store.snapshot()[NODE]
    )
    store.start(OTHER, "alice", "agent")
    status, body = post({"action": "stop", "tests": [NODE, OTHER]})
    assert body == {"status": "ok", "done": [NODE], "skipped": [OTHER]}
    assert NODE not in store.snapshot() and store.snapshot()[OTHER]["login"] == "alice"


@pytest.mark.parametrize(
    "body",
    [
        {"action": "take", "tests": [NODE]},
        {"action": "start", "tests": []},
        {"action": "start", "tests": ["../etc/passwd"]},
        {"action": "start", "tests": ["tests/../x.py::a"]},
        {"action": "start", "tests": [NODE], "url": "https://evil.example/x"},
        {"action": "start", "tests": [NODE], "login": "alice"},
    ],
)
def test_bad_requests_are_refused(store, body):
    status, _ = post(body)
    assert status == 400 and store.snapshot() == {}


def test_a_wrong_token_is_refused(store):
    status, _ = post({"action": "start", "tests": [NODE]}, token="nope")
    assert status == 401 and store.snapshot() == {}


def test_other_paths_are_not_handled(store):
    assert not agent_work.handle(Handler(b"{}", path="/project-health/rows"), "POST")
