"""Tests that need neither a Zotero install, a LightRAG server nor an LLM."""

import sqlite3
from pathlib import Path

import pytest

from zotero_lightrag import config as cfgmod
from zotero_lightrag import sync as syncmod
from zotero_lightrag.config import Config, ConfigError
from zotero_lightrag.lightrag import LightRAGError
from zotero_lightrag.state import SKIPPED, State
from zotero_lightrag.zotero import ZoteroLibrary

SCHEMA = """
CREATE TABLE libraries (libraryID INTEGER PRIMARY KEY, type TEXT);
CREATE TABLE groups (groupID INTEGER PRIMARY KEY, libraryID INT, name TEXT);
CREATE TABLE items (itemID INTEGER PRIMARY KEY, libraryID INT, key TEXT, dateAdded TEXT);
CREATE TABLE itemAttachments (itemID INTEGER PRIMARY KEY, parentItemID INT, linkMode INT, contentType TEXT, path TEXT);
CREATE TABLE deletedItems (itemID INTEGER PRIMARY KEY);
CREATE TABLE fieldsCombined (fieldID INTEGER PRIMARY KEY, fieldName TEXT);
CREATE TABLE itemData (itemID INT, fieldID INT, valueID INT);
CREATE TABLE itemDataValues (valueID INTEGER PRIMARY KEY, value TEXT);
CREATE TABLE creators (creatorID INTEGER PRIMARY KEY, firstName TEXT, lastName TEXT);
CREATE TABLE itemCreators (itemID INT, creatorID INT, orderIndex INT);
CREATE TABLE collections (collectionID INTEGER PRIMARY KEY, collectionName TEXT, parentCollectionID INT, libraryID INT);
CREATE TABLE collectionItems (collectionID INT, itemID INT);
INSERT INTO libraries VALUES (1, 'user'), (2, 'group');
INSERT INTO groups VALUES (1, 2, 'Lab');
INSERT INTO fieldsCombined VALUES (1, 'title'), (2, 'date');
INSERT INTO collections VALUES (1, 'SLAM', NULL, 1), (2, 'Filters', 1, 1), (3, 'Other', NULL, 1);
"""


def add_paper(db, n, key, title, year, authors, added, library=1, collection=None, deleted=False, file=True):
    """Parent item 10*n with one PDF attachment 10*n+1 stored under storage/<key>/."""
    parent, attachment = 10 * n, 10 * n + 1
    db.execute("INSERT INTO items VALUES (?,?,?,?)", (parent, library, f"PARENT{n:02d}", added))
    db.execute("INSERT INTO items VALUES (?,?,?,?)", (attachment, library, key, added))
    db.execute("INSERT INTO itemAttachments VALUES (?,?,0,'application/pdf',?)", (attachment, parent, "storage:paper.pdf"))
    db.execute("INSERT INTO itemDataValues VALUES (?,?)", (2 * n, title))
    db.execute("INSERT INTO itemDataValues VALUES (?,?)", (2 * n + 1, f"{year}-03-01 3/{year}"))
    db.execute("INSERT INTO itemData VALUES (?,1,?)", (parent, 2 * n))
    db.execute("INSERT INTO itemData VALUES (?,2,?)", (parent, 2 * n + 1))
    for order, name in enumerate(authors):
        cursor = db.execute("INSERT INTO creators (firstName, lastName) VALUES ('X', ?)", (name,))
        db.execute("INSERT INTO itemCreators VALUES (?,?,?)", (parent, cursor.lastrowid, order))
    if collection:
        db.execute("INSERT INTO collectionItems VALUES (?,?)", (collection, parent))
    if deleted:
        db.execute("INSERT INTO deletedItems VALUES (?)", (parent,))
    return key if file else None


@pytest.fixture
def zotero_dir(tmp_path):
    data = tmp_path / "Zotero"
    data.mkdir()
    db = sqlite3.connect(data / "zotero.sqlite")
    db.executescript(SCHEMA)
    keys = [
        add_paper(db, 1, "AAAA1111", "Graph SLAM: a [survey]", 2020, ["Grisetti", "Kümmerle", "Stachniss"], "2024-01-01 10:00:00", collection=1),
        add_paper(db, 2, "BBBB2222", "Information filters", 2006, ["Thrun"], "2024-06-01 10:00:00", collection=2),
        add_paper(db, 3, "CCCC3333", "Unrelated", 2019, ["Doe", "Roe"], "2025-01-01 10:00:00", collection=3),
        add_paper(db, 4, "DDDD4444", "Trashed", 2019, ["Gone"], "2025-02-01 10:00:00", deleted=True),
        add_paper(db, 5, "EEEE5555", "Group paper", 2021, ["Team"], "2025-03-01 10:00:00", library=2),
        add_paper(db, 6, "FFFF6666", "Not downloaded", 2022, ["Cloud"], "2025-04-01 10:00:00", file=False),
    ]
    db.commit()
    db.close()
    for key in filter(None, keys):
        (data / "storage" / key).mkdir(parents=True)
        (data / "storage" / key / "paper.pdf").write_bytes(b"%PDF-1.4 fake")
    return data


@pytest.fixture
def cfg(tmp_path, zotero_dir):
    return cfgmod.init_instance(
        tmp_path / "home",
        {"llm": "gemini-vertex", "embedding": "gemini-vertex", "parser": "legacy"},
        {"GOOGLE_CLOUD_PROJECT": "demo"},
        zotero_dir,
    )


class FakeClient:
    def __init__(self, fail_with=None):
        self.uploads, self.fail_with = [], fail_with

    def upload(self, path, name, content_type):
        if self.fail_with:
            raise LightRAGError(self.fail_with)
        self.uploads.append(name)
        return {"status": "success", "track_id": f"track-{len(self.uploads)}"}


# ----------------------------------------------------------------- zotero


def test_attachments_filters_and_metadata(zotero_dir):
    with ZoteroLibrary(zotero_dir) as library:
        user = library.attachments()
        assert [a.key for a in user] == ["FFFF6666", "CCCC3333", "BBBB2222", "AAAA1111"]  # newest first, no trash, no group
        assert [a.key for a in library.attachments(libraries=["*"])][1] == "EEEE5555"
        assert {a.key for a in library.attachments(collections=["slam"])} == {"AAAA1111", "BBBB2222"}  # sub-collection too
        assert [a.key for a in library.attachments(added_after="2025-01-01")] == ["FFFF6666", "CCCC3333"]
        with pytest.raises(ValueError):
            library.attachments(collections=["nope"])
    survey = next(a for a in user if a.key == "AAAA1111")
    assert survey.citation == "Grisetti et al. 2020" and survey.item_key == "PARENT01"
    assert survey.upload_name == "Grisetti et al. 2020 - Graph SLAM a survey (AAAA1111).pdf"
    assert next(a for a in user if a.key == "CCCC3333").citation == "Doe and Roe 2019"
    assert survey.exists and not next(a for a in user if a.key == "FFFF6666").exists


def test_zotero_database_is_never_modified(zotero_dir):
    before = (zotero_dir / "zotero.sqlite").read_bytes()
    with ZoteroLibrary(zotero_dir) as library:
        library.attachments(libraries=["*"])
    assert (zotero_dir / "zotero.sqlite").read_bytes() == before
    assert sorted(p.name for p in zotero_dir.iterdir()) == ["storage", "zotero.sqlite"]


# ----------------------------------------------------------------- config


def test_env_layers_and_rendering(cfg):
    env = cfg.lightrag_env()
    assert env["LLM_MODEL"] == "gemini-4-carbon" and env["EMBEDDING_MODEL"] == "gemini-embedding-001"
    assert env["MAX_ASYNC_LLM"] == "2"  # the llm profile overrides base.env
    assert env["GOOGLE_CLOUD_PROJECT"] == "demo" and env["INPUT_DIR"] == str(cfg.home / "inputs")
    assert cfg.missing_required() == [] and cfg.base_url == "http://127.0.0.1:9621"

    cfg.secrets_file.write_text("LIGHTRAG_API_KEY=s3cret\n")
    cfg.env["LLM_MODEL"] = "some-other-model"
    rendered = cfg.render_env().read_text()
    assert "LLM_MODEL=some-other-model" in rendered and rendered.count("LLM_MODEL=") == 1
    assert """GEMINI_LLM_THINKING_CONFIG='{"thinking_level": "low"}'""" in rendered
    assert cfg.api_key == "s3cret" and oct(cfg.env_file.stat().st_mode)[-3:] == "600"
    # The generated file must read back to exactly the effective settings.
    assert cfgmod._parse_env(rendered) == cfg.lightrag_env()


def test_switching_profiles(cfg):
    cfgmod.set_profiles(cfg, {"llm": "claude", "parser": "mineru-local"})
    reloaded = Config.load(cfg.home)
    assert reloaded.profiles == {
        "llm": "claude",
        "embedding": "gemini-vertex",
        "parser": "mineru-local",
        "rerank": "none",
    }
    env = reloaded.lightrag_env()
    assert env["LLM_BINDING"] == "openai" and env["EMBEDDING_MODEL"] == "gemini-embedding-001"
    assert "mineru" in env["LIGHTRAG_PARSER"] and reloaded.env == {"GOOGLE_CLOUD_PROJECT": "demo"}
    # The claude profile takes its key from the `ant` CLI login by default.
    assert env["LLM_BINDING_API_KEY"] == "ant:" and reloaded.missing_required() == []
    assert reloaded.ant_references() == {"LLM_BINDING_API_KEY": ""}
    with pytest.raises(ConfigError):
        cfgmod.set_profiles(cfg, {"llm": "does-not-exist"})


def test_paper_extraction_prompt_loads_through_lightrag(cfg, monkeypatch):
    from lightrag.prompt import PROMPTS, resolve_entity_extraction_prompt_profile

    env = cfg.lightrag_env()
    assert env["ENTITY_TYPE_PROMPT_FILE"] == "zotero-papers.yml"
    assert (Path(env["PROMPT_DIR"]) / "entity_type" / "zotero-papers.yml").is_file()
    monkeypatch.setenv("PROMPT_DIR", env["PROMPT_DIR"])
    addon = {"entity_type_prompt_file": env["ENTITY_TYPE_PROMPT_FILE"]}
    for use_json in (False, True):  # claude profile: text; the others: JSON
        profile = resolve_entity_extraction_prompt_profile(addon, use_json)
        assert "Never name an entity only by an in-document label" in profile["entity_types_guidance"]
        assert "Never name an entity by a citation number" in profile["entity_types_guidance"]
        assert "- Method: Procedures, techniques, algorithms, computational approaches" in profile["entity_types_guidance"]
        assert "- Result: An empirical finding a paper reports" in profile["entity_types_guidance"]
        assert "formal statements: theorems, lemmas, propositions, corollaries" in profile["entity_types_guidance"]
        assert "- Dataset: A named collection of data" in profile["entity_types_guidance"]
    # The format templates are LightRAG's own, unchanged.
    assert profile["entity_extraction_examples"] == [e.rstrip() for e in PROMPTS["entity_extraction_examples"]]
    assert profile["entity_extraction_json_examples"] == [e.rstrip() for e in PROMPTS["entity_extraction_json_examples"]]


def test_reranker_profiles_and_older_config_files(cfg):
    env = cfg.lightrag_env()
    assert env["RERANK_BINDING"] == "null" and env["RERANK_BY_DEFAULT"] == "false"
    # A config.toml written before the rerank kind existed: default, then switchable.
    text = cfg.config_file.read_text()
    cfg.config_file.write_text(text.replace('rerank = "none"\n', ""))
    old = Config.load(cfg.home)
    assert old.profiles["rerank"] == "none"
    cfgmod.set_profiles(old, {"rerank": "llama-cpp"})
    env = Config.load(cfg.home).lightrag_env()
    assert env["RERANK_BINDING"] == "cohere" and env["RERANK_BINDING_HOST"].endswith("/v1/rerank")
    assert env["RERANK_BY_DEFAULT"] == "true"


def test_ant_credentials(cfg, monkeypatch):
    calls = []

    def fake_token(profile=""):
        calls.append(profile)
        return f"tok-{profile or 'active'}", {"": 2000.0, "work": 1000.0}[profile]

    monkeypatch.setattr(cfgmod, "ant_access_token", fake_token)
    assert cfg.resolve_ant_credentials() == ({}, None)  # no `ant:` setting, no call
    cfg.env.update(LLM_BINDING_API_KEY="ant:", VLM_LLM_BINDING_API_KEY="ant:", EMBEDDING_BINDING_API_KEY="ant:work")
    resolved, expires = cfg.resolve_ant_credentials()
    assert resolved == {
        "LLM_BINDING_API_KEY": "tok-active",
        "VLM_LLM_BINDING_API_KEY": "tok-active",
        "EMBEDDING_BINDING_API_KEY": "tok-work",
    }
    assert expires == 1000.0 and sorted(calls) == ["", "work"]  # one call per ant profile
    # The reference, not the token, is what lands in the generated .env.
    assert "tok-" not in cfg.render_env().read_text()
    # A literal key in secrets.env replaces the profile's reference.
    del cfg.env["LLM_BINDING_API_KEY"]
    cfgmod.set_profiles(cfg, {"llm": "claude"})
    assert cfg.ant_references()["LLM_BINDING_API_KEY"] == ""
    cfg.secrets_file.write_text("LLM_BINDING_API_KEY=sk-ant-api-test\n")
    assert "LLM_BINDING_API_KEY" not in cfg.ant_references()


def test_server_renews_ant_tokens_in_place(tmp_path, monkeypatch):
    import asyncio
    import json
    import time

    from zotero_lightrag import server

    now = time.time()
    issued = {"": ("tok-1", now + 8 * 3600)}  # what `ant auth print-credentials` would answer
    fetches = []

    def fetch(profile):
        fetches.append(profile)
        if isinstance(issued[profile], Exception):
            raise issued[profile]
        return issued[profile]

    expiry_file = tmp_path / "server.token-expires"
    env = {
        "ZOTRAG_ANT_REFS": json.dumps({"LLM_BINDING_API_KEY": ""}),
        "ZOTRAG_ANT_EXPIRES": str(int(now + 8 * 3600)),
        "ZOTRAG_TOKEN_EXPIRY_FILE": str(expiry_file),
        "LLM_BINDING_API_KEY": "tok-1",
    }
    assert server.AntTokens.from_env({}) is None  # no `ant:` setting: nothing to wrap
    tokens = server.AntTokens.from_env(env)
    tokens._fetch = fetch

    calls, rejected = [], set()

    async def complete(model, prompt, **kwargs):
        calls.append(kwargs["api_key"])
        if kwargs["api_key"] in rejected:
            raise type("AuthenticationError", (Exception,), {"status_code": 401})("Error code: 401")
        return "ok"

    wrapped = server.renew_ant_tokens(complete, tokens)

    def ask(api_key="tok-1"):
        calls.clear()
        return asyncio.run(wrapped("model", "p", api_key=api_key))

    # Far from expiry: the token is used as is, `ant` is not asked.
    assert ask() == "ok" and calls == ["tok-1"] and fetches == []
    # Other keys (another provider, an API key) pass through untouched.
    assert ask("sk-other") == "ok" and calls == ["sk-other"] and fetches == []
    # Close to expiry: renewed first, recorded, and the role's old token still maps.
    tokens._current[""] = ("tok-1", now + 60)
    issued[""] = ("tok-2", now + 8 * 3600)
    assert ask() == "ok" and calls == ["tok-2"] and expiry_file.read_text() == str(int(now + 8 * 3600))
    # A 401 forces a renewal and one retry.
    rejected.add("tok-2")
    issued[""] = ("tok-3", now + 9 * 3600)
    assert ask() == "ok" and calls == ["tok-2", "tok-3"]
    # When `ant` has nothing newer, the 401 surfaces and `ant` is left alone for a while.
    rejected.add("tok-3")
    with pytest.raises(Exception, match="401"):
        ask()
    count = len(fetches)
    with pytest.raises(Exception, match="401"):
        ask()
    assert len(fetches) == count
    # A broken login is logged, not raised from the renewal itself.
    tokens._next_try.clear()
    issued[""] = ConfigError("No `ant` credentials")
    with pytest.raises(Exception, match="401"):
        ask()


def test_every_builtin_profile_parses(cfg):
    for kind, names in cfgmod.available_profiles().items():
        assert names
        for name in names:
            assert cfgmod._parse_env(cfgmod.read_profile(kind, name)), f"{kind}/{name} is empty"


def test_instance_profile_shadows_builtin(cfg):
    custom = cfg.home / "profiles" / "llm" / "mylab.env"
    custom.parent.mkdir(parents=True)
    custom.write_text("LLM_BINDING=openai\nLLM_MODEL=lab-model\n")
    cfgmod.set_profiles(cfg, {"llm": "mylab"})
    assert Config.load(cfg.home).lightrag_env()["LLM_MODEL"] == "lab-model"


# ------------------------------------------------------------------- sync


def test_sync_uploads_only_new_documents_up_to_the_limit(cfg):
    state, client = State(cfg.state_file), FakeClient()
    first = syncmod.sync(cfg, state, client, limit=2)
    # FFFF6666 has no local file: reported, not uploaded, not counted against the limit.
    assert [a.key for a in first.uploaded] == ["CCCC3333", "BBBB2222"] and [a.key for a in first.missing] == ["FFFF6666"]
    assert first.candidates == 4 and first.remaining == 1
    second = syncmod.sync(cfg, state, client, limit=2)
    assert [a.key for a in second.uploaded] == ["AAAA1111"]
    assert syncmod.sync(cfg, state, client, limit=2).uploaded == []
    assert len(client.uploads) == 3 and state.counts() == {"uploaded": 3}


def test_dry_run_and_item_selection(cfg):
    state, client = State(cfg.state_file), FakeClient()
    assert len(syncmod.sync(cfg, state, None, dry_run=True).uploaded) == 3 and state.counts() == {}
    picked = syncmod.sync(cfg, state, client, items=["PARENT01"])
    assert [a.key for a in picked.uploaded] == ["AAAA1111"]


def test_baseline_then_only_future_additions(cfg, zotero_dir):
    state, client = State(cfg.state_file), FakeClient()
    assert len(syncmod.sync(cfg, state, None, mark_skipped=True).skipped) == 4
    assert syncmod.sync(cfg, state, client).uploaded == [] and state.counts() == {SKIPPED: 4}
    db = sqlite3.connect(zotero_dir / "zotero.sqlite")
    key = add_paper(db, 7, "GGGG7777", "Fresh paper", 2026, ["New"], "2026-11-01 09:00:00")
    db.commit()
    (zotero_dir / "storage" / key).mkdir()
    (zotero_dir / "storage" / key / "paper.pdf").write_bytes(b"%PDF")
    assert [a.key for a in syncmod.sync(cfg, state, client).uploaded] == ["GGGG7777"]


def test_upload_failures(cfg):
    state = State(cfg.state_file)
    down = syncmod.sync(cfg, state, FakeClient("LightRAG server not reachable at http://x"))
    assert len(down.failed) == 1 and state.counts() == {}  # stops at once, nothing recorded
    adopted = syncmod.sync(cfg, state, FakeClient("POST /documents/upload -> HTTP 409: Document storage already contains x"))
    assert len(adopted.uploaded) == 3 and adopted.failed == []


def test_state_mirrors_lightrag_status_and_detects_removals(cfg, zotero_dir):
    state, client = State(cfg.state_file), FakeClient()
    syncmod.sync(cfg, state, client)
    name = state.rows()[0]["name"]
    state.refresh([{"file_path": name, "status": "FAILED", "id": "doc-1", "error_msg": "429 RESOURCE_EXHAUSTED"}])
    row = state.by_name(name)
    assert (row["status"], row["doc_id"], row["error"]) == ("failed", "doc-1", "429 RESOURCE_EXHAUSTED")
    assert [r["name"] for r in state.rows("failed")] == [name]

    db = sqlite3.connect(zotero_dir / "zotero.sqlite")
    db.execute("INSERT INTO deletedItems VALUES (20)")  # trash the parent of BBBB2222
    db.commit()
    assert [r["attachment_key"] for r in syncmod.removed_from_zotero(cfg, state)] == ["BBBB2222"]


SPEND_CAP = (
    "Failed to persist pre-rebuild changes: NanoVectorDBStorage[chunks] index flush failed: 403 PERMISSION_DENIED."
    " {'error': {'code': 403, 'message': 'Spend cap breached for project: projects/1 for service:"
    " aiplatform.googleapis.com.', 'status': 'PERMISSION_DENIED'}}"
)


def test_only_provider_failures_count_as_retryable(cfg):
    state, client = State(cfg.state_file), FakeClient()
    syncmod.sync(cfg, state, client)
    names = [row["name"] for row in state.rows()]
    errors = [
        "C[2/36]: doc-6ed89e437830a9fb7463: ClientError: 429 RESOURCE_EXHAUSTED. {'error': ...}",
        SPEND_CAP,
        "doc-a429b503c: File parsing failed: no text could be extracted",  # hex id, permanent error
    ]
    client.documents = lambda: [
        {"file_path": name, "status": "FAILED", "id": f"doc-{i}", "error_msg": error}
        for i, (name, error) in enumerate(zip(names, errors))
    ]
    failed = syncmod.retryable_failures(state, client)
    assert [row["name"] for row in failed] == names[:2]
    assert [row["name"] for row in syncmod.account_refusals(failed)] == names[1:2]


@pytest.mark.parametrize(
    "error",
    [
        SPEND_CAP,
        "C[3/9]: doc-1f: Error code: 400 - {'type': 'invalid_request_error', 'message': 'Your credit balance is too low'}",
        "C[1/4]: doc-2e: Error code: 402 - {'error': {'message': 'Insufficient credits'}}",
        "C[1/4]: doc-2e: PermissionDeniedError: Error code: 403 - {'error': {'code': 'billing_not_active'}}",
        "C[5/7]: doc-3d: AccessDeniedException: You don't have access to the model with the specified model ID",
        "C[5/7]: doc-3d: You exceeded your current quota, please check your plan and billing details",
        "C[2/8]: doc-4c: Error code: 401 - Unauthorized",
    ],
)
def test_account_refusals_are_recognised_whatever_the_provider(error):
    assert syncmod.ACCOUNT.search(error)


@pytest.mark.parametrize(
    "error",
    [
        "Identical content already exists under another filename. Original doc_id: doc-d42c38502916",
        """MinerU local task submission for 'x.pdf' failed: HTTP 400 {"detail": "Unsupported file type: html"}""",
        "C[2/403]: doc-a403b402c: File parsing failed: no text could be extracted",  # chunk counter, hex id
    ],
)
def test_broken_documents_are_not_account_refusals(error):
    assert not syncmod.ACCOUNT.search(error) and not syncmod.TRANSIENT.search(error)


def test_retry_wait_requeues_documents_refused_by_a_spending_cap(cfg, monkeypatch):
    from typer.testing import CliRunner

    from zotero_lightrag import cli

    state = State(cfg.state_file)
    syncmod.sync(cfg, state, FakeClient())
    names = [row["name"] for row in state.rows()]

    class Server(FakeClient):
        requeued = 0

        def pipeline_status(self):
            return {"busy": False}

        def active_documents(self):
            return 0

        def documents(self):
            done = self.requeued >= 2  # the cap is raised before the second round
            return [
                {"file_path": n, "id": n, "status": "PROCESSED" if done else "FAILED",
                 "error_msg": "" if done else SPEND_CAP}
                for n in names
            ]

        def reprocess_failed(self):
            Server.requeued += 1
            return {"message": "ok"}

    monkeypatch.setattr(cli, "Client", lambda cfg: Server())
    monkeypatch.setattr(cli.time, "sleep", lambda seconds: None)
    result = CliRunner().invoke(cli.app, ["--home", str(cfg.home), "retry", "--wait", "--interval", "10"])
    assert result.exit_code == 0, result.output
    assert Server.requeued == 2 and "No retryable documents left" in result.output
    assert "refused by the provider account" in " ".join(result.output.split())  # shown while still capped
    assert {row["status"] for row in State(cfg.state_file).rows()} == {"processed"}


def test_retry_wait_requeues_until_rate_limited_documents_are_done(cfg, monkeypatch):
    from typer.testing import CliRunner

    from zotero_lightrag import cli

    state = State(cfg.state_file)
    syncmod.sync(cfg, state, FakeClient())
    names = [row["name"] for row in state.rows()]

    class Server(FakeClient):
        requeued = 0

        def pipeline_status(self):
            return {"busy": False}

        def active_documents(self):
            return 0

        def documents(self):
            done = self.requeued >= 2  # the provider recovers on the second round
            return [
                {"file_path": n, "id": n, "status": "PROCESSED" if done else "FAILED",
                 "error_msg": "" if done else "429 RESOURCE_EXHAUSTED"}
                for n in names
            ]

        def reprocess_failed(self):
            Server.requeued += 1
            return {"message": "ok"}

    sleeps = []
    monkeypatch.setattr(cli, "Client", lambda cfg: Server())
    monkeypatch.setattr(cli.time, "sleep", sleeps.append)
    result = CliRunner().invoke(cli.app, ["--home", str(cfg.home), "retry", "--wait", "--interval", "10"])
    assert result.exit_code == 0, result.output
    assert Server.requeued == 2 and "No retryable documents left" in result.output
    assert "refused by the provider account" not in " ".join(result.output.split())
    assert 20 in sleeps  # backed off after a round that made no progress
    assert {row["status"] for row in State(cfg.state_file).rows()} == {"processed"}


def test_empty_model_output_is_worth_another_attempt():
    assert syncmod.TRANSIENT.search("C[1/8]: doc-43438bd7: Received empty content from Gemini API (finish_reason=STOP)")
    assert not syncmod.TRANSIENT.search("Identical content already exists under another filename. Original doc_id: doc-d42c38502916")


def test_reingest_replaces_the_documents_parsed_under_older_rules(cfg, monkeypatch):
    from typer.testing import CliRunner

    from zotero_lightrag import cli

    state = State(cfg.state_file)
    syncmod.sync(cfg, state, FakeClient())
    old, cancelled, current = [row["name"] for row in state.rows()]

    class Server(FakeClient):
        """LightRAG now analysing equations (`eP`); two documents went in before that."""

        docs = {old: ("PROCESSED", "P"), cancelled: ("FAILED", "P"), current: ("PROCESSED", "eP")}
        deleted, uploads = [], []

        def __init__(self):
            self.fail_with = None

        def health(self):
            return {"configuration": {"parser_routing": "*:mineru-eP,*:legacy-R"}}

        def documents(self):
            return [
                {"file_path": n, "id": f"id-{n}", "status": status, "error_msg": "",
                 "metadata": {"parse_engine": "mineru", "process_options": options}}
                for n, (status, options) in self.docs.items()
            ]

        def pipeline_status(self):
            return {"busy": False}

        def delete_documents(self, doc_ids):
            Server.deleted += doc_ids
            Server.docs = {n: o for n, o in self.docs.items() if f"id-{n}" not in doc_ids}
            return {"status": "deletion_started"}

    monkeypatch.setattr(cli, "Client", lambda cfg: Server())
    listed = CliRunner().invoke(cli.app, ["--home", str(cfg.home), "reingest"])
    assert listed.exit_code == 0, listed.output
    assert "2 processed or failed documents predate" in listed.output and not Server.deleted  # nothing without --yes

    cfg.pause_file.touch()  # paused: the cancelled document must start over, not resume
    done = CliRunner().invoke(cli.app, ["--home", str(cfg.home), "reingest", "--yes"])
    assert done.exit_code == 0, done.output
    assert Server.deleted == [f"id-{old}", f"id-{cancelled}"] and Server.uploads == [old, cancelled]
    assert {State(cfg.state_file).by_name(n)["status"] for n in (old, cancelled)} == {"uploaded"}
    assert State(cfg.state_file).by_name(current)["status"] == "processed"


def test_backup_restores_a_working_instance_in_another_directory(cfg, zotero_dir, tmp_path):
    import json
    import os

    from lightrag.utils_pipeline import sidecar_blocks_path, sidecar_uri_for
    from typer.testing import CliRunner

    from zotero_lightrag import cli

    state = State(cfg.state_file)
    syncmod.sync(cfg, state, FakeClient())
    state.close()
    cfg.secrets_file.write_text("LLM_BINDING_API_KEY=sk-secret\n")
    (cfg.home / "profiles" / "llm").mkdir(parents=True)
    (cfg.home / "profiles" / "llm" / "mine.env").write_text("# mine\nLLM_MODEL=mine\n")
    cfg.log_file.write_text("old log\n")
    # What LightRAG keeps: a parsed document under inputs/, and its absolute location in the storage.
    parsed = cfg.home / "inputs" / "__parsed__" / "Thrun 2006 - Filters (BBBB2222).pdf.parsed"
    parsed.mkdir(parents=True)
    (parsed / "paper.blocks.jsonl").write_text("{}\n")
    storage = cfg.home / "rag_storage"
    storage.mkdir()
    (storage / "graph_chunk_entity_relation.graphml").write_text("<graphml/>")
    full_docs = {"doc-1": {"content": "", "sidecar_location": sidecar_uri_for(parsed)}, "doc-2": {"content": "text"}}
    (storage / "kv_store_full_docs.json").write_text(json.dumps(full_docs))

    archive, other = tmp_path / "instance.tar.gz", tmp_path / "other pc" / "home"
    cfg.pid_file.write_text(str(os.getpid()))  # a running server
    refused = CliRunner().invoke(cli.app, ["--home", str(cfg.home), "backup", str(archive)])
    assert refused.exit_code != 0 and not archive.exists()
    cfg.pid_file.unlink()
    saved = CliRunner().invoke(cli.app, ["--home", str(cfg.home), "backup", str(archive)])
    assert saved.exit_code == 0, saved.output

    new_zotero = tmp_path / "other pc" / "Zotero"
    new_zotero.parent.mkdir()
    zotero_dir.rename(new_zotero)
    restored = CliRunner().invoke(cli.app, ["--home", str(other), "restore", str(archive), "--zotero-dir", str(new_zotero)])
    assert restored.exit_code == 0, restored.output

    moved = Config.load(other)
    assert moved.zotero_dir == new_zotero and moved.profiles == cfg.profiles
    env = cfgmod._parse_env(moved.env_file.read_text())
    assert env["WORKING_DIR"] == str(other / "rag_storage") and env["LLM_BINDING_API_KEY"] == "sk-secret"
    assert cfgmod.read_profile("llm", "mine", other) == "# mine\nLLM_MODEL=mine\n"
    assert not moved.log_file.exists()
    assert (other / "rag_storage" / "graph_chunk_entity_relation.graphml").read_text() == "<graphml/>"
    assert [tuple(row) for row in State(moved.state_file).rows()] == [tuple(row) for row in State(cfg.state_file).rows()]
    # Nothing is uploaded twice: only the document that never had a local file is still new.
    assert [a.key for a in syncmod.new_attachments(moved, State(moved.state_file))] == ["FFFF6666"]
    docs = json.loads((other / "rag_storage" / "kv_store_full_docs.json").read_text())
    # LightRAG itself finds the parsed document, in the new place.
    assert sidecar_blocks_path(docs["doc-1"]["sidecar_location"]) == str(
        other / "inputs" / "__parsed__" / parsed.name / "paper.blocks.jsonl"
    )
    assert docs["doc-2"] == {"content": "text"}

    again = CliRunner().invoke(cli.app, ["--home", str(other), "restore", str(archive)])
    assert again.exit_code != 0 and "not empty" in str(again.exception)


def test_config_set(cfg):
    before = cfg.config_file.read_text()
    cfgmod.set_env(cfg, {"MAX_GLEANING": "0", "EXTRACT_LLM_MODEL": "qwen3:14b", "GOOGLE_CLOUD_PROJECT": "other"})
    reloaded = Config.load(cfg.home)
    assert reloaded.env == {"GOOGLE_CLOUD_PROJECT": "other", "MAX_GLEANING": "0", "EXTRACT_LLM_MODEL": "qwen3:14b"}
    assert reloaded.lightrag_env()["MAX_GLEANING"] == "0" and cfg.env == reloaded.env
    text = cfg.config_file.read_text()
    assert text.count("GOOGLE_CLOUD_PROJECT") == 1  # replaced in place, not appended
    # Comments and the other tables survive.
    assert [l for l in before.splitlines() if l.startswith("#")] == [l for l in text.splitlines() if l.startswith("#")]
    assert reloaded.profiles == cfg.profiles and reloaded.sync_limit == cfg.sync_limit
    # Values that need quoting, and removal (of a missing key too).
    cfgmod.set_env(cfg, {"WEBUI_TITLE": 'My "graph" \\ notes', "MAX_GLEANING": None, "NOT_THERE": None})
    reloaded = Config.load(cfg.home)
    assert reloaded.env["WEBUI_TITLE"] == 'My "graph" \\ notes' and "MAX_GLEANING" not in reloaded.env
    with pytest.raises(ConfigError):
        cfgmod.set_env(cfg, {"BAD KEY": "1"})


def test_embedding_mismatch(cfg):
    import json

    assert cfgmod.embedding_mismatch(cfg) is None  # nothing recorded yet
    storage = cfg.home / "rag_storage"
    storage.mkdir()
    rows = {
        f"$default/embedding/{target}": {"value": {"model": "gemini-embedding-001", "dim": 1536, "origin": "empty"}}
        for target in cfgmod.EMBEDDING_TARGETS
    }
    (storage / "kv_workspace_config.json").write_text(json.dumps(rows))
    assert cfgmod.embedding_mismatch(cfg) is None  # what the gemini-vertex profile configures
    cfgmod.set_env(cfg, {"EMBEDDING_DIM": "768"})
    assert "dim 1536" in cfgmod.embedding_mismatch(cfg)
    cfgmod.set_env(cfg, {"EMBEDDING_DIM": None})
    cfgmod.set_profiles(cfg, {"embedding": "ollama"})
    assert "gemini-embedding-001" in cfgmod.embedding_mismatch(cfg) and "bge-m3" in cfgmod.embedding_mismatch(cfg)


# ---------------------------------------------------- server.py wrapper


def test_json_object_rejected_by_the_endpoint_is_retried_without_it(monkeypatch):
    import asyncio

    from zotero_lightrag import server

    monkeypatch.setattr(server, "_refused", set())

    class Rejected(Exception):
        status_code = 400

        def __str__(self):
            return "Error code: 400 - response_format.type: Input should be 'json_schema'"

    calls = []

    async def complete(model, prompt, **kwargs):
        calls.append(kwargs)
        if kwargs.get("base_url") == "https://strict" and "response_format" in kwargs:
            raise Rejected()
        if prompt == "broken":
            raise ValueError("something else")
        return "{}"

    wrapped = server.tolerate_json_object_rejection(complete)
    json_object = {"type": "json_object"}

    def ask(prompt="p", **kwargs):
        calls.clear()
        return asyncio.run(wrapped("model", prompt, **kwargs))

    # Rejected once, repeated without the constraint; other arguments are kept.
    assert ask(base_url="https://strict", response_format=json_object, image_inputs=["img"]) == "{}"
    assert [("response_format" in c, c["image_inputs"]) for c in calls] == [(True, ["img"]), (False, ["img"])]
    # From then on that host is not asked again.
    ask(base_url="https://strict", response_format=json_object)
    assert calls == [{"base_url": "https://strict"}]
    # A host that accepts json_object keeps getting it.
    ask(base_url="https://lenient", response_format=json_object)
    assert calls == [{"base_url": "https://lenient", "response_format": json_object}]
    # Any other failure is not swallowed.
    with pytest.raises(ValueError):
        ask("broken", base_url="https://lenient", response_format=json_object)


# -------------------------------------------------------------------- mcp


def test_mcp_errors_carry_their_cause_from_the_server_log(tmp_path):
    from zotero_lightrag import mcp

    log = tmp_path / "server.log"
    log.write_text(
        "INFO: something\n"
        "ERROR: Error processing data query: Error code: 401 - OAuth access token has expired.\n"
        "Traceback (most recent call last):\n"
        '  File "x.py", line 1, in f\n'
        "openai.AuthenticationError: Error code: 401\n"
        "ERROR: Returning HTTP 500 to client [error_id=574ded4ce0dc] (AuthenticationError)\n"
        "ERROR: Error processing query: Error code: 400 - You have reached your specified API usage limits.\n"
        "ERROR: Returning HTTP 500 to client [error_id=506a7af605f5] (BadRequestError)\n"
    )
    body = '{"detail": "Internal server error (error_id: %s)"}'
    auth = mcp.explain_error(body % "574ded4ce0dc", log, "/query/data")
    assert "401 - OAuth access token has expired" in auth and "ant auth login" in auth
    assert "hl_keywords and ll_keywords" in auth
    cap = mcp.explain_error(body % "506a7af605f5", log, "/query")
    assert "usage limits" in cap and "waiting will not help" in cap and "retrieve_context" in cap
    assert mcp.explain_error(body % "000000000000", log) is None  # not in the log
    assert mcp.explain_error('{"detail": "Not found"}', log) is None  # no error id
    assert mcp.explain_error(body % "574ded4ce0dc", tmp_path / "missing.log") is None


def test_skill_install_never_clobbers(tmp_path):
    from zotero_lightrag import mcp

    message = mcp.install_skill("project", tmp_path)
    skill = tmp_path / ".claude" / "skills" / "zotero-lightrag" / "SKILL.md"
    assert "Installed" in message and skill.read_text().startswith("---\nname: zotero-lightrag\n")
    assert "up to date" in mcp.install_skill("project", tmp_path)
    skill.write_text("my own edits")
    with pytest.raises(LightRAGError, match="--force"):
        mcp.install_skill("project", tmp_path)
    assert skill.read_text() == "my own edits"
    mcp.install_skill("project", tmp_path, force=True)
    assert skill.read_text().startswith("---\nname: zotero-lightrag\n")
