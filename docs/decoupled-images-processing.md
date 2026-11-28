# Plan: ingest without figure analysis, add it later with `zotrag images`

Status: **not implemented**. Written 2026-11-28 against LightRAG 1.5.8. The
statements about LightRAG below come from reading its source, not from a run;
the verification section says how to confirm them before relying on them.

## Context

Figure analysis is the expensive, optional part of the full MinerU pipeline: one
vision-model call per figure plus an extraction pass over each description.
The goal is to ingest the library with the full MinerU parse but analyse only
text, tables and equations, and to add figure analysis afterwards, to all or
some documents, with a new CLI command.

What the LightRAG source says:

- **Text + tables + equations without images is supported as is**: parser
  options `te` without `i` (`*:mineru-teP(drop_rf)`). Tables and equations are
  analysed by the extraction model and do not depend on the VLM.
- **MinerU extracts figures regardless of the letters.** Every parse leaves, in
  `inputs/__parsed__/`, a raw bundle (`<name>.mineru_raw/`) and a sidecar
  (`<name>.parsed/` with `drawings.json` and the image files). The bundle
  cache key does not include `i/t/e`.
- **There is no "analyse images later" operation** in LightRAG: no endpoint,
  no public method, and a PROCESSED document cannot be sent back to the
  analysing stage. The supported route is delete + upload again:
  - delete with `delete_file=false` keeps the bundle, so MinerU is not called;
  - the LLM cache is kept, and adding `i` does not change the text chunks
    (figure results become separate chunks), so text extraction and
    table/equation analysis are answered from the cache;
  - new cost: one VLM call per figure + extraction of each figure chunk, plus
    LightRAG re-merging that document's entities (some summary calls).
- **Per-document options exist**: uploading `name.[-iteP].pdf` applies those
  options to that file only, and LightRAG stores it as `name.pdf` (same
  document id, same name in citations, same bundle directory).

So `zotrag images` = for the chosen documents, delete (keeping parse files),
upload again under a file-name hint that adds `i`. The server's rules stay
image-free, so new documents keep ingesting without figures.

Not chosen: analysing figures in zotrag itself and inserting the text (would
duplicate LightRAG's prompts and lose its figure entities), and editing
LightRAG's storage files to flip a document's options (unsupported).

Available today, without any of the code below: ingesting without figure
analysis only needs the rule change, e.g.

```bash
zotrag config set 'LIGHTRAG_PARSER=*:native-teP,*:mineru-teP(drop_rf),*:legacy-R'
zotrag server restart
```

What is missing until this plan is implemented is the cheap way back:
switching the rules to `ite` later and running `zotrag reingest` works, but
re-parses every PDF with MinerU, because `reingest` deletes the parse files.

## Where things are in LightRAG (for whoever implements this)

Paths are relative to `site-packages/lightrag/`.

| Fact | Where |
| --- | --- |
| Option letters (`i t e ! F R V P C`) | `constants.py:493-535`, `parser/routing.py:150-241` |
| File-name hints, resolution order | `parser/routing.py:1505-1594` (`resolve_parser_directives`) |
| Hint stripped from the stored name | `parser/routing.py:1165` (`canonicalize_parser_hinted_basename`), `utils_pipeline.py:250` |
| MinerU always returns images | `parser/external/mineru/client.py:367-384` |
| Bundle cache validity (no `i/t/e`) | `parser/external/mineru/cache.py:278-418` |
| Sidecar files | `sidecar/writer.py:114-119`, drawing items `:657-683` |
| Figure analysis and its pre-filters | `pipeline.py:7275-7448` (`_analyze_drawing`) |
| Figure chunks and figure entities | `pipeline.py:8070-8342`, `operate.py:4384-4461` |
| "Toggling options later does not require re-parsing" | `pipeline.py:6890-6894` |
| `delete_file` / `delete_llm_cache` defaults (both false) | `api/routers/document_routes.py:1070-1079` |
| Parse files removed only with `delete_file=True` | `api/routers/document_routes.py:2213-2227, 2322-2412` |
| Upload refuses an existing name (409) | `api/routers/document_routes.py:5520-5550` |
| Extraction cache key (chunk text + prompt + model identity) | `utils.py:6032-6048`, `operate.py:4630-4748` |
| `VLM_PROCESS_ENABLE` off with `i` present fails the document | `pipeline.py:7319-7324` |

## Changes

### 1. Parser profile `mineru-local-noimages`
New `src/zotero_lightrag/profiles/parser/mineru-local-noimages.env`: same as
`mineru-local.env` but `LIGHTRAG_PARSER=*:native-teP,*:mineru-teP(drop_rf),*:legacy-R`.
Keeps `VLM_PROCESS_ENABLE=true`: it has no effect without `i`, and the hinted
uploads of `zotrag images` need it (with it off, a document with `i` fails).
Add a one-line pointer to it in `mineru-local.env`.

### 2. State: remember which documents carry figure analysis
`src/zotero_lightrag/state.py`: add column `images INTEGER NOT NULL DEFAULT 0`
(in `SCHEMA`, plus `ALTER TABLE ... ADD COLUMN` in `State.__init__` when
`PRAGMA table_info` lacks it); `record(..., images: bool = False)` writes it.
A flag, not a stored option string: the hint is recomputed from the current
rules each time, so later rule changes still reach these documents.

### 3. `src/zotero_lightrag/sync.py`
- `with_images(name, rules) -> str`: resolve the options the rules give `name`
  (`resolve_file_parser_directives`, already imported in `outdated`); if `i`
  is missing return `stem.[-i<options>].ext`, else `name` unchanged.
- `without_images(state, client) -> (rows, no_sidecar)`: processed documents
  whose `metadata.process_options` lacks `i` and whose
  `metadata.parse_format` is `lightrag` (they have a sidecar); documents parsed
  by `legacy` are counted separately (no figures were extracted: they need the
  MinerU profile and `zotrag reingest`).
- `figure_count(cfg, file_path) -> int | None`: number of entries in
  `INPUT_DIR/__parsed__/<file_path>.parsed/<stem>.drawings.json`, for the dry
  run (None when unreadable).
- `outdated()`: for rows with `images=1`, compare against
  `with_images(file_path, rules)` instead of the bare name, so `zotrag
  reingest` does not undo the figure analysis.
- `reingest(..., images: bool = False)`: upload under
  `with_images(upload_name, rules)` when `images` or the row already has the
  flag, and record it; when `images`, delete with `delete_file=False` and,
  after the deletion, remove the stale archived copy
  `INPUT_DIR/__parsed__/<name>` (best effort) so no duplicate PDF is left.

### 4. `src/zotero_lightrag/lightrag.py`
`Client.delete_documents` already takes `delete_file`; nothing to add.

### 5. `src/zotero_lightrag/cli.py`: `zotrag images`
Same shape as `reingest` (dry run by default, `--yes` to act):

```
zotrag images                      # list processed documents without figure analysis, figures per document
zotrag images --yes --limit 10     # add figure analysis to a batch
zotrag images --item KEY --yes     # one item
zotrag images --collection NAME    # only documents of a Zotero collection
```

- Refuses when ingestion is paused, when the server is down, or when
  `health.configuration.vlm_process_enable` is false (says how to turn it on).
- Calls `_renew(cfg, client)` first (the `ant` token).
- Dry run prints each document with its figure count and a total, stated as
  what it costs: about one VLM call per figure and one extraction per figure
  (two with gleaning); text, tables and equations come from the LLM cache as
  long as the extraction model and chunking settings are unchanged.
- `--collection` filters by the attachment keys from
  `ZoteroLibrary.attachments(cfg.libraries, collections, cfg.content_types)`.

### 6. Tests (`tests/test_core.py`, following `test_reingest_replaces_...`)
- state migration: an old database without the column opens and reads `images=0`.
- `with_images`: adds `i` under `te` rules, leaves a name alone under `ite` rules.
- `zotrag images`: dry run lists only processed MinerU documents without `i`
  and deletes nothing; `--yes` deletes with `delete_file=False`, uploads the
  hinted name, sets `images=1`.
- `outdated` no longer lists a document with `images=1` under `te` rules, and
  `reingest` re-uploads it with the hint.

### 7. README
"PDF parsing": the new profile, what is kept on disk, the `zotrag images`
workflow and its cost, and the caveat that changing the extraction model
between ingestion and `zotrag images` forfeits the cache. Commands table row.

## Verification

1. `pytest` (the existing suite plus the new tests).
2. End to end on a scratch instance (`ZOTRAG_HOME` pointing at a temporary
   directory, a spare `PORT`), since the claims above come from reading the
   source:
   - MinerU service running (`scripts/setup-mineru.sh start`); parser
     `mineru-local-noimages`; a cheap LLM for this test (e.g.
     `LLM_MODEL=claude-haiku-5-5`); any working embedding provider.
   - `zotrag sync --item <one short paper with figures>`: document PROCESSED
     with options `teP`, `drawings.json` present with no analysis results.
   - `zotrag images` lists it with its figure count; `--yes` re-ingests it.
   - Check in `zotrag server logs` and the API: "raw cache hit" (no MinerU
     call), LLM cache hits for the text chunks, `process_options` now
     containing `i`, `mm_chunks` > 0, figure descriptions written into
     `drawings.json`, a query that only a figure can answer.
   - `zotrag reingest` (dry run) lists nothing; no duplicate PDF in
     `inputs/__parsed__/`.
   - If a claim fails (e.g. the hinted upload misses the bundle cache), stop
     and rethink rather than work around it.
3. Record the LLM calls for the test document before and after `images`, so
   the per-figure cost estimate in the README is a measured one.
