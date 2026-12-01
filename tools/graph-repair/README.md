# graph-repair: qualified names for paper-relative entities

LightRAG identifies an entity by its name. In papers, the names "Theorem 2", "Lemma 4", "Eq. (7)", "Figure 5"
or "Table II" recur everywhere. An entity named only by such a label therefore collects unrelated results from
every paper that uses the label.

In this library, before the repair:

| What | Count |
|---|---|
| Label-only entities | 422 |
| ... spanning several papers | 130 |
| Largest merge | "Figure 5": 23 papers, from embryo saliency maps to ocean-wave radar |
| Paper pairs linked only through such nodes | 205 |

These nodes cost retrieval in three ways:
- **False paths.** Graph traversal can travel embryo → Figure 5 → ocean waves.
- **Hub boost.** LightRAG ranks relations by node degree, so these hubs win the context budget.
- **Diluted vectors.** Their embedding averages unrelated topics.

This directory repairs an existing graph from outside LightRAG. Each paper's part of such an entity becomes an
entity of its own, named by what it states or shows:

```
Approximate Sparsity Of Marginalized SLAM Information Matrix (Frese 2005, Theorem 2)
Exponential Decay Of Landmark Coupling Terms With Pose Distance (Frese 2005, Lemma 4)
Gravity Sensitivity Unobservable Under Constant IMU-Frame Acceleration Component (Yang et al. 2023, Lemma 4)
```

New extractions avoid the problem through zotrag's extraction prompt profile
(`src/zotero_lightrag/prompts/entity_type/zotero-papers.yml`, LightRAG's `ENTITY_TYPE_PROMPT_FILE`).

## What counts as a bad name

`common.classify()` recognizes six kinds. Each is a name any paper could use, so it either already merges
papers or will merge the next one:

| Kind | Examples | How it is repaired (NAMING.md) |
|---|---|---|
| `label` | Theorem 2, Lemma 4, Eq. (7), Figure 5, Table II, Figures 12–14 | One entity per paper: `<what it states or shows> (<citation>, <label>)` |
| `label-variant` | Figure 3B, Fig. 3(a), Eqs. (17)–(18), Table 2 Parameters, Theorem 2 (Information Matrix Sparsity) | Renamed the same way, or merged into the paper's already-qualified entity with that label (`same_label_entities`) when it is the same object |
| `citation-number` | Reference [8], Paper [93], Method [16], Chen et al. [58], Theorem 2 Of Reference 41 | Named after the cited work, read from the paper's PDF bibliography (`bibliography.py`): `<what it contributes> (<cited authors> <year>)`; the same work cited by several papers becomes one entity |
| `local-id` | Model A, Class 3, Stage 2, Seq4, Dataset 2, Group II, RQ1, Class 3 Embryo Saliency Map | `<what it is> (<citation>, <identifier>)`; an identifier of a public scheme (KITTI sequence 00, Gardner grade A) is named by the scheme, without citation |
| `generic` | Accompanying Table, Figure Caption, Results Table, Legend, Panel A; section titles: Ablation Study, Discussion, Background | One entity per paper, named by what it reports: `<content> (<citation>)` |
| `self-reference` | Proposed Method, Proposed System, Our Approach, This Paper, Present Survey, Authors | One entity per paper, named by the method's own name or what it does: `<name> (<citation>)`, or merged into the paper's existing entity for it |

Some names are not counted as bad:
- names with a citation in them, e.g. `(Frese 2005, Theorem 2)` or `Lemma 4 (Frese 2005)`;
- real concepts that start with such words (`Image Segmentation`, `Graph SLAM`, `Case Study`,
  `Model Predictive Control`, `Stage III-IV Endometriosis`, `Part 107 Certified Remote Pilot`), metrics
  (`mAP50`), axes (`Camera X-Axis Translation`) and math in brackets (`Gradient Mask [1, 0, -1]`);
- LightRAG's own `eq-/im-/tb-<hash>` multimodal entities, which are unique per document.

A `generic` name is listed when it spans `--generic-min-papers` papers (default 1: a single-paper "Summary
Table" merges with the next paper's). Re-run
`find_labels.py` after each ingest batch to check for new cases; with the extraction profile in place it
should find few.

## Every repair has a prevention rule

A repair fixes the graph you have; the extraction profile keeps new ingestion from producing the same
names. zotrag sets it as LightRAG's `ENTITY_TYPE_PROMPT_FILE`:
`src/zotero_lightrag/prompts/entity_type/zotero-papers.yml`. Each kind has its rule there, and
`test_every_kind_has_a_prevention_rule` fails if a new kind is added without one:

| Kind | Rule in `zotero-papers.yml` (naming rules) |
|---|---|
| `label` | "Never name an entity only by an in-document label …", plus the rules for theorems, equations, figures and tables |
| `label-variant` | "The same applies to panels and sub-figures …: name the content, with the label in parentheses at the end, never the label followed by a few words"; ranges in the `label` rule |
| `citation-number` | "Never name an entity by a citation number …: name the cited work by what it contributes, with its first author and year" |
| `local-id` | "Never name an entity by the paper's own identifier for one of its models, classes, groups, datasets, setups or sequences …" |
| `generic` | "Never name an entity by a generic reference to a part of the document or by a section title …" and "do not extract its layout as entities: legends, captions, axes, panels, colors, markers" |
| `self-reference` | "Never name an entity by how the paper refers to its own contribution or to itself …" |

When a new pattern turns up, add the kind here, its rule to the profile, and its directive to NAMING.md in
the same change.

Known issues the repairs did not fix (duplicate names for one thing, doubtful names, library metadata,
detection limits) are tracked in [PENDING.md](PENDING.md).

## Pipeline

All scripts run with the project's environment: `.venv/bin/python tools/graph-repair/<script>.py --help`.

1. **Find** (read-only, server running; `--kinds local-id,citation-number` etc. to narrow; needs `pdftotext` for
   citation numbers):

   ```sh
   find_labels.py --home <instance> --out candidates.json
   ```

   It lists the label-only entities, with their evidence grouped by paper: chunk ids, edges, the passages where
   the label occurs, and the paper's citation. The citation follows zotrag's rule, `Frese 2005`,
   `Seeber and Haimovich 2022` or `Yang et al. 2023`, from the current Zotero metadata. Papers whose metadata
   looks wrong are reported, e.g. one creator field holding several authors, or no year.

2. **Name.** A strong model decides each paper part: `keep` under a descriptive name, `merge_into` an
   existing entity, or `drop`. This is not done through the LightRAG server's LLM.

   ```sh
   prepare_naming.py --candidates candidates.json --out-dir naming/ [--citations overrides.json]
   ```

   This writes compact batch files. Each batch goes to a namer (e.g. a Claude Code subagent) with
   [NAMING.md](NAMING.md) as its rules, and each namer writes a plan fragment. Then:

   ```sh
   merge_plans.py --candidates candidates.json --out plan.json naming/plan-*.json
   ```

   This joins the fragments and validates them. It also merges one paper's spelling duplicates ("Figure 5" and
   "Fig. 5" of the same paper) into one entity.

3. **Apply** (server stopped):

   ```sh
   apply_plan.py --home <instance> --candidates candidates.json --plan plan.json [--dry-run]
   ```

   It backs up `rag_storage/` and `state.sqlite` to `<instance>-backups/`, checks that the graph is still the
   one the plan was made for, runs the operations, and saves once.

4. **Measure:**

   ```sh
   noise_queries.py --home <instance> --out before.json
   # ... repair ...
   noise_queries.py --compare before.json after.json
   ```

   It runs seven questions that suffer from these nodes, sends their keywords directly so that no LLM call is
   made, and reports how much of the context comes from the wrong papers, plus the cross-topic paths in the
   graph.

## How the apply step works, and why offline

Each LightRAG graph edit saves the whole graph and vector stores before it returns, about 1.3 GB here and
~13 s per call. A repair is thousands of calls, so the same calls over HTTP would take about 20 hours.
`apply_plan.py` runs them in one process instead and saves once, which takes minutes. It does not
reimplement LightRAG:

- **The application.** It is built by LightRAG's own `create_app` from the instance's `.env`, exactly as
  `lightrag-server` builds it.
- **The operations.** Each one is a request to that application's graph endpoints, sent in-process (ASGI):
  - `/graph/entity/edit`
  - `/graph/entity/create`
  - `/graph/relation/create`
  - `/graph/entity/delete`
  - `/graph/entities/merge`

  These validate the request and run LightRAG's `aedit_entity`, `acreate_entity`, `acreate_relation`,
  `adelete_by_entity` and `amerge_entities`, which keep the graph, the vector stores and the chunk tracking
  consistent.
- **The one change.** `lightrag.utils_graph._persist_graph_updates` and `_commit_graph_or_raise` are the two
  functions through which those operations save. During the run they record which storages they were given
  instead of saving. After the last operation, the original `_persist_graph_updates` runs once on them. The
  script refuses other LightRAG versions than the one it was checked against (1.5.8).
- **On failure.** If an operation fails, the process exits without saving and without LightRAG's shutdown, so
  the files stay as they were. If the final save fails, restore the backup:

  ```sh
  zotrag server stop
  rm -rf <instance>/rag_storage
  tar -xzf <backup> -C <instance>
  zotrag server start
  ```

**What an operation does, per plan entry:**
- **One paper:**
  - `keep` renames the entity in place (edges, vectors and chunk tracking move with it);
  - `merge_into` merges it into its target;
  - `drop` deletes it.
- **Several papers:** one new entity per kept paper, with that paper's chunks as evidence. Each old edge is
  re-created against the paper its evidence comes from, keeping a weight proportional to that evidence. Then
  the old entity is deleted with its edges.

**Durability.** LightRAG rebuilds an entity from cached extractions, by name, only when a document it draws
from is deleted or reprocessed. After the repair, every entity draws on a single paper, so deleting other
papers does not touch it. Re-ingesting that paper extracts with the new prompt profile.

**Known limit.** An edge whose evidence spans several papers keeps LightRAG's merged description in each
paper's copy. Its evidence and weight are split correctly, but its text may mention the other paper.

## Tests

```sh
.venv/bin/python -m pytest tools/graph-repair/tests
```

The tests cover:
- the label regex;
- the citation rule;
- plan → operations: rename, split, edges to other planned entities, merges, drops;
- plan validation;
- the deferred-save wrapper restoring LightRAG's functions.
