# Naming pass: rules

You get a batch file (`batch-NN.json`) of knowledge-graph entities with a bad name. LightRAG identifies an
entity by its name, so a name that every paper could use either merges unrelated papers into one entity or will
merge the next paper that uses it. Your job is to decide, for every paper group of every entity, what that
paper's part becomes. Write the result as a plan fragment.

Each entity has a `kind`:

| Kind | Example | What went wrong |
|---|---|---|
| `label` | "Theorem 2", "Lemma 4", "Eq. (7)", "Figure 5", "Figures 12–14" | Only an in-paper label. It merged every paper that has that label. |
| `label-variant` | "Figure 3B", "Fig. 3(a)", "Eqs. (17)–(18)", "Table 2 Parameters", "Theorem 2 (Information Matrix Sparsity)" | A label plus more, with no citation. It holds one paper today, but the next paper with a Figure 3B merges into it. It is often a second extraction of an entity that is already qualified. |
| `citation-number` | "Reference [8]", "Paper [93]", "Method [16]", "Chen et al. [58]", "Theorem 2 Of Reference 41" | A cited work named by its number in the paper's bibliography. [8] is a different work in every paper. |
| `local-id` | "Model A", "Class 3", "Stage 2", "Seq4", "Dataset 2", "Group II", "RQ1", "Class 3 Embryo Saliency Map" | The paper's own identifier for one of its models, classes, datasets, setups or sequences. Meaningless outside the paper; another paper's Model A merges into it. |
| `generic` | "Accompanying Table", "Figure Caption", "Results Table", "Panel A", "Ablation Study", "Discussion", "Background" | A generic reference to a part of a document, or a section title. It merged every paper that has one. |
| `self-reference` | "Proposed Method", "Proposed System", "Our Approach", "This Paper", "Authors" | How a paper names its own contribution or itself. It merged every paper that says it. |

## Input, per entity

- `name`: the bad name, e.g. `Theorem 2`.
- `kind`: see the table above.
- `entity_type`: the type LightRAG gave it.
- `merged_description`: one description that mixes all the papers. When several papers are involved it is
  often split into paragraphs per paper.
- `papers`: one group per paper, each with:
  - `doc_id`: copy it verbatim into your decision;
  - `citation`: `Frese 2005`, `Seeber and Haimovich 2022`, `Yang et al. 2023`; use it exactly as given;
  - `paper_title`;
  - `edges`: the neighbouring entities from this paper, with their keywords and a shortened description;
  - `passages`: text around the label (or the name) in this paper's chunks; may be empty;
  - `same_label_entities`, for a `label-variant` only: already-qualified entities of the same paper with the same
    label, e.g. `Approximate Sparsity Of ... (Frese 2005, Theorem 2)` for "Theorem 2 (Information Matrix
    Sparsity)".
  - `cited_works`, for a name with citation numbers: the entry of each number in this paper's reference list,
    read from the PDF, e.g. `{"8": "C. Forster, L. Carlone, F. Dellaert, and D. Scaramuzza, “IMU preintegration on
    manifold ...,” ... 2017"}`.

Two groups of one entity can have the same `citation` and title: the same paper stored twice in the library.
Decide the first one and `merge_into` the second into the first one's `new_name`.

## Output: one decision per paper group

Write a JSON file with exactly this shape:

```json
{"nodes": [
  {"name": "Theorem 2", "papers": [
    {"doc_id": "doc-…", "action": "keep",
     "new_name": "Approximate Sparsity Of Marginalized SLAM Information Matrix (Frese 2005, Theorem 2)",
     "entity_type": "concept",
     "description": "Theorem 2 of Frese 2005 states that …"},
    {"doc_id": "doc-…", "action": "drop"}
  ]}
]}
```

Every entity in the batch must appear, and every one of its paper groups must be decided.

### `action`

- **`keep`**: the default. The paper's part becomes its own entity.
- **`merge_into`**: the part is the same object as an existing qualified entity. Set `"merge_into"` to that
  entity's exact name, and still give a `new_name` (unused, but must be unique) and an `entity_type`. Use it
  for a `label-variant` whose `same_label_entities` holds the same result, figure or table. Example:
  "Theorem 2 (Information Matrix Sparsity)" merges into "Approximate Sparsity Of Marginalized SLAM Information
  Matrix (Frese 2005, Theorem 2)". Do not use it for a sub-panel ("Figure 3B") whose content differs from the
  whole figure: keep the sub-panel as its own entity.
- **`drop`**: only when the group carries nothing specific. That means no passage, at most one or two edges, and
  nothing in the merged description or the edges that says what the label is in that paper. Its edges are then
  removed.

### `new_name`

Use this format:

```
<Descriptive Name> (<citation>, <label>)
```

- **Descriptive name**: what the result states, or what the figure or table shows, specific to that paper.
  - 3–10 words in Title Case, like the graph's other entities.
  - Use the topic words a researcher would search for: "Approximate Sparsity Of Marginalized SLAM Information
    Matrix", not "Main Result".
  - Kind-specific forms:
    - theorems and lemmas: their claim;
    - definitions: the defined notion;
    - equations: the quantity or model they define, e.g. "IMU Pose Interpolation Model";
    - figures and tables: their content, e.g. "Xception Embryo Saliency Maps", "Ablation Results On EuRoC";
    - sections and appendices: their subject.
- **citation**: the group's `citation` field, verbatim.
- **label**, by kind:
  - `label`: the entity's `name`, verbatim (`Theorem 2`, `Fig. 5`, `Eq. (52)`);
  - `label-variant`: the label the name starts with, plus its panel or range: `Figure 3B`, `Fig. 3(a)`,
    `Table 2`, `Eqs. (17)–(18)`, `Figures 11 and 12`. A sub-panel keeps its own entity, named by what the
    panel shows. The words after the label ("Table 2 **Parameters**", "Fig. 9 **ROC Curve**") are a hint, not
    the name: say what the parameters or the curve are of. A label of another paper's result ("Lemma V.3 Of
    Reference [8]", "Theorem 2 Of Reference 41") follows the `citation-number` rule below;
  - `generic`: the figure or table label if the evidence gives it (`Fig. 8`), or else leave the label out:
    `<Descriptive Name> (<citation>)`, e.g. `WildUAV Per-Class Segmentation IoU Table (Blaga and Nedevschi 2024)`.
    A **section title** ("Ablation Study", "Discussion", "Background", "Simulation Results") becomes what that
    section of that paper is about: `RT-DETR Encoder And Query Selection Ablation (Zhao et al. 2023)`,
    `WildUAV Synthetic Pretraining Ablation (Blaga and Nedevschi 2024)`; type `result` when it reports
    findings. When the name means something else in that paper (e.g. "Background" as the image background
    in a segmentation paper), name that thing instead (`Embryo Image Background`), without a citation if it
    is a general concept.
    Parts of a figure or table follow the extraction profile's layout rule: a **caption** becomes the figure
    content it describes (no word "Caption" in the name, or `merge_into` the figure's existing qualified
    entity); a **panel** becomes its sub-figure content with its label (`Fig. 3b`); a **legend** or **colour
    bar** is `drop`ped, since the quantities it encodes are entities of their own.
  - `local-id`: the identifier, as the paper writes it (`Model A`, `Class 3`, `Seq4`, `Group II`, `RQ1`):
    `ResNet-50 Day-5 Blastocyst Classifier (Loewke et al. 2022, Model A)`. When the identifier belongs to a
    public, shared scheme rather than to the paper (a dataset's own sequence names such as KITTI `00`, KAIST
    Urban `38`, EuRoC `MH_01`; a standard grading such as Gardner's inner-cell-mass grade A), name it by the
    scheme and leave the citation out, so every paper that uses it shares one entity: `KITTI Odometry Sequence
    00`, `Gardner Inner Cell Mass Grade A`. Only do that when the evidence names the scheme.
  - `citation-number`: name the **cited** work, from `cited_works`, never the number:
    `<What the cited work contributes> (<its first author> [et al.] <year>)`, with the same "et al." rule as
    `citation` (one author: surname; two: both surnames joined by "and"; three or more: first surname
    "et al."). E.g. `IMU Preintegration On Manifold (Forster et al. 2017)`. A result of a cited work
    ("Theorem 2 Of Reference 41") takes the cited work's citation and its own label: `<claim> (Levant 2003,
    Theorem 2)`. If `cited_works` says "not found", describe the work from the passages and edges and write
    `(Cited By <citation>)` instead of the cited authors. The same cited work can appear under several
    numbers or papers: give it the same name each time (merge, not duplicate).
  - `self-reference`: no label. Name the contribution by its own name when the paper gives one (an acronym
    such as `MINS` or `RT-DETR` plus what it is), else by what it does:
    `<Name or description> (<citation>)`, e.g. `Multi-Task CNN-RNN Blastocyst Grading (Kragh et al. 2019)`.
    If the paper's contribution already has a qualified or named entity of its own (look for it among the
    edges), use `merge_into` with that entity's exact name. For "Authors" and similar, keep the group as
    `Authors Of <citation>` (type `person`) only when its edges say something specific about the authors.
    Otherwise `drop` it: the paper's entities already carry its content.
- **No** quotes, angle brackets, `<SEP>` or line breaks.
- Names must be unique within your output.

### `entity_type`

Lowercase, one of the types of zotrag's extraction profile (`src/zotero_lightrag/prompts/entity_type/zotero-papers.yml`):
- `concept`: theorems, lemmas, propositions, corollaries, definitions, assumptions, remarks;
- `result`: an empirical finding supported by experiments (performance, comparative or ablation evaluation,
  system characterization, validation). Rare here: a label names a figure or table (`content`) or a formal
  statement (`concept`), not a finding;
- `method`: algorithms, procedures, models defined by equations;
- `content`: figures, tables, sections, appendices;
- `dataset`: named datasets and benchmarks;
- `data`: reported values and measurements;
- `artifact`, `other`.

Keep the input `entity_type` when it fits.

### `description`

**When the entity has `"description_required": false`** (a single paper), omit `description`. The entity
keeps its current description, which is already about that one paper. Write one only if the current
description is wrong or unusable.

**Otherwise**, write it for this paper only, from its evidence: its paragraph of `merged_description`, its
edges and its passages.
- 2–5 sentences, third person.
- Name the paper once by its citation, e.g. "Theorem 2 of Frese 2005 states …".
- Keep formulas and symbols that the evidence gives.
- Never mix in another paper's content.
- Never add facts that the evidence does not support.
