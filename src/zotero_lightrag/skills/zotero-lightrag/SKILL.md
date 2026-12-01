---
name: zotero-lightrag
description: Answer questions from the user's Zotero research library through its LightRAG knowledge graph (the zotero-lightrag MCP tools) - questions across papers, how methods, systems or concepts relate, which papers discuss a topic, literature synthesis with citations. Use whenever a question should be answered from the user's papers rather than from general knowledge; pairs with the zotero-cli skill to read the exact pages.
---

# The Zotero knowledge graph

`zotrag` builds a LightRAG knowledge graph from the user's Zotero library and
serves it to you as the `zotero-lightrag` MCP server. The graph holds entities
and relations extracted from the papers, plus the papers' text chunks.

## Answering a question

1. **Retrieve with your own keywords.** Call `retrieve_context` with
   `mode: "mix"`, `ll_keywords` (specific names, acronyms, systems, methods)
   and `hl_keywords` (themes, concepts). Supplying keywords skips the server's
   LLM: faster, free, and it still works when that LLM is unavailable.
   Raise `top_k` / `chunk_top_k` for broad or survey questions.
2. **Read what came back.** `data.chunks` is the evidence; `data.entities` and
   `data.relationships` show what the graph connects; `data.references` lists
   the source files. A file name ends with the Zotero attachment key in
   parentheses: `Lee et al. 2023 - MINS ... (RPA22LAE).pdf`. Theorems, lemmas,
   equations, figures and tables are named by what they state, with paper and
   label: `Approximate Sparsity Of ... (Frese 2005, Theorem 2)`. To find one
   by its label, use `search_entities` with the label and author, e.g.
   `Frese 2005, Theorem 2`.
3. **Check connections explicitly** when the question asks how two things
   relate: `search_entities` for the exact names, then `get_entity_subgraph`.
   If the only path runs through generic nodes (IMU, Marginalization), the
   graph does not relate them: say so instead of inventing a link.
4. **Verify and quote from the paper** when precision matters, with zotero-cli:
   `zotero-cli read RPA22LAE --start-page 5 --end-page 6`.
5. **Answer with citations**: author, year and attachment key per claim. Keep
   what the papers say apart from your own inference, and say when the library
   does not cover the question (`list_documents` shows what is ingested).

`query_knowledge_graph` returns a ready answer written by the server's LLM; use
it when that is enough, knowing it costs a call on the user's provider account.

## When something fails

Tool errors name their cause. The usual ones:

| Error says | Do |
| --- | --- |
| 401, access token, authentication | Ask the user to run `ant auth login` (or fix the API key). No restart needed. |
| usage limits, spending cap, quota | Provider account limit. Keep using `retrieve_context` with keywords; `query_knowledge_graph` cannot work until then. |
| connection refused, server not running | `zotrag server start` (the MCP server also starts it when it launches). |
| No `zotero-lightrag` tools at all | The server is not registered or Claude Code started before it was: `zotrag mcp install --scope user`, then restart Claude Code. |

`zotrag status` and `zotrag doctor` show the server, the ingestion pipeline
and the login state.

## Related

- **zotero-cli skill**: direct library access - metadata, full text, page
  ranges, notes, annotations. Install it from its own package (see the
  zotero-lightrag README).
