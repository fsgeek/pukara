# Blueprint — Pukara

*Not a tensor. A map of what exists and what doesn't.*

*Last updated: 2026-12-06*

## What Is Deployed

Nothing. The code below exists and its tests pass; no process runs it and
no live caller uses it. Live writers go in-process through
`yanantin.apacheta.connect()` with a `TransparentObfuscator`. See
"Deployed State" in `CLAUDE.md` for the verified particulars. The
"What Connects" diagram below is the design, not the running system.

## What Exists

### Gateway (src/pukara/)

14 Python files, 40 HTTP endpoints.

| File | What it does |
|------|-------------|
| `app.py` | Application factory. Lifespan creates ArangoDBBackend with a `SchemaMap` (opaque if `PUKARA_STORAGE_KEY` set, else transparent), registers exception handlers (409/404/403/400/500), audit logging middleware. |
| `config.py` | `PukaraConfig` dataclass. Reads INI file + env var overrides. Defaults are inert (`localhost`, `apacheta_app`, blank password) — config file or env vars must supply real values. |
| `auth.py` | API key authentication. Empty key = dev mode (no auth). |
| `schema_map.py` | `SchemaMap` — collection and field label obfuscation. Maps semantic names to `c_<uuid5hex>` / `f_<uuid5hex>` under a per-deployment UUID namespace. Transparent mode = identity map for dev. Content values are not encrypted (declared loss). |
| `deps.py` | FastAPI dependency injection: `get_backend()`. |
| `__main__.py` | `python -m pukara` entry point. |
| `routes/store.py` | POST endpoints — one per record type. Return 201. |
| `routes/read.py` | GET endpoints — list tensors, get tensor, get strand, get entity. |
| `routes/query.py` | GET query endpoints across the epistemic, lineage, and provenance categories. |
| `routes/meta.py` | health, version, counts. |
| `routes/llika.py` | Graph verbs `/llika/{link,walk,neighbors,get}` (yanantin#10 slice 1). Routes depend on yanantin's `GraphBackend` protocol (`yanantin/apacheta/interface/graph.py`), nothing wider. |
| `watch.py` | The watch (`python -m pukara.watch`): logs in to each target database as a reader and reports whether collection and field labels are cleartext. Checks what is stored, not what the code says. Reads attribute names only. Unknown is not green. Its docstring lists what a pass does not mean. First live run 2026-12-09 against yanantin's `objects` database with the account yanantin issued: CLEARTEXT, as expected. Not yet scheduled, and still run from this machine, where an agent could silence it. No account on `apacheta`. No tests yet (another hand's to write). |

### Tests (tests/)

| File | Test functions | Author |
|------|-------|--------|
| `test_gateway.py` | 15 | Builder (T12 session — violation acknowledged) |
| `test_gateway_independent.py` | 130 | Independent Sonnet agent |
| `test_schema_map.py` | 21 | |
| `test_startup_failure.py` | 4 | |
| `test_data_opacity.py` | 3 | |
| **Total** | **173** | |

Suite on 2026-12-06: 175 passed, 2 skipped (parametrized cases included).

### CI (.github/workflows/separation.yml)

Two jobs:
1. **check-separation**: Rejects commits modifying both `src/` and `tests/`
2. **tests**: Runs full test suite (checks out both pukara and yanantin)

### Config

- `config/pukara.ini.template` — checked in, shows least-privilege pattern
- `config/pukara.ini` — gitignored, contains actual credentials
- `.gitignore` — covers config, __pycache__, .venv, etc.

## What Connects

```
Agent (any AI instance)
  │
  │ ApachetaGatewayClient (lives in yanantin, not here)
  │   ↓ HTTP
  │
Pukara (this project)
  │ X-API-Key header (auth.py)
  │ SchemaMap (schema_map.py) — opaque or transparent per PUKARA_STORAGE_KEY
  │ Audit log (app.py middleware)
  │   ↓ Python import
  │
ArangoDBBackend (lives in yanantin)
  │ apacheta_app user (least privilege, rw on apacheta db only)
  │   ↓ python-arango
  │
ArangoDB (container `arango-apacheta`, 127.0.0.1:8529)
  │ apacheta database
  │ 8 collections: tensors, composition_edges, corrections,
  │   dissents, negations, bootstraps, evolutions, entities
```

## What Doesn't Exist

| Gap | What it would be |
|-----|-----------------|
| **Deployment** | The gateway is not running and is not in any caller's path. The intended shape is gateway + database in one container with the database port unpublished (App ↔ (Pukara ↔ Database)). No Dockerfile, no compose file, no unit exists. This gap makes every other row moot until it closes. |
| **Content obfuscation** | `SchemaMap` hides collection and field names, not values. A reader of the raw documents still sees the data. Real content protection requires designing around ArangoDB's indexing constraint — order-preserving encryption, application-level encrypt/decrypt, or encrypted search. Declared loss, not a hidden one. |
| **Identifier obfuscation** | The original "decoder ring" idea — translating agent-side record UUIDs to storage-side UUIDs so a DB-side adversary can't correlate agent-known IDs with stored rows. Not implemented. Different threat surface from `SchemaMap`, which addresses schema-shape inference. |
| **Red-bar tests** | Pukara has no structural invariant tests. Yanantin has them for least-privilege, immutability, provenance, monotonicity. Pukara should have them for: gateway is the only entry point, `SchemaMap` is applied to every collection/field crossing the boundary, no direct backend access exposed. |
| **Rate limiting** | No request rate limiting. Dev mode has no auth at all. |
| **Audit persistence** | Audit log goes to stdout. Not persisted, not queryable. |
| **HTTPS** | HTTP only. TLS termination assumed to be handled by reverse proxy in production. |

## ArangoDB Users

| User | Access | Purpose |
|------|--------|---------|
| `root` | Everything | Admin only: create databases, create users, backups. Never for application access. |
| `apacheta_app` | rw on `apacheta` | Gateway application access. What Pukara uses. |
| `apacheta_test` | rw on `apacheta_test` | Integration test access. Used by yanantin's test suite. |

## How to Update This Blueprint

This document describes what IS. When you build something, update it.
When something here becomes wrong, fix it. A blueprint that doesn't
match the building is worse than no blueprint.
