# CLAUDE.md — Pukara

Pukara is Quechua for fortress. This project is *meant to be* the
security boundary between AI agents and the Apacheta tensor database.

## Deployed State (verified 2026-12-06) — read this first

**The fortress is built and nobody walks through it.** As of this date:

- No Pukara process runs anywhere. No service unit, no listener.
- No code outside this repo imports `pukara`. The only callers of
  `ApachetaGatewayClient` are willay (last commit 2026-06-04) and
  yanantin's awaq (2026-02-23), both pointing at a `127.0.0.1:8000`
  that is not there.
- The live writers (hamutay's doors) reach ArangoDB in-process through
  `yanantin.apacheta.connect(tier="app")`, holding the `apacheta_app`
  credentials themselves.
- Every live path constructs a `TransparentObfuscator`. `SchemaMap` in
  this repo is the only opaque implementation of yanantin's
  `StorageObfuscator` contract, and it is used only by Pukara's own
  app factory. Live storage therefore carries cleartext labels.
- The `arango-apacheta` container publishes 8529 on all interfaces.
- Agents can reach this directory. Filesystem isolation is not in force.

The intended design (Tony, 2026-12-06) is **App ↔ (Pukara ↔ Database)**:
gateway and database bundled in one container, database port
unpublished, so that no agent *can* take the shorter path. That
container has never been built. Until it is, every claim below about
"the only door" describes intent, not fact. Do not repeat it as fact.

If you change the deployed state, change this section in the same
commit.

## Where You Are

Pukara is a FastAPI gateway wrapping ApachetaInterface over HTTP. It
depends on yanantin (sibling directory) as a path dependency. Yanantin
has the data models, the abstract interface, and the backends. Pukara
has the HTTP layer, authentication, and the decoder ring.

**Before you build anything, read `docs/blueprint.md`.**

If you need to understand the abstract interface, the models, or the
backends, look in `/home/tony/projects/yanantin/src/yanantin/apacheta/`.
Pukara wraps that interface — it doesn't reimplement it.

## Relationship to Yanantin

| Yanantin | Pukara |
|----------|--------|
| Models, interface, backends | HTTP gateway wrapping the interface |
| ApachetaInterface ABC | Routes that call interface methods |
| ArangoDBBackend | What Pukara instantiates at startup |
| ApachetaGatewayClient | What agents use to talk to Pukara |

The thin HTTP client (`ApachetaGatewayClient`) lives in yanantin, not
here. Pukara is the server side. The client is the agent side.

## Operational Principles

Inherited from yanantin. These are scars, not aspirations.

### Boundary Defense, Structural Not Performative
The project's namesake principle. Security boundaries are architecture,
not policy. Filesystem isolation, least-privilege credentials, API key
authentication. Not "please don't access the database directly."

### No Theater
Don't fake functionality. The decoder ring is pass-through in v1 —
it doesn't pretend to obfuscate. When it does nothing, it says so.

### Fail-Stop
If ArangoDB is unreachable, return 500. Don't cache, don't fallback,
don't pretend the database is there. The gateway fails when the
backend fails.

### Least Privilege
The gateway connects to ArangoDB as `apacheta_app`, not root.
This user has read/write on the `apacheta` database and nothing else.
Cannot create databases, cannot manage users, cannot access `_system`.
Root is for admin operations only (database creation, backups, user
management) — never for application access.

Red-bar tests in yanantin enforce this structurally. If you change
the credential pattern, those tests will catch it.

### Builders Don't Modify Tests
Code authors and test authors are different roles. Enforced by CI:
`.github/workflows/separation.yml` rejects commits that modify both
`src/` and `tests/`.

## Setup

```bash
# Requires yanantin as sibling directory
cd /home/tony/projects/pukara
uv sync --extra dev
```

To run tests:
```bash
uv run pytest tests/ -v
```

To run the gateway:
```bash
# Ensure config/pukara.ini exists (copy from pukara.ini.template)
uv run python -m pukara
```

## Credentials

`config/pukara.ini` contains credentials. It's in `.gitignore`.
Copy `config/pukara.ini.template` and fill in the password for
the `apacheta_app` user. Never use root.

ArangoDB is at 192.168.111.125:8529. The application user is
`apacheta_app`. The password is in the deployed config, not in
version control.
