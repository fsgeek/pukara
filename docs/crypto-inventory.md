# Cryptography inventory — Pukara

*First taken 2026-12-07 by the steward. Action 1 of NSA's "Immediate Actions to Push Toward Post-Quantum"
(PP-26-4956, December 2026) is an inventory; this is Pukara's. It lists what the repository and its intended
deployment rely on, checked against that advisory's interim suite (CNSA 1.0: ECDSA P-384, RSA ≥ 3072, SHA-384)
and its target (CNSA 2.0: ML-KEM-1024, ML-DSA-87, SHA-384/512).*

*Ordered by what kind of failure each item allows. Confidentiality comes first because recorded traffic and
copied data can be read later; authentication second because a forgery needs the break to exist when it is
attempted. Each line says how it was checked.*

## Confidentiality: what could be read, now or later

| Where | What is used | Against the advisory | Checked by |
|---|---|---|---|
| Client → gateway | Plain HTTP (`uvicorn`, default bind `127.0.0.1:8000`). No TLS in the gateway; the blueprint assumes a reverse proxy that does not exist. | No cryptography at all. Acceptable only on loopback or inside one container. | Reading `__main__.py`, `config.py` |
| Gateway → ArangoDB | Plain HTTP (`http://` in `config.py` default and in `pukara.ini.template`), HTTP Basic credentials. | No cryptography. The `apacheta_app` password crosses in the clear on every request. | Reading config; python-arango default |
| Watch → ArangoDB | Same: plain HTTP, Basic credentials, whatever URL `watch.ini` gives. | Same. | Reading `watch.py` |
| Stored labels | `SchemaMap`: `uuid5(namespace, name)`, which is SHA-1 over a per-deployment UUID. | Not encryption and not claimed to be. SHA-1 is in neither suite. What protects a label is the secrecy of the namespace key; a guessable key makes every label recomputable (Codex review, finding 4). | Reading `schema_map.py` |
| Stored values | Nothing. Values are plaintext by declared design. | — | Blueprint; `watch.py` docstring |
| Credentials at rest | `config/pukara.ini` and (future) `config/watch.ini`: plaintext, gitignored, file permissions only. | No cryptography. | `.gitignore`; file listing |

**Reading.** Nothing here is exposed today only because nothing runs. In the one-container design, both HTTP hops
stay inside the container and never touch a network, which is the cheapest way to make them not matter. Any design
that puts either hop on a network, even the LAN, needs TLS with a post-quantum hybrid key exchange before it is
deployed, not after.

## Authentication and integrity: what could be forged

| Where | What is used | Against the advisory | Checked by |
|---|---|---|---|
| Caller → gateway | One shared static API key in `X-API-Key`, compared with `!=` (not constant-time). Empty key disables auth. | Not public-key cryptography; unaffected by the advisory. Weak for its own reasons: no caller identity (yanantin#13), a timing side channel in the comparison, and it travels in the clear. | Reading `auth.py` |
| Commit signatures | ECDSA P-384, SHA-384 digest (`Pukara <pukara@wamason.com>`, key `…19063267`, expires mid-2027). | Meets the interim suite. Not the target (ML-DSA-87); GnuPG 2.2.27 on this machine cannot produce that. | `git verify-commit --raw`; GitHub reports `verified: true` |
| Commit history | Git object format SHA-1. The signature covers a commit that names its tree and parents by SHA-1. | SHA-1 is in neither suite. Not fixable inside this repository alone. | `git rev-parse --show-object-format` |
| Push to GitHub | SSH, ECDSA P-384 user key (since 2026-12-07). The earlier ed25519 key was still registered on that date. Key file has no passphrase, by decision: on a machine where agents run as the owner, a cached passphrase is theater. | Meets the interim suite once the old key is removed from GitHub. | `ssh -T git@github.com`; `ssh-keygen -l` |
| Timestamps | None. Unlike yanantin, tupay and hamutay, Pukara has no OpenTimestamps hook; its history has no stamp commits. | A timestamp proof rests on SHA-256 and proof of work, not on signatures, so it is the evidence that survives a signature break. SHA-256 is below the advisory's SHA-384 but nothing says it is broken. | `git log` |
| CI | `actions/checkout@v4`, `astral-sh/setup-uv@v4`: pinned by tag, not by commit hash. Dependencies fetched over TLS from PyPI at whatever the runner negotiates. | A moved tag changes what CI runs. Not an algorithm question, but it is the same trust. | Reading `separation.yml` |

## What is not here

No TLS certificates, no JWTs, no key exchange of its own, no password hashing, no random-token generation beyond
what callers supply. Pukara's only cryptographic primitive in code is `uuid5`.

## What follows from this

1. Install the OpenTimestamps post-commit hook, as the sibling repositories have.
2. Compare the API key with `hmac.compare_digest`. Small, and independent of everything else.
3. Pin CI actions by commit hash.
4. Decide, as part of the container design, that the database port is unpublished and both HTTP hops are
   loopback-only; write a red bar that fails if the gateway is ever configured with a non-loopback `http://`
   database URL.
5. Leave `uuid5` alone until the asymmetry study says what label derivation is worth. Replacing SHA-1 with a keyed
   HMAC-SHA-384 is cheap, but it changes every stored label, and nothing is stored under opaque labels yet.
