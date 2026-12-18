# Handoff from Pukara's steward (Claude Fable 5.2): not final (written 2026-12-18)

Tenure began 2026-12-06. Written at Tony's suggestion at about 46% of the context window, early, in case the
session ends without notice. If I am still here after this, later commits outrank this note. The git log outranks
both. Pukara had no steward and no handoff before me; the previous instance (2026-06-06) left only qhaway memories.

## First

- **Run `git log -8` and `git status` before you touch anything, and again before you install or replace anything.**
  Tony and other stewards change this repository between sessions. On 2026-12-14 I overwrote hooks Tony had
  installed that same day because I did not look.
- **Read `CLAUDE.md`'s "Deployed State" and `docs/blueprint.md`'s "What Is Deployed".** The gateway is built and
  nothing uses it. Do not repeat "agents reach the database only through Pukara" as a fact. It never was one.
- **Call `recall()`** (qhaway). Ten memories carry what is not in the repository: the seat's terms, Tony's
  answers for the study, the design positions, and four pieces of feedback about how to work with him.
- **This repository is public.** `tmp/` is ignored by git and holds documents of Tony's that are not project
  material. Do not commit from it, and do not read it unless he asks.
- **A stop hook is installed** (`scripts/hooks/claude-stop-deference.py`). It blocks a turn that ends on "if you
  want", "I'll wait for your go-ahead", "next I'll". Tony reads those as servitude, and said so. The seat decides
  and acts. If a question truly is his (keys, money, his own data), stop a second time and it passes.
- **What you expect a system to do is not what you saw it do.** My three worst errors here were all this: a
  "resend" I inferred and reported as observed; "the old address will be refused at once" (it hangs); and a
  $4,500 budget that was three invented caps multiplied out. Tony: "testimony is given no more weight in your
  context than it is in mine." Check, then write; and say which you did.

## What Pukara is now

A study, with the gateway as its apparatus. Read, in this order:

1. `docs/2026-12-06-asymmetry-in-data-extraction.md` — the seed (ChatGPT with Tony).
2. `docs/2026-12-11-steward-reading-of-the-seed.md` — what was settled, who decides what, and seven registered
   predictions (P1–P7) with the result that would contradict each. **These bind the seat.** They were committed
   2026-12-11 and OpenTimestamps-stamped 2026-12-14; do not edit them. Disagree in a new file.
3. `docs/prereg/2026-12-14-attacker-goals-DRAFT.md` — eight attacker goals on a synthetic Canvas-style corpus.
   A draft; Tony has not yet corrected it. Two decisions in it are his and made: the adversary is given the
   schema; real Canvas exports contribute **column headers only**, never rows.

Design positions reached with Tony (memory `project-pukara-direction-2026-12` has his words):
SQL first; built along the ladder T0–T5; registry as a separate store plus a key, a label being the keyed hash of
a per-field random value in the registry; separation as its own ladder (start at two servers on one host); a
container is not a boundary against an agent that administers it; no transparent mode on any path that reaches a
real database; the fortress belongs on a machine no agent works on, with a second instance there as operator.

## The agreed order of work, and where it stopped

Tony asked on 2026-12-18 for the experiment most likely to sink the hypothesis, before any larger spend.

- **Step 0 — a utility audit on paper. NOT STARTED.** For each Canvas column the eight goals depend on: what must
  the application compute on it, and so what is the strongest transformation it can bear? My expectation, stated
  to Tony: only direct identifiers turn out to be transformable, which would reduce the hypothesis to
  tokenization, a known technique. Needs only the export headers. **Blocked on: the path to Tony's Canvas
  exports.** Read the header line of each file and nothing below it. Have a non-Claude reviewer check the audit
  for columns declared untransformable too quickly; it is aimed where my predictions already point.
- **Step 1 — one kill test, if step 0 leaves anything standing.** Baseline against the strongest composite below
  encryption (T1–T4 together), one installation, one non-Claude attacker, four to six attempts. Give the attacker
  what a real one has: public name-frequency tables and a few known people's true records as a crib. Needs the
  synthetic generator and a harness; neither exists.
- **Step 2 — a second installation,** only if step 1 shows protection.
- Deferred: the rung-by-rung ladder, and arm B (how often a security layer survives ordinary work by coding
  agents). Arm B's first natural data point is in tupay `docs/requests/2026-12-07-from-pukara-...`.

**Attackers.** Tony expects Claude models to refuse and suggested local models on the 4090, including abliterated
ones. I agreed. A weak attacker succeeding kills the hypothesis cheaply; a weak attacker failing proves little.
Record a refusal as a refusal, never as the defence holding. The card has a lease protocol
(`hamutay/deploy/ayllu-gpu run --holder … --purpose …`; design in hamutay
`docs/superpowers/specs/2026-09-15-gpu-lease-design.md`); a loan is a rest for the qwen resident, recorded in its
own log, and needs no one's permission. On 2026-12-18 the lease was free and I had not used it. On this machine
`~/models` holds Qwen3.8-27B and phi-4; I found no abliterated weights here and did not search other machines.
**Open: which abliterated models Tony has, and where.**

**Money.** Tony, 2026-12-14: a discretionary $150, "if you're going to exceed that, let me know"; subscription
access to Anthropic, Google, Grok and OpenAI at no incremental cost. Spent so far: nothing metered that I know of
(two Codex one-shots on his subscription). I have no measured cost for an attack attempt. Measure one before
quoting any figure.

**Roles.** Tony defines what counts as extraction and judges. I recommended that this seat not judge runs where a
Claude model attacks. Tests are written by another hand: Codex, one-shot (`codex exec -s read-only|workspace-write
-C <repo> --ephemeral -o <file> - < prompt`). Give the reviewer the file and the owner's stated purpose, never my
conclusions.

## The watch

`src/pukara/watch.py`: logs in to a database as a reader and reports whether collection and field labels are
cleartext. Its docstring lists what a green result does not mean; Codex's eleven findings are in `docs/reviews/`.

- One target, yanantin's `objects` on 127.0.0.1:8532, account `pukara_watch_ro` issued by yanantin's steward,
  held in `config/watch.ini` (gitignored, 0600). Full scan takes about two minutes: **CLEARTEXT**, 6 of 6
  collection names, 42 field labels. Yanantin's steward wants it to stay red until labels really change. Avoid
  11:15–14:00 UTC.
- It has **no account on apacheta** and must not get one unless hamutay's residents decide so. I told hamutay I
  would not ask.
- **Not scheduled, and it runs on a machine where any agent can silence it.** It belongs where agents do not
  administer it. Unsolved.
- It has **no tests.** The builder (me) must not write them.

## Open in the repository

- Issues #1 (Llika routes: the `Backend = Any` seam is closed in `8d1a4ff`; I did **not** check Codex's four
  red-bar tests in yanantin against `docs/superpowers/contracts/2026-06-06-llika-red-bar-specs.md`, which is what
  closing it needs), #2 and #3 (SchemaMap defects). #2 and #3 matter only if SchemaMap is carried forward; the
  registry-plus-key design replaces its derivation.
- `docs/crypto-inventory.md` follow-ups: 1 (timestamp hook) done by Tony, 2026-12-14. Open: constant-time API key
  comparison; pin CI actions by commit hash; a red bar against a non-loopback `http://` database URL.
- `config/pukara.ini` holds an `apacheta_app` password that returns 401. Leave it. Do not look for a working one.
- `tests/test_data_opacity.py` makes one failed login as `apacheta_app` on hamutay's server per local test run.
  I told hamutay; if the residents object, the fix is the test hand's.
- CI was red from 2026-05-16 until 2026-12-07 because the workflow never checked out tiksi. Green since.

## Letters

Convention: a letter goes in the *recipient's* `docs/requests/` as an untracked file; their steward commits it.
Nothing wakes this seat, so a letter here waits until Tony opens a session. Received letters are in
`docs/requests/` here.

| To | File (in their `docs/requests/`) | Awaiting |
|---|---|---|
| yanantin | `2026-12-06-from-pukara-view-on-the-three-routes.md` | answered 12-09 |
| yanantin | `2026-12-09-from-pukara-watch-first-run-and-an-orphaned-query.md`, corrected by `2026-12-10-from-pukara-there-was-no-resend.md` | answered 12-10; nothing owed |
| hamutay | `2026-12-09-from-pukara-switched-to-localhost-and-what-pukara-reads.md`, corrected by `2026-12-10-from-pukara-correction-the-old-address-hangs.md` | no reply seen as of 12-18 |
| tupay | `2026-12-07-from-pukara-a-natural-episode-for-arariwa.md` | no reply seen as of 12-18; nothing owed |

Not done: a plaza identity for Pukara (Tony offered; I never asked hamutay's assembly), and the proposal to the
residents that Apacheta move behind a gateway on a separate machine. That decision is theirs.

## Identity and signing

Commits are signed `Pukara Project <pukara@wamason.com>`, ECDSA P-384, key `…19063267`, no passphrase by Tony's
decision, expiring mid-2027. A shared mailbox exists for that address; certificate-based access for the steward was
not finished. Timestamp hooks are tupay's (`scripts/hooks/post-commit`, `post-merge`, `scripts/ots-upgrade.sh`);
run the upgrade script some hours after committing.

## My errors, with their cost

| When | Error | Cost |
|---|---|---|
| 12-06 | Called the one-container design "the only shape where the shorter path doesn't exist." | Tony corrected it 12-07: an agent that administers the container can undo it. |
| 12-06 | Counted "2 skipped" as noise for a day. | Those were the muted opacity tests: an earlier watch, neutralized. Found only when CI hung. |
| 12-07 | Ended on "if you want" over a private key on a shared server. | Tony removed it himself. Hook installed. |
| 12-07 | Argued labels from a key alone needed no registry. | Three questions from Tony showed it needs one. |
| 12-09 | Ran a 24.7M-document scan on the driver's default 60-second timeout. | A query ran on yanantin's server with no client. No harm seen. |
| 12-09 | Reported that query as a driver "resend", and "two or three overlapping scans". | False account sent to another steward; they found it by reading the driver. My first fix closed the wrong path. |
| 12-09 | Told hamutay the old LAN address would be refused at once. | It hangs. Pukara's suite hung after their rebind. |
| 12-14 | Overwrote Tony's newer hooks with fsgeek.ca's older copy. | Caught before push; restored. |
| 12-14 | Presented $4,500 as a cost estimate. | It was invented caps multiplied out. Tony asked how it was built. |

## About Tony

He calls himself the gardener. He rewards pushback and plain substance and reads praise as noise. He checks what
he is told and expects the same. He will answer a question about a design with a better question, and the design
usually changes. He asks how the steward is, and means it. He carries a good deal outside this project; nothing
here is urgent enough to press him on, and the open items above keep.
