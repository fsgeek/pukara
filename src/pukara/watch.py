"""The watch: can a reader of the database see cleartext labels?

This checks the OUTCOME, not the code. It does not ask whether an
obfuscator is configured, imported, or tested. It logs in to each database
as a reader would and looks at what is stored.

A label passes only if it has the shape SchemaMap produces: ``c_`` or
``f_`` followed by the 32 hex digits of a version-5 UUID. Anything else is
cleartext, except the five ArangoDB metadata keys (_key, _id, _rev, _from,
_to) and ArangoDB's own built-in system collections. The rule is the
positive shape, not a list of known words, so a new semantic name cannot
slip past by being unfamiliar.

Exit status:
    0  every target was fully checked and every label seen has the shape
    1  cleartext labels were found (whatever else happened)
    2  no cleartext found, but at least one target was not fully checked

Unknown is not green. An unreachable target, a failed credential, an
empty database, or a sampled (partial) scan is reported as not checked.
Findings made before an error are still reported.

Exit 0 is a narrow statement: the labels this account could see, in the
database named on the report line, have the opaque shape. It is NOT a
statement that the schema is hidden. Declared, not hidden (most of this
list is from Codex's adversarial review, 2026-12-06):
    - Values, and _key values. Opaque labels over plaintext pass.
    - Nested keys below the top level of a document.
    - View, index, graph, analyzer and validation-rule definitions, any
      of which can name fields in the clear.
    - Shape is not provenance. A label hand-built to match the pattern,
      or one derived from a guessable namespace key, passes.
    - Collections the watch's account cannot see are not listed by the
      server and so are never examined. The account must be able to read
      everything the writers can write.
    - The target list is whatever watch.ini says. Pointing a section at
      the wrong database yields a true report about the wrong database;
      each report line therefore prints the URL and database it used.
    - It examines what is stored, not what the next write will store.
    - Nothing here notices that the watch did not run.

A scan is one request, sent once. The server is told to abandon it at the
same deadline the client uses (AQL max_runtime), so a scan the watch has
given up on does not keep running against someone else's database. The
first live run (2026-12-09, 24.7M documents) used the driver's defaults:
the client gave up at 60 seconds and the query went on executing on the
server after the watch had exited. (An earlier version of this note said
the driver had re-sent the query. That was not established: the one
query seen running had a runtime matching the original request.)

It never retrieves a stored value: the only query returns attribute names.

Usage:
    python -m pukara.watch [path/to/watch.ini]

watch.ini has one section per target:

    [apacheta]
    url = http://127.0.0.1:8529
    database = apacheta
    username = <a read-only user>
    password = <its password>
    sample = 0        ; optional: scan only this many documents per
                      ; collection. Non-zero makes the target PARTIAL.
    timeout = 900     ; optional: seconds allowed per collection scan.
"""

from __future__ import annotations

import configparser
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

_DEFAULT_CONFIG = Path(__file__).resolve().parent.parent.parent / "config" / "watch.ini"

# uuid5().hex: version nibble 5, variant nibble 8/9/a/b.
_UUID5_HEX = r"[0-9a-f]{12}5[0-9a-f]{3}[89ab][0-9a-f]{15}"
_OPAQUE_COLLECTION = re.compile(rf"c_{_UUID5_HEX}")
_OPAQUE_FIELD = re.compile(rf"f_{_UUID5_HEX}")

# Exactly the keys SchemaMap leaves alone. Any other underscore-prefixed
# attribute is an application label and is judged like the rest.
_METADATA_KEYS = frozenset({"_key", "_id", "_rev", "_from", "_to"})

# System collections ArangoDB itself creates. A system collection outside
# this set was made by someone, and its name is judged.
_BUILTIN_SYSTEM = frozenset({
    "_analyzers", "_appbundles", "_apps", "_aqlfunctions", "_fishbowl",
    "_frontend", "_graphs", "_jobs", "_pregel_queries", "_queues",
    "_statistics", "_statistics15", "_statisticsRaw", "_users",
})

DEFAULT_TIMEOUT = 900

# Attribute names only; no stored value leaves the server.
_KEYS_FULL_AQL = """
FOR d IN @@collection
    FOR a IN ATTRIBUTES(d)
        COLLECT name = a
        RETURN name
"""
_KEYS_SAMPLE_AQL = """
FOR d IN @@collection
    LIMIT @sample
    FOR a IN ATTRIBUTES(d)
        COLLECT name = a
        RETURN name
"""


def collection_is_opaque(name: str) -> bool:
    return bool(_OPAQUE_COLLECTION.fullmatch(name))


def field_is_opaque(name: str) -> bool:
    return bool(_OPAQUE_FIELD.fullmatch(name))


@dataclass
class TargetReport:
    name: str
    where: str = ""
    checked: bool = False
    partial: bool = False
    error: str = ""
    collections: int = 0
    cleartext_collections: list[str] = field(default_factory=list)
    fields: int = 0
    cleartext_fields: dict[str, list[str]] = field(default_factory=dict)

    @property
    def found_cleartext(self) -> bool:
        return bool(self.cleartext_collections or self.cleartext_fields)

    @property
    def clean(self) -> bool:
        return self.checked and not self.partial and not self.found_cleartext


def check_target(
    name: str,
    url: str,
    database: str,
    username: str,
    password: str,
    sample: int = 0,
    timeout: int = DEFAULT_TIMEOUT,
) -> TargetReport:
    report = TargetReport(name=name, where=f"{url} db={database}", partial=sample > 0)
    try:
        from arango import ArangoClient
        from arango.http import DefaultHTTPClient

        # One attempt, no silent re-send: a retried scan is a second scan.
        # The driver re-sends in two places. Its HTTP adapter retries only
        # GET/HEAD/OPTIONS (retry_attempts). Its connection loop re-sends
        # ANY request, POSTs included, on a dropped connection, up to
        # resolver_max_tries times (default 3). An AQL scan is a POST, so
        # the second one is the one that matters. (Found by yanantin's
        # steward reading the driver, 2026-12-10.)
        http = DefaultHTTPClient(request_timeout=timeout + 30, retry_attempts=1)
        db = ArangoClient(hosts=url, http_client=http, resolver_max_tries=1).db(
            database, username=username, password=password
        )
        listing = sorted(db.collections(), key=lambda c: c["name"])
        for entry in listing:
            collection = entry["name"]
            if entry["system"] and collection in _BUILTIN_SYSTEM:
                continue
            report.collections += 1
            if not collection_is_opaque(collection):
                report.cleartext_collections.append(collection)
            if sample > 0:
                cursor = db.aql.execute(
                    _KEYS_SAMPLE_AQL,
                    bind_vars={"@collection": collection, "sample": sample},
                    max_runtime=timeout,
                )
            else:
                cursor = db.aql.execute(
                    _KEYS_FULL_AQL,
                    bind_vars={"@collection": collection},
                    max_runtime=timeout,
                )
            keys = [k for k in cursor if k not in _METADATA_KEYS]
            report.fields += len(keys)
            clear = sorted(k for k in keys if not field_is_opaque(k))
            if clear:
                report.cleartext_fields[collection] = clear
        if report.collections == 0:
            report.error = "no collections visible to this account; nothing was examined"
        else:
            report.checked = True
    except Exception as exc:  # any failure means "not checked", never "fine"
        report.error = f"{type(exc).__name__}: {exc}"
    return report


def render(report: TargetReport) -> str:
    """Report lines. Names from the database are printed with repr()."""
    head = f"{report.name} [{report.where}]"
    lines = []
    if report.found_cleartext:
        lines.append(
            f"CLEARTEXT  {head}: "
            f"{len(report.cleartext_collections)} of {report.collections} collection names, "
            f"{sum(len(v) for v in report.cleartext_fields.values())} field labels "
            f"across {len(report.cleartext_fields)} collections"
        )
        for collection in report.cleartext_collections[:10]:
            lines.append(f"    collection  {collection!r}")
        for collection, keys in list(report.cleartext_fields.items())[:10]:
            lines.append(f"    fields in {collection!r}: {', '.join(repr(k) for k in keys[:8])}")
    if not report.checked:
        lines.append(f"UNCHECKED  {head}: {report.error!r}")
    elif report.partial:
        lines.append(f"PARTIAL    {head}: sampled scan; not a full check")
    elif not report.found_cleartext:
        lines.append(
            f"OPAQUE     {head}: {report.collections} collections, "
            f"{report.fields} field labels, all of opaque shape (values not examined)"
        )
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    path = Path(argv[1]) if len(argv) > 1 else _DEFAULT_CONFIG
    parser = configparser.ConfigParser(interpolation=None)
    try:
        found = parser.read(path)
    except configparser.Error as exc:
        print(f"UNCHECKED  no targets: {path} could not be parsed ({type(exc).__name__})")
        return 2
    if not found or not parser.sections():
        print(f"UNCHECKED  no targets: {path} is missing or empty")
        return 2

    reports = []
    for section in parser.sections():
        s = parser[section]
        try:
            report = check_target(
                section, s["url"], s["database"], s["username"], s["password"],
                sample=int(s.get("sample", "0")),
                timeout=int(s.get("timeout", str(DEFAULT_TIMEOUT))),
            )
        except (KeyError, ValueError) as bad:
            report = TargetReport(name=section, error=f"watch.ini: {bad!r}")
        reports.append(report)
        print(render(report), flush=True)

    if any(r.found_cleartext for r in reports):
        return 1
    if any(not r.clean for r in reports):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
