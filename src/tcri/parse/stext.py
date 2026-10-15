"""Parser for NHC SHIPS `stext` files: the SHIPS-RII rapid-intensification probability.

The study's secondary reference is the operational SHIPS-RII probability of a 30 kt
increase in 24 h. `stext` is human-readable guidance, not a rectangular table, so this
parser anchors on headings and column positions and refuses anything it does not
recognize. A wrong probability attached to a case would contaminate the reference
without any visible symptom, so a file that does not parse cleanly is reported as
`failed` with a reason, never guessed at.

Two layouts occur in the 2016-2023 archive and the 2026 capture:

* `matrix`: the `Matrix of RI probabilities`, with rows `SHIPS-RII`, `Logistic`,
  `Bayesian`, `Consensus`, and from about 2023 `DTOPS` and `SDCON`. Values carry one
  decimal. Only the `SHIPS-RII` row is the reference; `Consensus` averages other
  models and is never substituted for it. The separate `SHIPS Prob RI for 30kt/ 24hr`
  line prints the same SHIPS-RII value rounded to a whole percent and is used as a
  cross-check: a disagreement fails the file.
* `legacy`: early-2016 off-season files run with the 2013 RI index print only
  `Prob of RI for 30 kt RI threshold=  3%`, a single-model whole-percent value with no
  matrix. That index is the SHIPS-RII of its day.

The `PRELIM RI PROB` line under the forecast table is a different, preliminary
quantity and is never read.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

STEM_RE = re.compile(r"^(\d{2})(\d{2})(\d{2})(\d{2})(AL|EP|CP)(\d{2})(\d{2})_ships\.txt$")

# Banner line: `*  BLAS        EP032016  07/03/16  18 UTC        *`. The ATCF identifier and
# the time are the anchors; storm names vary.
HEADER_RE = re.compile(r"^\s*\*.*?\b((AL|EP|CP)(\d{2})(\d{4}))\s+(\d{2})/(\d{2})/(\d{2})\s+(\d{2}) UTC\s*\*\s*$")

MATRIX_TITLE = "Matrix of RI probabilities"
MATRIX_HEADER_RE = re.compile(r"^\s*RI \(kt / h\)\s*\|")
MATRIX_ROW_RE = re.compile(r"^\s*([A-Za-z][A-Za-z-]*):")
CROSSCHECK_RE = re.compile(r"^\s*SHIPS Prob RI for 30kt/ 24hr RI threshold=\s*(\S+)")
LEGACY_RE = re.compile(r"^\s*Prob of RI for (\d+) kt RI threshold=\s*(\S+)")

REFERENCE_ROW = "SHIPS-RII"
REFERENCE_THRESHOLD = "30/24"

PERCENT_RE = re.compile(r"^(\d+(?:\.\d)?)%$")

# Display tokens the data dictionary lists as status or missing, never measurements.
STATUS_TOKENS = frozenset({"LOST", "DIS", "xx.x", "xxx.x", "N/A"})


@dataclass
class StextRecord:
    filename: str
    stem: str
    atcf_id: str  # basin + number + season, from the filename
    basin: str
    storm_number: int
    season: int
    init_iso: str
    status: str  # ok | missing_probability | no_ri_table | empty | failed
    layout: str | None = None  # matrix | legacy
    rii_30_24: float | None = None  # probability in [0, 1]
    token: str | None = None  # the raw 30/24 SHIPS-RII cell
    reason: str = ""
    # Other SHIPS-RII thresholds present in the matrix; stored, not used by the reference.
    rii_other: dict[str, float | None] = field(default_factory=dict)


def parse_cell(token: str) -> tuple[float | None, str | None]:
    """Return (probability, missing_reason). Raises ValueError on an unknown token."""
    if token in STATUS_TOKENS:
        return None, f"status token {token}"
    match = PERCENT_RE.match(token)
    if not match:
        raise ValueError(f"unrecognized probability token {token!r}")
    percent = float(match.group(1))
    # All-9 numeric sentinels (999.0%, 999%) and anything above 100 are not probabilities.
    if percent > 100.0:
        return None, f"numeric sentinel {token}"
    return percent / 100.0, None


def _matrix(lines: list[str], start: int) -> dict[str, dict[str, str]]:
    """Read the RI matrix: {row label: {threshold: raw token}}, the reference row by position.

    Each token is assigned to the header column whose `|`-delimited span contains the
    token's last character, so a blank cell cannot shift later values into the wrong
    threshold.
    """
    header_index = next(
        (i for i in range(start, min(start + 4, len(lines))) if MATRIX_HEADER_RE.match(lines[i])), None
    )
    if header_index is None:
        raise ValueError("matrix header not found")
    header = lines[header_index]
    pipes = [i for i, char in enumerate(header) if char == "|"]
    labels = [part.strip() for part in header[pipes[0] + 1:].split("|")]
    if not all(re.fullmatch(r"\d+/\d+", label) for label in labels):
        raise ValueError(f"unexpected matrix header {header.strip()!r}")
    # Column i spans from its opening pipe to the next one; the last runs to line end.
    bounds = [(pipes[i], pipes[i + 1] if i + 1 < len(pipes) else 10_000) for i in range(len(labels))]

    rows: dict[str, dict[str, str]] = {}
    index = header_index + 1
    if index < len(lines) and set(lines[index].strip()) == {"-"}:
        index += 1
    while index < len(lines) and lines[index].strip():
        line = lines[index]
        match = MATRIX_ROW_RE.match(line)
        if not match:
            raise ValueError(f"unexpected matrix row {line.strip()[:40]!r}")
        cells: dict[str, str] = {}
        rows[match.group(1)] = cells
        index += 1
        # Only the reference row is read by position. Other rows are recorded by label
        # alone: some 2023 files print a DTOPS row wider than the header, and a defect
        # in a row the reference never uses must not fail the file.
        if match.group(1) != REFERENCE_ROW:
            continue
        for token in re.finditer(r"\S+", line[match.end():]):
            end = match.end() + token.end() - 1
            column = next((i for i, (lo, hi) in enumerate(bounds) if lo < end < hi), None)
            if column is None or labels[column] in cells:
                raise ValueError(f"cannot place token {token.group()!r} in row {match.group(1)}")
            cells[labels[column]] = token.group()
    return rows


def parse_file(path: Path) -> StextRecord:
    stem_match = STEM_RE.match(path.name)
    if not stem_match:
        raise ValueError(f"not an stext filename: {path.name}")
    yy, mm, dd, hh, basin, number, season_yy = stem_match.groups()
    init = datetime(2000 + int(yy), int(mm), int(dd), int(hh), tzinfo=timezone.utc)
    record = StextRecord(
        filename=path.name,
        stem=path.name[:14],
        atcf_id=f"{basin}{number}20{season_yy}",
        basin=basin,
        storm_number=int(number),
        season=2000 + int(season_yy),
        init_iso=init.strftime("%Y-%m-%dT%H:%M:%SZ"),
        status="failed",
    )

    # The archive holds zero-byte files the server lists as such; they are absent
    # guidance, not parse failures.
    if path.stat().st_size == 0:
        record.status = "empty"
        record.reason = "zero-byte file"
        return record
    lines = path.read_text(encoding="latin-1").splitlines()

    header = next((HEADER_RE.match(line) for line in lines[:8] if HEADER_RE.match(line)), None)
    if header is None:
        record.reason = "banner with ATCF identifier and time not found"
        return record
    banner_id = header.group(1)
    mo, da, yr, hr = (int(header.group(i)) for i in (5, 6, 7, 8))
    banner_init = datetime(2000 + yr, mo, da, hr, tzinfo=timezone.utc)
    if banner_id != record.atcf_id or banner_init != init:
        record.reason = f"banner {banner_id} {banner_init:%Y-%m-%dT%HZ} disagrees with filename"
        return record

    try:
        matrix_at = next((i for i, line in enumerate(lines) if line.strip() == MATRIX_TITLE), None)
        if matrix_at is not None:
            return _from_matrix(record, lines, matrix_at)
        legacy = [LEGACY_RE.match(line) for line in lines]
        legacy = [match for match in legacy if match and match.group(1) == "30"]
        if legacy:
            return _from_legacy(record, legacy)
    except ValueError as exc:
        record.reason = str(exc)
        return record

    record.status = "no_ri_table"
    record.reason = "neither the RI matrix nor the legacy RI line is present"
    return record


def _from_matrix(record: StextRecord, lines: list[str], matrix_at: int) -> StextRecord:
    record.layout = "matrix"
    rows = _matrix(lines, matrix_at + 1)
    if REFERENCE_ROW not in rows:
        raise ValueError(f"matrix has no {REFERENCE_ROW} row (rows: {sorted(rows)})")
    reference = rows[REFERENCE_ROW]
    if REFERENCE_THRESHOLD not in reference:
        raise ValueError(f"{REFERENCE_ROW} row has no {REFERENCE_THRESHOLD} cell")
    for label, token in reference.items():
        if label != REFERENCE_THRESHOLD:
            record.rii_other[label] = parse_cell(token)[0]

    record.token = reference[REFERENCE_THRESHOLD]
    value, missing = parse_cell(record.token)

    crosscheck = [CROSSCHECK_RE.match(line) for line in lines]
    crosscheck = [match.group(1) for match in crosscheck if match]
    if len(crosscheck) > 1:
        raise ValueError("more than one 30kt/24hr SHIPS Prob RI line")
    if crosscheck and value is not None:
        whole, whole_missing = parse_cell(crosscheck[0])
        if whole is None or abs(whole - value) > 0.0051:
            raise ValueError(
                f"matrix {REFERENCE_ROW} {record.token} disagrees with the 30kt/24hr line {crosscheck[0]}"
            )
    return _finish(record, value, missing)


def _from_legacy(record: StextRecord, matches: list[re.Match]) -> StextRecord:
    record.layout = "legacy"
    if len(matches) > 1:
        raise ValueError("more than one legacy 30 kt RI line")
    record.token = matches[0].group(2)
    value, missing = parse_cell(record.token)
    return _finish(record, value, missing)


def _finish(record: StextRecord, value: float | None, missing: str | None) -> StextRecord:
    record.rii_30_24 = value
    record.status = "ok" if value is not None else "missing_probability"
    record.reason = missing or ""
    return record


def parse_directory(directory: Path) -> list[StextRecord]:
    return [parse_file(path) for path in sorted(directory.glob("*_ships.txt"))]
