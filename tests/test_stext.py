"""SHIPS-RII `stext` parsing and exact matching.

These check the claims the coverage report makes: the reference is the `SHIPS-RII`
row at 30 kt / 24 h and nothing else, display tokens and sentinels never become
probabilities, a file that cannot be read cleanly fails rather than being guessed at,
matching is exact on the full stem, and the audit cannot read outcome labels.

Fixtures are unmodified public NHC files: the 2026 real-time capture and the
2016-2023 MESSAGES archive.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
import pytest

from tcri import shipsrii
from tcri.parse import stext

FIXTURES = Path(__file__).parent / "fixtures" / "stext"


def parse(name: str) -> stext.StextRecord:
    return stext.parse_file(FIXTURES / name)


# ----------------------------------------------------------------- parsing


def test_matrix_layout_reads_ships_rii_not_consensus():
    # Blas 2016: SHIPS-RII 34.1%, Consensus 31.2%, Bayesian also 34.1% at 30/24.
    record = parse("16070318EP0316_ships.txt")
    assert record.status == "ok" and record.layout == "matrix"
    assert record.rii_30_24 == pytest.approx(0.341)
    assert record.atcf_id == "EP032016" and record.init_iso == "2016-07-03T18:00:00Z"


def test_2026_matrix_with_extra_rows_and_display_tokens():
    # This file carries LOST, DIS, xx.x and xxx.x elsewhere, a 65/72 column, and
    # DTOPS/SDCON rows. SHIPS-RII is 0.0% at 30/24; Consensus is 0.4% and DTOPS 1.0%.
    record = parse("26061612AL0126_ships.txt")
    text = (FIXTURES / "26061612AL0126_ships.txt").read_text()
    assert all(token in text for token in ("LOST", "DIS", "xx.x", "xxx.x"))
    assert record.status == "ok"
    assert record.rii_30_24 == 0.0


def test_misaligned_dtops_row_does_not_fail_the_file():
    # Calvin 2023: the DTOPS row is printed wider than the matrix header.
    record = parse("23071700EP0323_ships.txt")
    assert record.status == "ok" and record.rii_30_24 == 0.0


def test_legacy_layout_whole_percent():
    record = parse("16011400AL0116_ships.txt")
    assert record.status == "ok" and record.layout == "legacy"
    assert record.token == "3%"
    assert record.rii_30_24 == 0.03


@pytest.mark.parametrize(
    "name,layout",
    [("16052800AL0216_ships.txt", "matrix"), ("16011518AL0116_ships.txt", "legacy")],
)
def test_all_nine_sentinel_is_missing_not_a_probability(name, layout):
    record = parse(name)
    assert record.layout == layout
    assert record.status == "missing_probability"
    assert record.rii_30_24 is None
    assert "sentinel" in record.reason


def test_zero_byte_archive_file_is_empty_not_failed():
    record = parse("17072612EP0717_ships.txt")
    assert record.status == "empty" and record.rii_30_24 is None


@pytest.mark.parametrize("token", ["LOST", "DIS", "xx.x", "xxx.x", "N/A", "999.0%", "9999%"])
def test_status_tokens_never_become_values(token):
    value, reason = stext.parse_cell(token)
    assert value is None and reason


def test_unknown_token_is_an_error():
    with pytest.raises(ValueError):
        stext.parse_cell("3.4")  # no percent sign: not a recognized cell


def _edited_copy(tmp_path: Path, name: str, old: str, new: str) -> Path:
    text = (FIXTURES / name).read_text()
    assert text.count(old) == 1
    target = tmp_path / name
    target.write_text(text.replace(old, new))
    return target


def test_status_token_in_reference_cell_is_missing(tmp_path):
    path = _edited_copy(
        tmp_path, "16070318EP0316_ships.txt",
        "   SHIPS-RII:    21.5%   38.9%   34.1%", "   SHIPS-RII:    21.5%   38.9%     N/A",
    )
    record = stext.parse_file(path)
    assert record.status == "missing_probability" and record.rii_30_24 is None


def test_blank_cell_does_not_shift_columns(tmp_path):
    # Blank the 25/24 cell: 34.1% must still land in 30/24, not move left.
    path = _edited_copy(
        tmp_path, "16070318EP0316_ships.txt",
        "   SHIPS-RII:    21.5%   38.9%   34.1%", "   SHIPS-RII:    21.5%           34.1%",
    )
    record = stext.parse_file(path)
    assert record.rii_30_24 == pytest.approx(0.341)


def test_matrix_disagreeing_with_whole_percent_line_fails(tmp_path):
    path = _edited_copy(
        tmp_path, "16070318EP0316_ships.txt",
        "   SHIPS-RII:    21.5%   38.9%   34.1%", "   SHIPS-RII:    21.5%   38.9%   31.2%",
    )
    record = stext.parse_file(path)
    assert record.status == "failed" and "disagrees" in record.reason


def test_banner_disagreeing_with_filename_fails(tmp_path):
    source = FIXTURES / "16070318EP0316_ships.txt"
    target = tmp_path / "16070400EP0316_ships.txt"
    shutil.copy(source, target)
    assert stext.parse_file(target).status == "failed"


def test_missing_reference_row_fails(tmp_path):
    path = _edited_copy(tmp_path, "16070318EP0316_ships.txt", "   SHIPS-RII:", "   SHIPS-XXX:")
    record = stext.parse_file(path)
    assert record.status == "failed" and "SHIPS-RII" in record.reason


# ---------------------------------------------------------------- matching


def _record(stem: str, probability: float | None = 0.1) -> stext.StextRecord:
    name = f"{stem}_ships.txt"
    match = stext.STEM_RE.match(name)
    yy, mm, dd, hh, basin, number, season_yy = match.groups()
    return stext.StextRecord(
        filename=name, stem=stem, atcf_id=f"{basin}{number}20{season_yy}", basin=basin,
        storm_number=int(number), season=2000 + int(season_yy),
        init_iso=f"20{yy}-{mm}-{dd}T{hh}:00:00Z",
        status="ok" if probability is not None else "missing_probability",
        layout="matrix", rii_30_24=probability,
    )


def _cases(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"atcf_id": atcf, "physical_id": physical, "basin": atcf[:2], "season": int(atcf[-4:]),
             "init_iso": init, "partition": "validation"}
            for atcf, physical, init in rows
        ]
    )


def _mapping(pairs: list[tuple[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(pairs, columns=["atcf_id", "physical_id"])


def test_match_is_on_full_stem_not_storm_number():
    cases = _cases([("AL052016", "AL052016", "2016-08-01T00:00:00Z")])
    records = [
        _record("16080100EP0516"),  # same number and time, other basin
        _record("17080100AL0517"),  # same number, other season
        _record("16080106AL0516"),  # same storm, other time
        _record("16080100AL9116"),  # an invest at the same time
        _record("16080200AL9116", 0.9),  # the same invest number reused later
    ]
    result = shipsrii.match(records, cases, _mapping([("AL052016", "AL052016")]))
    assert result.matched["stem"].isna().all()
    reasons = dict(zip(result.files["stem"], result.files["unmatched_reason"]))
    assert reasons["16080100AL9116"] == reasons["16080200AL9116"] == "invest identifier 90-99"
    assert reasons["16080106AL0516"] == "numbered storm, no eligible case at this time"

    result = shipsrii.match(records + [_record("16080100AL0516", 0.25)], cases, _mapping([]))
    row = result.matched.iloc[0]
    assert row["stem"] == "16080100AL0516" and row["rii_30_24"] == 0.25
    assert row["match_method"] == "atcf_id"


def test_match_through_physical_cyclone_only_when_own_identifier_has_no_file():
    # A basin crossing: the case is filed under EP, guidance under the AL identifier.
    cases = _cases([
        ("EP182016", "AL142016", "2016-09-10T00:00:00Z"),
        ("EP182016", "AL142016", "2016-09-10T06:00:00Z"),
    ])
    mapping = _mapping([("AL142016", "AL142016"), ("EP182016", "AL142016")])
    records = [_record("16091000AL1416", 0.2), _record("16091006AL1416", 0.3), _record("16091006EP1816", 0.4)]
    matched = shipsrii.match(records, cases, mapping).matched.set_index("init_iso")
    assert matched.loc["2016-09-10T00:00:00Z", "match_method"] == "physical_id"
    assert matched.loc["2016-09-10T00:00:00Z", "rii_30_24"] == 0.2
    # The file's own basin is carried, so basin-separate scoring can see the mismatch.
    assert matched.loc["2016-09-10T00:00:00Z", "file_basin"] == "AL"
    assert matched.loc["2016-09-10T00:00:00Z", "basin"] == "EP"
    # Its own identifier wins when both exist.
    assert matched.loc["2016-09-10T06:00:00Z", "stem"] == "16091006EP1816"


def test_ambiguous_alternate_files_fail_loudly():
    cases = _cases([("AL142016", "P1", "2016-09-10T00:00:00Z")])
    mapping = _mapping([("AL142016", "P1"), ("EP182016", "P1"), ("CP012016", "P1")])
    records = [_record("16091000EP1816"), _record("16091000CP0116")]
    with pytest.raises(ValueError, match="ambiguous"):
        shipsrii.match(records, cases, mapping)


def test_duplicate_stems_dropped_only_when_byte_identical(tmp_path):
    name = "16070318EP0316_ships.txt"
    for year in ("2016", "2017"):
        (tmp_path / year).mkdir()
        shutil.copy(FIXTURES / name, tmp_path / year / name)
    records, duplicates = shipsrii.parse_archive(tmp_path)
    assert len(records) == 1 and duplicates == 1
    (tmp_path / "2017" / name).write_text((FIXTURES / name).read_text() + "\n")
    with pytest.raises(ValueError, match="differs"):
        shipsrii.parse_archive(tmp_path)


def test_duplicate_stems_refused_by_match():
    cases = _cases([("AL052016", "AL052016", "2016-08-01T00:00:00Z")])
    with pytest.raises(ValueError, match="duplicate"):
        shipsrii.match([_record("16080100AL0516"), _record("16080100AL0516")], cases, _mapping([]))


def test_missing_probability_counts_as_file_but_not_coverage():
    cases = _cases([
        ("AL052016", "AL052016", "2016-08-01T00:00:00Z"),
        ("AL052016", "AL052016", "2016-08-01T06:00:00Z"),
    ])
    records = [_record("16080100AL0516", None), _record("16080106AL0516", 0.1)]
    table = shipsrii.coverage_table(shipsrii.match(records, cases, _mapping([])))
    row = table.iloc[0]
    assert (row["eligible"], row["with_file"], row["with_probability"]) == (2, 2, 1)
    assert row["coverage"] == 0.5


@pytest.mark.parametrize("label_column", ["ri_label", "delta_vmax_kt", "bt_vmax_outcome"])
def test_audit_refuses_a_case_table_with_labels(label_column):
    cases = _cases([("AL052016", "AL052016", "2016-08-01T00:00:00Z")])
    cases[label_column] = 1.0
    with pytest.raises(ValueError, match="identifiers only"):
        shipsrii.match([_record("16080100AL0516")], cases, _mapping([]))


def test_case_keys_drops_labels_and_out_of_range_seasons():
    frame = _cases([
        ("AL052015", "AL052015", "2015-08-01T00:00:00Z"),
        ("AL052023", "AL052023", "2023-08-01T00:00:00Z"),
    ]).assign(ri_label=[0.0, 1.0], delta_vmax_kt=[5.0, 35.0])
    keys = shipsrii.case_keys(frame)
    assert list(keys.columns) == list(shipsrii.KEY_COLUMNS)
    assert keys["season"].tolist() == [2023]
