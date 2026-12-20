"""football-data.co.uk CSV parser oracles."""

from touchline.parse.football_data_uk import parse_football_data_uk_csv

CSV = """Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HTHG,HTAG,HS,AS,HST,AST,HC,AC,HF,AF,HY,AY,HR,AR,Referee
E0,12/08/2022,Crystal Palace,Arsenal,0,2,A,0,1,10,12,3,5,4,6,11,9,2,1,0,0,A Taylor
SP1,13/08/2022,Osasuna,Sevilla,2,1,H,1,0,9,14,4,4,3,7,15,13,3,2,1,0,J Munuera
XX9,13/08/2022,Unknown,Team,1,1,D,0,0,,,,,,,,,,,,,
E0,13/08/2022,Fulham,Liverpool,,,,,,,,,,,,,,,,,,
"""


def test_parses_valid_rows_and_counts_malformed():
    matches, malformed = parse_football_data_uk_csv(CSV)
    # Two valid rows (E0 + SP1). The XX9 row has an unknown division and the last
    # row has no goals, so both are malformed and skipped, not coerced.
    assert len(matches) == 2
    assert malformed == 2


def test_competition_mapping_and_result():
    matches, _ = parse_football_data_uk_csv(CSV)
    palace = matches[0]
    assert palace.competition_code == "EPL"
    assert palace.result == "A"
    assert palace.away_shots == 12
    assert palace.home_reds == 0
    osasuna = matches[1]
    assert osasuna.competition_code == "LALIGA"
    assert osasuna.away_reds == 0
    assert osasuna.home_reds == 1


def test_season_derivation_from_august_date():
    matches, _ = parse_football_data_uk_csv(CSV)
    # August 2022 belongs to the 2022-2023 season.
    assert matches[0].season == "2022-2023"


def test_unique_key_is_stable_and_distinct():
    matches, _ = parse_football_data_uk_csv(CSV)
    keys = {m.unique_key() for m in matches}
    assert len(keys) == 2
    assert "EPL|2022-2023|2022-08-12|Crystal Palace|Arsenal" in keys


def test_short_rows_do_not_abort_ingestion():
    source = (
        "Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HS\n"
        "E0,12/08/2022,Crystal Palace,Arsenal,0,2\n"
        "E0,13/08/2022,Fulham,Liverpool,2\n"
        "E0,14/08/2022,Chelsea,Tottenham,2,2,D,16\n"
    )
    matches, malformed = parse_football_data_uk_csv(source)
    assert malformed == 1
    assert [(m.home_team, m.result, m.home_shots) for m in matches] == [
        ("Crystal Palace", "A", None),
        ("Chelsea", "D", 16),
    ]


def test_fractional_and_nonfinite_counts_are_not_match_results():
    source = (
        "Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,HS,AS\n"
        "E0,12/08/2022,Palace,Arsenal,1.5,2,10,12\n"
        "E0,13/08/2022,Fulham,Liverpool,inf,1,8,9\n"
        "E0,14/08/2022,Chelsea,Tottenham,-1,2,2,3\n"
        "E0,15/08/2022,Everton,Leeds,2.0,2,3.1,Infinity\n"
    )
    matches, malformed = parse_football_data_uk_csv(source)
    assert malformed == 3
    assert [(m.home_team, m.fthg, m.home_shots, m.away_shots) for m in matches] == [
        ("Everton", 2, None, None),
    ]


def test_date_column_can_be_truncated_without_losing_other_results():
    source = (
        "Div,HomeTeam,AwayTeam,FTHG,FTAG,Date\n"
        "E0,Palace,Arsenal,0,2\n"
        "E0,Chelsea,Tottenham,2,2,14/08/2022\n"
    )
    matches, malformed = parse_football_data_uk_csv(source, season_hint="2022-2023")
    assert malformed == 0
    assert [(m.home_team, m.season, m.result) for m in matches] == [
        ("Palace", "2022-2023", "A"),
        ("Chelsea", "2022-2023", "D"),
    ]
    assert matches[0].match_date is None
    assert matches[1].match_date.isoformat() == "2022-08-14"


def test_utf8_bom_does_not_hide_the_division_header():
    expected = parse_football_data_uk_csv(CSV)
    export = "\ufeff" + CSV
    assert parse_football_data_uk_csv(export.encode("utf-8")) == expected
    assert parse_football_data_uk_csv(export) == expected
