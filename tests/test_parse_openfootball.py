from touchline.parse.openfootball import parse_openfootball


def test_modern_matchday_keeps_full_time_score_and_separate_team_names():
    first = "    20:00  North City v South Town  3-1 (2-0)"
    second = "           Athletic FC v Queens Park  0-0"
    matches, skipped = parse_openfootball(
        f"▪ Matchday 1\n  Fri Aug 21 2026\n{first}\n{second}\n"
        "  Sat Aug 22\n    15:00  West County v East Rovers\n"
    )
    assert skipped == 1
    assert [(m.home_team, m.away_team, m.home_goals, m.away_goals, m.date_text, m.raw)
            for m in matches] == [
        ("North City", "South Town", 3, 1, "Fri Aug 21 2026", first),
        ("Athletic FC", "Queens Park", 0, 0, "Fri Aug 21 2026", second),
    ]


def test_legacy_bracket_dates_and_colon_scores_still_work():
    matches, skipped = parse_openfootball(
        "[Fri Aug/12]\nRound 1\nFoo City 3:1 Bar Town\nBaz FC 0-0 Qux FC\n"
    )
    assert skipped == 0
    assert [m.result for m in matches] == ["H", "D"]
    assert all(m.date_text == "Fri Aug/12" for m in matches)


def test_new_matchday_does_not_inherit_date_from_previous_round():
    matches, skipped = parse_openfootball(
        "▪ Matchday 1\nMon Aug 24\nA FC v B FC 1-0\n"
        "▪ Matchday 2\nC FC v D FC 2-1\n"
    )
    assert skipped == 0
    assert [match.date_text for match in matches] == ["Mon Aug 24", None]
