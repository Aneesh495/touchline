"""Statistical dictionary loads, validates, and stays consistent with prose."""

import json
import tempfile
from pathlib import Path

from touchline.dictionary import load_dictionary, validate_dictionary


def test_dictionary_loads_and_has_core_measures():
    d = load_dictionary()
    for name in ("xg", "action_value", "expected_threat", "points"):
        assert name in d


def test_dictionary_is_well_formed():
    assert validate_dictionary() == []


def test_ratio_measures_have_denominators():
    d = load_dictionary()
    for m in d.values():
        if m.unit == "ratio":
            assert m.denominator, f"{m.name} is a ratio without a denominator"


def test_xg_excludes_shootouts():
    d = load_dictionary()
    assert "shootout kicks" in d["xg"].exclusions

def test_duplicate_measure_names_cannot_silently_replace_definitions():
    record = {"name": "example", "grain": "event", "unit": "count", "numerator": "events"}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "dictionary.json"
        path.write_text(json.dumps({"measures": [record, {**record, "grain": "match"}]}))
        try:
            load_dictionary(path)
        except ValueError as exc:
            assert "duplicate" in str(exc).lower()
            assert "example" in str(exc)
        else:
            raise AssertionError("duplicate names silently accepted")
        assert any("duplicate" in problem.lower() for problem in validate_dictionary(path))
