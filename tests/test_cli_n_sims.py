"""Regression tests for rejecting non-positive --n-sims on the CLI."""

import pytest

from touchline.cli import main


@pytest.mark.parametrize("command", ["simulate", "demo", "stress"])
@pytest.mark.parametrize("n", ["0", "-5"])
def test_nonpositive_n_sims_is_usage_error(command, n, capsys):
    with pytest.raises(SystemExit) as exc:
        main([command, "--n-sims", n])
    assert exc.value.code == 2
    assert "must be a positive integer" in capsys.readouterr().err
