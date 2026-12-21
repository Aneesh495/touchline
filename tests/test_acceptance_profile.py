"""The sample acceptance command must not advertise full-scale evidence."""

import pytest

from touchline.acceptance.run import run_acceptance
from touchline.cli import main


@pytest.mark.parametrize("profile", ["full", "typo"])
def test_cli_rejects_unsupported_acceptance_profile(tmp_path, monkeypatch, capsys, profile):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as error:
        main(["acceptance", "--run-id", "reject-profile", "--profile", profile])
    assert error.value.code == 2
    assert "only the cpu sample profile is supported" in capsys.readouterr().err
    assert not (tmp_path / "evidence").exists()


def test_direct_runner_refuses_to_label_sample_data_as_full(tmp_path, capsys):
    root = tmp_path / "evidence"
    assert run_acceptance("reject-full", "full", root=str(root)) == 2
    assert "only the cpu sample profile is supported" in capsys.readouterr().err
    assert not root.exists()
