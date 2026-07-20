from click.testing import CliRunner

from ragdemo.cli import main


def test_cli_help_lists_eval_command():
    result = CliRunner().invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "eval" in result.output


def test_cli_eval_reports_not_yet_implemented():
    result = CliRunner().invoke(main, ["eval"])
    assert result.exit_code != 0
    assert "not yet implemented" in result.output
