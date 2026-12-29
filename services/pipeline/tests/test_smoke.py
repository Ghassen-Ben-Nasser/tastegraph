from typer.testing import CliRunner

from tastegraph_pipeline import __version__
from tastegraph_pipeline.cli import app

runner = CliRunner()


def test_help_lists_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in (
        "ingest",
        "images",
        "embed",
        "dedupe",
        "project",
        "load",
        "seed",
        "bench-embed",
        "version",
    ):
        assert command in result.output


def test_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.output
