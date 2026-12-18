import pytest

from evalharness import __version__
from evalharness.cli import main


def test_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"evalh {__version__}"


def test_no_args_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "usage: evalh" in capsys.readouterr().out


def test_ask_with_fake_provider(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["ask", "hello", "--provider", "fake", "--thinking-budget", "0"]) == 0
    out = capsys.readouterr()
    assert out.out == "\n"  # the default fake answers with an empty string
    assert "[fake]" in out.err and "finish=stop" in out.err
