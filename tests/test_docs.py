"""The documentation has to match the code."""

import importlib
import inspect
import pkgutil
import re
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import flowcount
from flowcount import cli, report
from flowcount.analytics import AlertWebhook
from flowcount.config import AppConfig, load_config
from flowcount.layout import Layout
from flowcount.web import server, stats

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
PAGES = [ROOT / "README.md", *sorted(ROOT.glob("*/*.md")), ROOT / "flowcount/sample/README.md"]
RULES = (ROOT / "docs" / "rules.md").read_text(encoding="utf-8")


def numbers_in_the_code():
    """{name: value} of every fixed number: those WRITTEN_LIKE_THIS, in modules and in classes.

    A class can have its own value for a number of its parent, such as HlsSource.TIMEOUT_MS.
    """
    found = {}
    for info in pkgutil.walk_packages(flowcount.__path__, "flowcount."):
        module = importlib.import_module(info.name)
        classes = [c for c in vars(module).values() if inspect.isclass(c)]
        for place in (module, *classes):
            for name, value in vars(place).items():
                if name[0].isupper() and name.isupper() and isinstance(value, int | float):
                    parents = getattr(place, "__mro__", ())[1:]
                    own = any(name in vars(parent) for parent in parents)
                    found[f"{place.__name__}.{name}" if own else name] = value
    return {**found, "COLUMN_SECONDS": stats.COLUMN_SECONDS, "PAUSES_S": AlertWebhook.PAUSES_S}


def numbers_on_the_page():
    """The same from the tables in rules.md."""
    rows = re.findall(r"^\| `([\w.]+)` \| ([\d., ]+) \|", RULES, flags=re.M)
    values = {name: tuple(float(n) for n in text.split(", ")) for name, text in rows}
    return {name: value if len(value) > 1 else value[0] for name, value in values.items()}


def test_the_tables_of_numbers_match_the_code():
    assert numbers_on_the_page() == numbers_in_the_code()


def commands():
    """Every flowcount command in the documentation, joined where a line ends in a backslash."""
    text = "\n".join(page.read_text(encoding="utf-8") for page in PAGES)
    blocks = re.findall(r"```bash\n(.*?)```", text, flags=re.S)
    lines = "\n".join(blocks).replace("\\\n", " ").splitlines()
    return [line.strip() for line in lines if line.strip().startswith("flowcount")]


@pytest.mark.parametrize("command", commands())
def test_every_command_is_valid(command):
    program, *arguments = shlex.split(command, comments=True)
    args = {
        "flowcount": cli.parse_arguments,
        "flowcount-web": server.parse_arguments,
        "flowcount-report": report.parse_arguments,
    }[program](arguments)
    if program == "flowcount" and (args.count_line or args.zone) and not args.layout:
        cli.choose_layout(args, SimpleNamespace(width=1440, height=1080))  # they make sense, too


def test_the_layout_in_the_readme_is_valid():
    (example,) = re.findall(r"```yaml\n(.*?)```", README, flags=re.S)
    layout = Layout.from_dict(yaml.safe_load(example))
    assert layout.lines and layout.zones


def headings(path):
    """The #anchors GitHub makes from a file's headings."""
    found = re.findall(r"^#+ (.+)$", path.read_text(encoding="utf-8"), flags=re.M)
    return {re.sub(r"[^\w -]", "", heading.lower()).replace(" ", "-") for heading in found}


def test_links_and_pictures_exist():
    for page in PAGES:
        links = re.findall(r"\]\((?!https?:)([^)\s]+)\)", page.read_text(encoding="utf-8"))
        for link in links:
            name, _, anchor = link.partition("#")
            target = page.parent / name if name else page
            assert target.exists(), f"{page.name}: {link}"
            if target.suffix == ".md":  # test_one_vehicle.py checks the line numbers
                assert not anchor or anchor in headings(target), f"{page.name}: {link}"


@pytest.mark.parametrize("file", sorted(ROOT.glob("examples/*.yaml")), ids=lambda file: file.name)
def test_example_files_can_be_read(file):
    text = file.read_text(encoding="utf-8")
    (Layout.load if "frame:" in text else load_config)(file)


def test_night_yaml_names_the_defaults():
    text = (ROOT / "examples" / "night.yaml").read_text(encoding="utf-8")
    defaults = re.findall(r"(\w+): [\d.]+ +# instead of ([\d.]+):", text)
    config = AppConfig()
    assert {name: float(value) for name, value in defaults} == {
        "confidence_threshold": config.detector.confidence_threshold,
        "track_high_thresh": config.tracker.track_high_thresh,
    }
