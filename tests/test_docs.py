"""README.md and DESIGN.md have to match the code."""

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
from flowcount import cli, options
from flowcount.config import AppConfig
from flowcount.layout import Layout
from flowcount.web import server

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
DESIGN = (ROOT / "docs" / "DESIGN.md").read_text(encoding="utf-8")


def numbers_in_the_code():
    """{name: value} of every fixed number: those WRITTEN_LIKE_THIS, in modules and in classes."""
    found = {}
    for info in pkgutil.walk_packages(flowcount.__path__, "flowcount."):
        module = importlib.import_module(info.name)
        classes = [c for c in vars(module).values() if inspect.isclass(c)]
        for place in (module, *classes):
            for name, value in vars(place).items():
                if name[0].isupper() and name.isupper() and isinstance(value, int | float):
                    found[name] = value
    return {**found, "COLUMN_SECONDS": server.COLUMN_SECONDS}


def numbers_in_the_notes():
    """The same from the tables in DESIGN.md."""
    rows = re.findall(r"^\| `(\w+)` \| ([\d., ]+) \|", DESIGN, flags=re.M)
    values = {name: tuple(float(n) for n in text.split(", ")) for name, text in rows}
    return {name: value if len(value) > 1 else value[0] for name, value in values.items()}


def test_the_tables_of_numbers_match_the_code():
    settings = {}
    for section in vars(AppConfig()).values():
        settings |= {n: v for n, v in vars(section).items() if type(v) in (int, float)}
    assert numbers_in_the_notes() == {**settings, **numbers_in_the_code()}


def commands():
    """Every flowcount command in the README, joined where a line ends in a backslash."""
    blocks = re.findall(r"```bash\n(.*?)```", README, flags=re.S)
    lines = "\n".join(blocks).replace("\\\n", " ").splitlines()
    return [line.strip() for line in lines if line.strip().startswith("flowcount")]


@pytest.mark.parametrize("command", commands())
def test_every_command_in_the_readme_is_valid(command):
    program, *arguments = shlex.split(command, comments=True)
    parse = {"flowcount": cli.parse_arguments, "flowcount-web": server.parse_arguments}[program]
    args = parse(arguments)
    if program == "flowcount" and (args.count_line or args.zone) and not args.layout:
        cli.choose_layout(args, SimpleNamespace(width=1440, height=1080))  # they make sense, too


def test_the_layout_in_the_readme_is_valid():
    (example,) = re.findall(r"```yaml\n(.*?)```", README, flags=re.S)
    layout = Layout.from_dict(yaml.safe_load(example))
    assert layout.lines and layout.zones


def test_every_option_is_in_the_readme():
    for text in (options.__file__, cli.__file__, server.__file__):
        flags = re.findall(r'"(--[a-z-]+)"', Path(text).read_text(encoding="utf-8"))
        missing = [flag for flag in flags if f"`{flag}" not in README]
        assert not missing, f"{Path(text).name}: {missing}"


def headings(path):
    """The #anchors GitHub makes from a file's headings."""
    found = re.findall(r"^#+ (.+)$", path.read_text(encoding="utf-8"), flags=re.M)
    return {re.sub(r"[^\w -]", "", heading.lower()).replace(" ", "-") for heading in found}


def test_links_and_pictures_exist():
    for page in (ROOT / "README.md", *ROOT.glob("*/*.md"), ROOT / "flowcount/sample/README.md"):
        links = re.findall(r"\]\((?!https?:)([^)\s]+)\)", page.read_text(encoding="utf-8"))
        for link in links:
            name, _, anchor = link.partition("#")
            target = page.parent / name if name else page
            assert target.exists(), f"{page.name}: {link}"
            assert not anchor or anchor in headings(target), f"{page.name}: {link}"
