"""Move the Git pins of Volumential's optional dependencies, then relock.

Core Volumential stays 100% PyPI-installable, while the optional ``inducer``
GPU/BIE stack is pinned to tested Git commits in ``[tool.uv.sources]`` (keeping
``[project.optional-dependencies]`` free of ``git+`` direct references so
distributions upload cleanly to PyPI).  ``uv.lock`` records the same commits
and CI installs them via ``uv sync``.  This script moves every Git pin in
``[tool.uv.sources]``.

With no package named, every pin moves to the head of its repository's
default branch, as ``git ls-remote <url> HEAD`` reports it. Name packages to
move only those, and write ``name=<commit>`` to move one to a given commit
instead of the head. The script rewrites the pins in ``pyproject.toml`` and
then runs ``uv lock``, which resolves the new commits and whatever they
require; ``git diff`` shows both files.

Usage::

    python .github/scripts/bump_git_pins.py                 # every pin to head
    python .github/scripts/bump_git_pins.py sumpy pytential # two pins to head
    python .github/scripts/bump_git_pins.py loopy=<commit>  # loopy to commit
    python .github/scripts/bump_git_pins.py --dry-run       # print moves only
    python .github/scripts/bump_git_pins.py --no-lock       # pyproject.toml only

``--dry-run`` writes nothing. ``--no-lock`` rewrites ``pyproject.toml`` and
leaves ``uv.lock`` alone, which is what the weekly dependency-heads job of
``CI Full`` uses before resolving with ``uv sync``.
"""

import argparse
import re
import subprocess
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path


_COMMIT = re.compile(r"^[0-9a-f]{40}$")


@dataclass
class Pin:
    """One Git dependency and the commit ``pyproject.toml`` pins it to."""

    name: str
    url: str
    rev: str
    #: Where the pin occurs in ``pyproject.toml`` (``tool.uv.sources``).
    places: list[str] = field(default_factory=list)


def normalize(name: str) -> str:
    """Return the PEP 503 normal form of a distribution name."""

    return re.sub(r"[-_.]+", "-", name).lower()


def read_pins(pyproject: dict) -> dict[str, Pin]:
    """Collect the Git pins of ``[tool.uv.sources]``, keyed by normalized name.

    Raises :exc:`SystemExit` for a Git source that is not pinned to a full
    40-character commit hash, or for a package pinned to two different commits.
    """

    sources = pyproject.get("tool", {}).get("uv", {}).get("sources", {})
    pins: dict[str, Pin] = {}
    for name, raw_entry in sources.items():
        entries = raw_entry if isinstance(raw_entry, list) else [raw_entry]
        for entry in entries:
            if not isinstance(entry, dict) or "git" not in entry:
                continue
            url = entry["git"]
            rev = entry.get("rev", "")
            if not isinstance(rev, str) or not _COMMIT.match(rev):
                raise SystemExit(
                    f"[tool.uv.sources].{name} ({url}) is not pinned to "
                    "a full 40-character commit hash"
                )
            key = normalize(name)
            pin = pins.setdefault(key, Pin(name, url, rev))
            if (pin.url, pin.rev) != (url, rev):
                raise SystemExit(
                    f"{name} is pinned twice, to {pin.url}@{pin.rev} and "
                    f"{url}@{rev}"
                )
            pin.places.append(f"tool.uv.sources.{name}")

    if not pins:
        raise SystemExit("no Git pins found in [tool.uv.sources]")

    return pins


def remote_head(url: str) -> str:
    """Return the commit at the head of the default branch of ``url``."""

    result = subprocess.run(
        ["git", "ls-remote", "--exit-code", url, "HEAD"],
        check=False, capture_output=True, text=True)
    if result.returncode:
        raise SystemExit(f"git ls-remote {url} HEAD failed "
                         f"(exit {result.returncode}): {result.stderr.strip()}")
    rev = result.stdout.split()[0]
    if not _COMMIT.match(rev):
        raise SystemExit(f"git ls-remote {url} HEAD printed {result.stdout!r}")
    return rev


def parse_targets(args: list[str], pins: dict[str, Pin]) -> dict[str, str | None]:
    """Map each package to move to its new commit, ``None`` for the head."""

    if not args:
        return dict.fromkeys(pins)

    targets: dict[str, str | None] = {}
    for arg in args:
        name, _, rev = arg.partition("=")
        key = normalize(name)
        if key not in pins:
            raise SystemExit(f"{name} has no Git pin in pyproject.toml; the "
                             f"pinned packages are {', '.join(sorted(pins))}")
        if rev and not _COMMIT.match(rev):
            raise SystemExit(f"{arg}: give the full 40-character commit hash")
        targets[key] = rev or None
    return targets


def compare_url(pin: Pin, new_rev: str) -> str:
    """Return a link to the commits between the old and the new pin."""

    base = pin.url.removesuffix(".git")
    if base.startswith("https://github.com/"):
        return f"{base}/compare/{pin.rev[:12]}...{new_rev[:12]}"
    return base


def _replace_source_rev(text: str, pin: Pin, new_rev: str, path: Path) -> str:
    """Replace ``rev`` in the ``[tool.uv.sources]`` entry for ``pin``."""

    pattern = re.compile(
        rf'(?m)^(?P<prefix>{re.escape(pin.name)}\s*=\s*\{{[^}}\n]*'
        rf'git\s*=\s*"{re.escape(pin.url)}"[^}}\n]*'
        rf'rev\s*=\s*")'
        rf'{re.escape(pin.rev)}'
        rf'(?P<suffix>"[^}}\n]*\}})'
    )
    updated, count = pattern.subn(
        rf"\g<prefix>{new_rev}\g<suffix>", text
    )
    if count != len(pin.places):
        raise SystemExit(
            f"{path}: expected {len(pin.places)} [tool.uv.sources] entry/entries "
            f"for {pin.name} ({pin.url} @ {pin.rev}), found {count}"
        )
    return updated


def main() -> None:
    """Move the pins named on the command line and relock."""

    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "packages", nargs="*", metavar="NAME[=COMMIT]",
        help="packages to move (default: all), optionally to a given commit")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="print the moves and write nothing")
    parser.add_argument(
        "--no-lock", action="store_true",
        help="rewrite pyproject.toml but do not run uv lock")
    parser.add_argument(
        "--pyproject", type=Path,
        default=Path(__file__).resolve().parents[2] / "pyproject.toml",
        help="the pyproject.toml to rewrite (default: this repository's)")
    args = parser.parse_args()

    text = args.pyproject.read_text()
    pins = read_pins(tomllib.loads(text))
    targets = parse_targets(args.packages, pins)

    heads = [key for key, rev in targets.items() if rev is None]
    with ThreadPoolExecutor(max_workers=8) as pool:
        resolved = dict(zip(
            heads, pool.map(lambda key: remote_head(pins[key].url), heads),
            strict=True))
    new_revs = {key: rev or resolved[key] for key, rev in targets.items()}

    width = max(len(pins[key].name) for key in new_revs)
    for key, new_rev in sorted(new_revs.items()):
        pin = pins[key]
        if new_rev == pin.rev:
            print(f"{pin.name:<{width}}  {pin.rev[:12]}  unchanged")
            continue
        print(f"{pin.name:<{width}}  {pin.rev[:12]} -> {new_rev[:12]}  "
              f"{compare_url(pin, new_rev)}")
        text = _replace_source_rev(text, pin, new_rev, args.pyproject)

    if args.dry_run:
        print("dry run: nothing written")
        return

    args.pyproject.write_text(text)
    if args.no_lock:
        return

    # The table above goes out before uv's own output, not after it.
    sys.stdout.flush()
    status = subprocess.run(["uv", "lock"], cwd=args.pyproject.parent,
                            check=False).returncode
    if status:
        print(f"uv lock failed; {args.pyproject} has the new pins and uv.lock "
              "the old ones (git checkout pyproject.toml undoes the move)",
              file=sys.stderr)
        sys.exit(status)


if __name__ == "__main__":
    main()
