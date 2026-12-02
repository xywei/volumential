# /// script
# requires-python = ">=3.11"
# dependencies = ["packaging"]
# ///
"""Print the requirements a PyPI-only install would have to resolve.

Replace each upstream Git pin by its distribution name, retaining extras
and environment markers. Leave version constraints on registry requirements
unchanged. The output is a requirements file for a resolver, with no changes
to the checkout, the lock, or the installed environment.
"""

import argparse
import tomllib
from pathlib import Path

from packaging.requirements import Requirement


def main():
    with (Path(__file__).resolve().parents[1] / "pyproject.toml").open("rb") as stream:
        project = tomllib.load(stream)["project"]
    extras = project.get("optional-dependencies", {})
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra", action="append", default=[], choices=sorted(extras))
    args = parser.parse_args()
    requirements = list(project["dependencies"])
    for extra in args.extra:
        requirements.extend(extras[extra])

    candidates = []
    for text in requirements:
        requirement = Requirement(text)
        if requirement.url:
            if not requirement.url.startswith("git+"):
                parser.error(f"no registry conversion for {requirement}")
            requirement.url = None
        candidates.append(str(requirement))
    print("\n".join(dict.fromkeys(candidates)))


if __name__ == "__main__":
    main()
