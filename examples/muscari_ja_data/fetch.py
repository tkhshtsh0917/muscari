"""Step ``fetch``: the repositories of ``revisions.py`` into a local folder, each at its pinned commit.

    python examples/muscari_ja_data fetch ROOT [--only NAME ...] [--list]

Files go to ROOT/models/<name> and ROOT/datasets/<name>, with the commit in a file REVISION. A
repository whose REVISION already names its commit is skipped. ``--list`` prints what would be
fetched. The JFWIR files are about 0.8 GB, mqa-ja about 4 GB; the whole is about 12 GB.
Needs the network; the repository's checks never run this step.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from .revisions import REPOSITORIES, Repository, is_commit


def build_parser() -> argparse.ArgumentParser:
    """The options of the step."""
    parser = argparse.ArgumentParser(prog="fetch", description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("root", type=Path, help="the folder to fetch into")
    parser.add_argument("--only", nargs="+", default=[], help="fetch these repositories only")
    parser.add_argument("--list", action="store_true", help="print what would be fetched and stop")
    return parser


def folder_of(root: Path, repository: Repository) -> Path:
    """Where a repository is kept under ``root``."""
    return root / f"{repository.kind}s" / repository.name


def fetch(root: Path, repository: Repository) -> str:
    """Fetch one repository at its commit, unless its REVISION already names it; returns a line for the log.

    Raises:
        SystemExit: the pinned revision is not a full commit hash.
    """
    if not is_commit(repository.revision):
        raise SystemExit(f"{repository.name}: {repository.revision!r} is not a full commit hash")

    folder = folder_of(root, repository)
    stamp = folder / "REVISION"
    if stamp.exists() and stamp.read_text(encoding="utf-8").strip() == repository.revision:
        return f"kept     {repository.name}"

    from huggingface_hub import snapshot_download

    snapshot_download(
        repository.name,
        repo_type=repository.kind,
        revision=repository.revision,
        allow_patterns=list(repository.patterns) or None,
        local_dir=folder,
    )
    stamp.write_text(repository.revision + "\n", encoding="utf-8")
    return f"fetched  {repository.name} at {repository.revision[:8]}"


def main(argv: Sequence[str] | None = None) -> None:
    """Fetch the repositories named on the command line, or all of them."""
    parser = build_parser()
    args = parser.parse_args(argv)
    unknown = set(args.only) - {repository.name for repository in REPOSITORIES}
    if unknown:
        parser.error(f"not a repository of revisions.py: {', '.join(sorted(unknown))}")

    chosen = [repository for repository in REPOSITORIES if not args.only or repository.name in args.only]
    for repository in chosen:
        if args.list:
            files = ", ".join(repository.patterns) or "every file"
            print(f"{repository.kind:8} {repository.name} at {repository.revision}: {files} ({repository.use})")
        else:
            print(fetch(args.root, repository), flush=True)
