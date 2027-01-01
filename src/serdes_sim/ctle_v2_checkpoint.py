"""Checkpoints for long V2 runs: keep each finished task on disk, so a stopped run can resume.

A Stage 2 label run takes hours. If it stops (a crash, a hang that must be
killed, a Ctrl+C, the computer going to sleep for good), every finished task
would be lost, because the outputs are written only at the end.

This module keeps one small file per finished task in a folder next to the
output folder:

    <output>.checkpoint/
        fingerprint.json      the run's manifest: which settings these tasks belong to
        <task key>.pkl        one finished task (the tool decides what it holds)

How a tool uses it:

1. ``Checkpoint.open(output_dir, fingerprint, resume)`` before any work.
   - A new run (no checkpoint folder): the folder is created.
   - An earlier checkpoint folder and ``resume=False``: refused, so a
     finished task is never thrown away by mistake.
   - ``resume=True``: the saved fingerprint must equal the new one, so tasks
     of different settings are never mixed.
2. ``load()`` returns the tasks finished earlier; the tool skips them.
3. ``save(key, value)`` after each task finishes.
4. ``remove()`` after the outputs are written; the folder is no longer needed.

The task files are Python pickles written by this same tool, on this same
machine. Only open checkpoint folders you made yourself.
"""

from __future__ import annotations

import json
import os
import pickle
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

# Suffix of the checkpoint folder, added to the output folder's name.
CHECKPOINT_SUFFIX = ".checkpoint"
# Name of the file that records which settings the tasks belong to.
FINGERPRINT_FILE = "fingerprint.json"
# Extension of one task file.
TASK_SUFFIX = ".pkl"
# Allowed task keys: letters, digits, dot, dash and underscore (safe as file names everywhere).
KEY_PATTERN = re.compile(r"[A-Za-z0-9._-]+")


def checkpoint_dir(output_dir: str | Path) -> Path:
    """The checkpoint folder of an output folder: the same path with '.checkpoint' added."""
    output_dir = Path(output_dir)
    return output_dir.with_name(output_dir.name + CHECKPOINT_SUFFIX)


def _canonical(fingerprint: dict) -> str:
    """The fingerprint as one JSON text with sorted keys, so two equal settings give equal text."""
    # allow_nan=False: a NaN would not compare equal to itself; callers pass json_ready values.
    return json.dumps(fingerprint, sort_keys=True, allow_nan=False)


@dataclass(frozen=True)
class Checkpoint:
    """The checkpoint folder of one run. Create it with Checkpoint.open."""

    folder: Path  # the '<output>.checkpoint' folder

    def __post_init__(self) -> None:
        # The folder must be a path (Checkpoint.open makes one).
        if not isinstance(self.folder, Path):
            raise ValueError("folder must be a pathlib.Path")

    @classmethod
    def open(cls, output_dir: str | Path, fingerprint: dict, resume: bool) -> "Checkpoint":
        """Create the checkpoint folder of a new run, or reopen the folder of a stopped run.

        Arguments:
            output_dir: the run's output folder (it must not exist yet; the tool checks that).
            fingerprint: the run's settings as JSON-ready values (the run's manifest).
            resume: True to continue a stopped run; False for a new run.

        Raises FileExistsError for an old checkpoint without resume, and
        ValueError when the old checkpoint belongs to other settings.
        """
        folder = checkpoint_dir(output_dir)
        text = _canonical(fingerprint)
        if folder.exists():
            # An earlier run left finished tasks here.
            if not resume:
                raise FileExistsError(
                    f"a checkpoint of an earlier run exists: {folder}. "
                    "Add --resume to continue that run, or delete the folder to start again."
                )
            # Resuming: the earlier run must have had exactly the same settings.
            saved_path = folder / FINGERPRINT_FILE
            if not saved_path.exists():
                raise ValueError(f"{folder} has no {FINGERPRINT_FILE}; it is not a checkpoint folder")
            saved = json.loads(saved_path.read_text(encoding="utf-8"))
            if _canonical(saved) != text:
                raise ValueError(
                    f"the checkpoint in {folder} was made with other settings or software versions; "
                    "rerun with the same command and environment, or delete the folder to start again"
                )
            return cls(folder)
        # A new run (resume=True with no checkpoint simply starts from the beginning).
        folder.mkdir(parents=True)
        # Write the fingerprint first, so every task file in the folder belongs to it.
        (folder / FINGERPRINT_FILE).write_text(text + "\n", encoding="utf-8")
        return cls(folder)

    def _path(self, key: str) -> Path:
        """The file of one task; the key must be safe as a file name."""
        if not isinstance(key, str) or not KEY_PATTERN.fullmatch(key):
            raise ValueError(f"checkpoint keys may contain only letters, digits, '.', '-' and '_': {key!r}")
        return self.folder / (key + TASK_SUFFIX)

    def save(self, key: str, value: object) -> None:
        """Keep one finished task on disk.

        The file is written under a temporary name, then renamed. A rename is
        atomic, so a run stopped in the middle of a write never leaves a half
        file under the real name.
        """
        path = self._path(key)
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("wb") as stream:
            pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
            # Push the bytes to the disk before the rename (they survive a power loss).
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)

    def load(self) -> dict[str, object]:
        """Every task finished earlier, by key. Left-over temporary files are ignored."""
        finished: dict[str, object] = {}
        for path in sorted(self.folder.glob("*" + TASK_SUFFIX)):
            # The key is the file name without '.pkl'.
            key = path.name[: -len(TASK_SUFFIX)]
            with path.open("rb") as stream:
                finished[key] = pickle.load(stream)
        return finished

    def remove(self) -> None:
        """Delete the checkpoint folder (call it once the outputs are written)."""
        shutil.rmtree(self.folder)
