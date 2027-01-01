"""Tests for the run checkpoints (ctle_v2_checkpoint.py).

A checkpoint must keep finished tasks safely and must never mix tasks of
different settings. These tests check the folder rules (new, refused,
resumed), the round trip of saved tasks, and the guards against bad keys and
damaged folders.
"""

from pathlib import Path

import pytest

from serdes_sim import ctle_v2_checkpoint as ckpt

# A small fingerprint, like the manifests the tools pass.
FINGERPRINT = {"version": "test-v1", "profiles": ["P1", "P4"], "symbols": 1000}


def test_checkpoint_dir_is_next_to_the_output_folder(tmp_path):
    # '<output>.checkpoint' in the same parent folder.
    assert ckpt.checkpoint_dir(tmp_path / "labels") == tmp_path / "labels.checkpoint"


def test_new_checkpoint_saves_and_loads_tasks(tmp_path):
    # A new run creates the folder and its fingerprint file.
    checkpoint = ckpt.Checkpoint.open(tmp_path / "out", FINGERPRINT, resume=False)
    assert checkpoint.folder == tmp_path / "out.checkpoint"
    assert (checkpoint.folder / ckpt.FINGERPRINT_FILE).exists()
    # Nothing finished yet.
    assert checkpoint.load() == {}
    # Saved tasks come back unchanged, by key; no temporary file is left behind.
    checkpoint.save("P1_cont-01", {"scores": [1.0, 2.5]})
    checkpoint.save("P4_sdrift-center", (3, "x"))
    assert checkpoint.load() == {"P1_cont-01": {"scores": [1.0, 2.5]}, "P4_sdrift-center": (3, "x")}
    assert not list(checkpoint.folder.glob("*.tmp"))
    # Saving a key again replaces its file.
    checkpoint.save("P1_cont-01", "new")
    assert checkpoint.load()["P1_cont-01"] == "new"


def test_an_old_checkpoint_needs_resume(tmp_path):
    # A second new run must not silently reuse or discard the earlier tasks.
    ckpt.Checkpoint.open(tmp_path / "out", FINGERPRINT, resume=False).save("a", 1)
    with pytest.raises(FileExistsError, match="--resume"):
        ckpt.Checkpoint.open(tmp_path / "out", FINGERPRINT, resume=False)


def test_resume_reloads_the_tasks_of_the_same_settings(tmp_path):
    # The same fingerprint (key order does not matter) reopens the folder with its tasks.
    ckpt.Checkpoint.open(tmp_path / "out", FINGERPRINT, resume=False).save("a", 1)
    reordered = dict(reversed(list(FINGERPRINT.items())))
    resumed = ckpt.Checkpoint.open(tmp_path / "out", reordered, resume=True)
    assert resumed.load() == {"a": 1}


def test_resume_refuses_other_settings(tmp_path):
    # Tasks measured with other settings must never be mixed into this run.
    ckpt.Checkpoint.open(tmp_path / "out", FINGERPRINT, resume=False)
    changed = dict(FINGERPRINT, symbols=2000)
    with pytest.raises(ValueError, match="other settings"):
        ckpt.Checkpoint.open(tmp_path / "out", changed, resume=True)


def test_resume_without_a_checkpoint_starts_a_new_run(tmp_path):
    # --resume on a run that never started simply starts it.
    checkpoint = ckpt.Checkpoint.open(tmp_path / "out", FINGERPRINT, resume=True)
    assert checkpoint.load() == {}


def test_resume_refuses_a_folder_without_fingerprint(tmp_path):
    # A folder of that name that this module did not make is not used.
    (tmp_path / "out.checkpoint").mkdir()
    with pytest.raises(ValueError, match="not a checkpoint folder"):
        ckpt.Checkpoint.open(tmp_path / "out", FINGERPRINT, resume=True)


@pytest.mark.parametrize("key", ["", "a/b", "..\\x", "a b", 7])
def test_keys_must_be_safe_file_names(tmp_path, key):
    # A key becomes a file name, so separators, spaces and non-strings are refused.
    checkpoint = ckpt.Checkpoint.open(tmp_path / "out", FINGERPRINT, resume=False)
    with pytest.raises(ValueError, match="checkpoint keys"):
        checkpoint.save(key, 1)


def test_a_left_over_temporary_file_is_ignored(tmp_path):
    # A run stopped during a write leaves only a '.tmp' file, which load skips.
    checkpoint = ckpt.Checkpoint.open(tmp_path / "out", FINGERPRINT, resume=False)
    checkpoint.save("done", 1)
    (checkpoint.folder / "half.pkl.tmp").write_bytes(b"partial")
    assert checkpoint.load() == {"done": 1}


def test_remove_deletes_the_folder(tmp_path):
    # After the outputs are written the folder goes away, so a new run can start cleanly.
    checkpoint = ckpt.Checkpoint.open(tmp_path / "out", FINGERPRINT, resume=False)
    checkpoint.save("a", 1)
    checkpoint.remove()
    assert not checkpoint.folder.exists()
    ckpt.Checkpoint.open(tmp_path / "out", FINGERPRINT, resume=False)


def test_checkpoint_needs_a_path():
    # The folder field is validated like every other settings object.
    with pytest.raises(ValueError):
        ckpt.Checkpoint("not a path")
    assert ckpt.Checkpoint(Path("x")).folder == Path("x")
