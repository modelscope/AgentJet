"""Regression tests for the model and dataset download entry points."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
REPO_ID = "example/tiny-model"


def test_huggingface_model_download(monkeypatch):
    download = Mock()
    answers = iter(["n", REPO_ID])
    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    monkeypatch.setattr("subprocess.run", Mock(side_effect=AssertionError("Unexpected CLI call")))

    runpy.run_path(str(SCRIPTS / "download_model.py"))

    download.assert_called_once_with(repo_id=REPO_ID)


def test_modelscope_model_download(monkeypatch, tmp_path):
    download = Mock(return_value=str(tmp_path))
    answers = iter(["Y", str(tmp_path), REPO_ID])
    monkeypatch.setitem(sys.modules, "modelscope", SimpleNamespace(snapshot_download=download))
    monkeypatch.setattr("builtins.input", lambda _: next(answers))

    runpy.run_path(str(SCRIPTS / "download_model.py"))

    download.assert_called_once_with(REPO_ID, cache_dir=str(tmp_path))


def test_huggingface_dataset_download(monkeypatch, tmp_path):
    download = Mock()
    load_dataset = Mock(return_value=[{"question": "example"}])
    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    monkeypatch.setitem(
        sys.modules, "beast_logger", SimpleNamespace(print_list=Mock(), print_listofdict=Mock())
    )
    monkeypatch.setattr("time.sleep", Mock())
    monkeypatch.setattr(
        sys, "argv", ["download_dataset.py", "--target", REPO_ID, "--path", str(tmp_path)]
    )

    runpy.run_path(str(SCRIPTS / "download_dataset.py"))

    download.assert_called_once_with(repo_id=REPO_ID, repo_type="dataset", local_dir=str(tmp_path))
    assert load_dataset.call_args_list == [
        call(str(tmp_path), name="main", split="train"),
        call(str(tmp_path), name="main", split="test"),
    ]
