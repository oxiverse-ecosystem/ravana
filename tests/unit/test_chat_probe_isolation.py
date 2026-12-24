import sys
from types import SimpleNamespace

import pytest

from scripts import chat_probe


def test_probe_passes_isolated_store_to_engine(tmp_path, monkeypatch):
    seen = {}

    def engine(**kwargs):
        seen.update(kwargs)
        raise RuntimeError("constructor observed")

    monkeypatch.setenv("RAVANA_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["chat_probe.py"])
    monkeypatch.setattr(chat_probe, "prose_literals", lambda: [])
    monkeypatch.setattr("scripts.evaluation_isolation.prepare_isolation", lambda p: None)
    monkeypatch.setitem(sys.modules, "ravana.chat.engine", SimpleNamespace(CognitiveChatEngine=engine))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match="constructor observed"):
        chat_probe.main()
    assert seen["data_dir"] == str(tmp_path)