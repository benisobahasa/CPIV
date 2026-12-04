"""CPIV is a local-first tool: nothing may touch the network."""

import re
import socket
from pathlib import Path

import numpy as np
import pytest

from cpiv.attribution import explain
from cpiv.benchmark import (
    build_dataset,
    fsdd_sources,
    merge_datasets,
    synthetic_sources,
    train_and_evaluate,
)
from cpiv.benchmark.generate import _load_source

SRC = Path(__file__).resolve().parents[1] / "src" / "cpiv"
FORBIDDEN = re.compile(r"^\s*(import|from)\s+(requests|urllib|urllib3|http|httpx|aiohttp|socket|ftplib|smtplib|"
                       r"websocket|websockets|telemetry|sentry_sdk)\b", re.M)


def test_source_code_imports_no_network_libraries():
    offenders = [str(p.relative_to(SRC)) for p in SRC.rglob("*.py") if FORBIDDEN.search(p.read_text())]
    assert offenders == []


@pytest.fixture()
def no_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise RuntimeError("network access attempted")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)


def test_full_pipeline_runs_with_network_blocked(no_network):
    data = build_dataset(synthetic_sources(5, 1, seed=3, duration=2.0), per_cause=1, n_pairs=2, seed=3,
                         n_jobs=1, verbose=False, save_audio=False)
    res = train_and_evaluate(data, n_estimators=20, run_faithfulness=False)
    result = explain(res["_model"], data["X"][0], top_k=3)
    assert result.text()


def test_fsdd_adapter_groups_by_speaker_and_concatenates(tmp_path):
    from cpiv.audio import save_audio, synth_voice

    for spk in ("alice", "bob"):
        for i in range(6):
            save_audio(tmp_path / f"{i % 10}_{spk}_{i}.wav", synth_voice(i, duration=0.4, sr=8000), sr=8000)
    items = fsdd_sources(tmp_path, utts_per_speaker=2, digits_per_utt=3, seed=1)
    assert {it["group"] for it in items} == {"alice", "bob"} and len(items) == 4
    assert all(len(it["concat"]) == 3 for it in items)
    y = _load_source(items[0], 6.0, 16000)
    assert len(y) > 0.5 * 16000 and np.isfinite(y).all()


def test_sharded_build_merges_into_one_dataset(tmp_path):
    items = synthetic_sources(5, 1, seed=2, duration=2.0)
    for k in range(2):
        build_dataset(items, out_dir=tmp_path / f"s{k}", per_cause=1, n_pairs=2, seed=2, n_jobs=1,
                      verbose=False, save_audio=False, shard=(k, 2))
    merged = merge_datasets([tmp_path / "s0", tmp_path / "s1"])
    ids = [m["id"] for m in merged["meta"]]
    assert len(ids) == len(set(ids)) and len(ids) > 40
    assert not list((tmp_path / "s0").glob("audio"))      # save_audio=False keeps no wav files
