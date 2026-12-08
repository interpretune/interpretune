"""A core module writes nothing at construction unless a run asked for a log directory (#1351)."""

from __future__ import annotations

import logging
import tempfile

import pytest
import torch

from interpretune.base.components.core import CoreHelperAttributes
from interpretune.base.modules import BaseITModule
from interpretune.config import ITConfig
from interpretune.config.runner import init_analysis_dirs


@pytest.fixture(autouse=True)
def system_temp_dir(tmp_path, monkeypatch):
    """The system temp dir, empty, with any log file a module opened closed again."""
    root = tmp_path / "system_tmp"
    root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(root))
    logger = logging.getLogger("interpretune")
    before = list(logger.handlers)
    yield root
    for handler in [h for h in logger.handlers if h not in before]:
        logger.removeHandler(handler)
        handler.close()


def _module(**cfg) -> BaseITModule:
    class Core(CoreHelperAttributes, BaseITModule):
        def model_init(self):
            self.model = torch.nn.Linear(2, 2)

    return Core(it_cfg=ITConfig(log_to_stream=False, log_env_details=False, experiment_tag="log_dir", **cfg))


def test_constructing_a_module_without_a_log_dir_writes_nothing(system_temp_dir):
    module = _module()
    assert list(system_temp_dir.iterdir()) == []
    assert module.core_log_dir.parent == system_temp_dir and module.core_log_dir.name.endswith("_log_dir")


def test_an_output_that_defaults_to_the_log_dir_creates_it(system_temp_dir, tmp_path):
    module = _module()
    _, output = init_analysis_dirs(module, cache_dir=tmp_path / "cache")
    assert output == module.core_log_dir / "analysis_datasets" and output.is_dir()


def test_a_configured_log_dir_holds_the_run_s_directory_and_log(system_temp_dir, tmp_path):
    module = _module(core_log_dir=tmp_path / "logs")
    assert module.core_log_dir.is_dir() and module.core_log_dir.parent == tmp_path / "logs"
    assert (tmp_path / "logs" / "interpretune.log").is_file()
    assert list(system_temp_dir.iterdir()) == []


def test_log_to_file_asks_for_the_log_without_a_configured_dir_and_declines_it_with_one(system_temp_dir, tmp_path):
    assert (_module(log_to_file=True).core_log_dir / "interpretune.log").is_file()
    _module(core_log_dir=tmp_path / "logs", log_to_file=False)
    assert not (tmp_path / "logs" / "interpretune.log").exists()
