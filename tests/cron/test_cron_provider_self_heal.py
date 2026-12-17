"""Preserve the fork's constrained cron-provider migration across upstream preflight."""

from unittest.mock import patch

import pytest

from cron.jobs import create_job, get_job
from cron.scheduler import _CronJobConfig, _can_self_heal_provider, _resolve_job_runtime
from cron.scheduler_preflight import _preflight_check_provider_key
from hermes_cli.auth import AuthError


@pytest.mark.parametrize("code,opt_in,expected", [
    ("invalid_provider", False, True),
    (None, False, False),
    (None, True, True),
    ("codex_rate_limited", True, False),
])
def test_self_heal_requires_a_stale_provider_or_explicit_opt_in(code, opt_in, expected):
    cfg = {"model": {"provider": "opencode-go", "default": "model"},
           "cron": {"self_heal_missing_credentials": opt_in}}
    assert _can_self_heal_provider(cfg, AuthError("provider failure", code=code)) is expected


def test_preflight_and_runtime_migrate_the_stale_job(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    job = create_job(prompt="brief", schedule="every 1h", provider="stale-provider", model="old-model")
    cfg = {"model": {"provider": "opencode-go", "default": "new-model"}}
    jc = _CronJobConfig(cfg=cfg, model="old-model", model_cfg=cfg["model"], cron_default_provider="")

    def resolve(*, requested, **kwargs):
        if requested == "stale-provider":
            raise AuthError("unknown provider", code="invalid_provider")
        assert requested == "opencode-go" and kwargs["target_model"] == "new-model"
        return {"provider": requested}

    with patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=resolve):
        assert _preflight_check_provider_key(job, cfg) is None
        runtime, model = _resolve_job_runtime(job, job["id"], jc)

    assert (runtime["provider"], model) == ("opencode-go", "new-model")
    stored = get_job(job["id"])
    assert (stored["provider"], stored["model"]) == ("opencode-go", "new-model")


def test_self_heal_does_not_switch_to_other_default_providers():
    assert not _can_self_heal_provider(
        {"model": {"provider": "openrouter", "default": "paid-model"}},
        AuthError("unknown provider", code="invalid_provider"),
    )
