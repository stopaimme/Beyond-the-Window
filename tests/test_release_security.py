import importlib.util
import json
import subprocess
from pathlib import Path

import pytest
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tracking = load("tracking", ROOT / "utils/tracking.py")
audit = load("audit_release", ROOT / "scripts/audit_release.py")


@pytest.mark.parametrize("value", [None, ""])
def test_legacy_empty_key_is_not_serialized(value):
    config = OmegaConf.create({"wandb_key": value, "lr": 1e-5})
    tracking.prepare_tracking_config(config)
    assert OmegaConf.to_container(config) == {"lr": 1e-5}


def test_inline_secret_is_rejected_without_disclosure():
    secret = "test-credential-" + "x" * 30
    with pytest.raises(ValueError) as error:
        tracking.prepare_tracking_config(OmegaConf.create({"wandb_key": secret}))
    assert secret not in str(error.value)


def test_environment_credential_never_enters_config(monkeypatch):
    secret = "environment-credential-" + "y" * 30
    monkeypatch.setenv("WANDB_API_KEY", secret)
    config = tracking.prepare_tracking_config(OmegaConf.create({"lr": 1e-5}))
    assert secret not in json.dumps(OmegaConf.to_container(config))


def test_scanner_reports_no_secret_values():
    secret = "wandb_" + "v1_" + "z" * 30
    findings = audit.scan_bytes(secret.encode(), "test.yaml")
    assert findings and secret not in json.dumps(findings)


def test_private_policy_and_symlinks(tmp_path):
    (tmp_path / "config.yaml").write_text("path: /private-cluster/example\n")
    (tmp_path / "link").symlink_to(tmp_path / "config.yaml")
    findings, _, _ = audit.scan_tree(tmp_path, ["private-cluster"])
    assert {f["rule"] for f in findings} == {"private-policy", "symlink"}


def test_git_scan_catches_unreachable_secret_blob(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    secret = "hf_" + "a" * 30
    subprocess.run(["git", "-C", str(tmp_path), "hash-object", "-w", "--stdin"],
                   input=secret.encode(), stdout=subprocess.PIPE, check=True)
    findings, count = audit.scan_git(tmp_path)
    assert count == 1 and findings
    assert secret not in json.dumps(findings)
