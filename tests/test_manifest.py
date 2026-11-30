"""The manifest must never break or stall an experiment, and must record what a result depends on."""
import subprocess

from experiments import manifest


def test_collect_has_what_a_result_depends_on():
    m = manifest.collect()
    assert {"started_utc", "finished_utc", "command", "repos", "ovms", "model", "system",
            "conditions_start", "conditions_end", "gateway_config_sha256"} <= m.keys()
    assert {"llm-gateway", "nuc-llm-server"} == m["repos"].keys()


def test_missing_tools_become_null_not_errors(monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError("no such tool")
    monkeypatch.setattr(subprocess, "run", boom)
    m = manifest.collect()
    assert m["ovms"]["running"] is False and m["repos"]["llm-gateway"]["sha"] is None


def test_attach_keeps_the_result_and_adds_the_manifest():
    out = manifest.attach({"median_ttft_s": 0.43, "rows": [1, 2]})
    assert out["median_ttft_s"] == 0.43 and out["rows"] == [1, 2] and "manifest" in out


def test_git_state_reports_dirty_tree(tmp_path):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)
    git("init", "-q")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "--allow-empty", "-q", "-m", "x")
    assert manifest.git_state(tmp_path)["dirty"] is False
    (tmp_path / "f").write_text("1")
    git("add", "f")
    assert manifest.git_state(tmp_path)["dirty"] is True


def test_model_state_reads_revision_and_hashes_template(tmp_path):
    (tmp_path / ".cache/huggingface/download").mkdir(parents=True)
    (tmp_path / ".cache/huggingface/download/config.json.metadata").write_text("abc123\netag\n1.0\n")
    (tmp_path / "chat_template.jinja").write_text("{{ x }}")
    s = manifest.model_state(tmp_path)
    assert s["hf_revision"] == "abc123" and len(s["chat_template_sha256"]) == 64


def test_pinned_image_is_read_from_the_script(tmp_path):
    script = tmp_path / "up.sh"
    script.write_text("OVMS_IMAGE=${OVMS_IMAGE:-img@sha256:" + "a" * 64 + "}\n")
    assert manifest.pinned_image(script) == "sha256:" + "a" * 64
