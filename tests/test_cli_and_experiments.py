import json
from pathlib import Path

import pytest

from message_router.cli import main
from message_router.data import load_feedback, load_split
from message_router.experiments import evaluate_router, run_ablation
from message_router.model import RouterModel


def test_train_command_writes_model_and_report(data_dir: Path, tmp_path: Path, capsys):
    model_path = tmp_path / "m.joblib"
    code = main(
        [
            "train",
            "--data-dir", str(data_dir),
            "--model", str(model_path),
            "--reports-dir", str(tmp_path),
            "--features", "snowball",
            "--classifier", "svm",
        ]
    )  # fmt: skip
    assert code == 0 and model_path.exists()
    report = json.loads((tmp_path / "training.json").read_text("utf-8"))
    assert report["config_name"] == "snowball-fold-svm"
    assert 0.0 <= report["threshold_selection"]["threshold"] <= 1.0
    assert "threshold" in capsys.readouterr().out


def test_predict_command_prints_decision(model_path: Path, capsys):
    assert main(["predict", "--model", str(model_path), "staj başvurusu"]) == 0
    out = capsys.readouterr().out
    assert "internship" in out and "why:" in out


def test_predict_command_json(model_path: Path, capsys):
    assert main(["predict", "--model", str(model_path), "--json", "diplomam hazır mı"]) == 0
    assert json.loads(capsys.readouterr().out)["label"] == "graduation"


def test_predict_without_model_exits_with_error(tmp_path: Path, capsys):
    assert main(["predict", "--model", str(tmp_path / "none.joblib"), "merhaba"]) == 2
    assert "message-router train" in capsys.readouterr().err


def test_evaluate_writes_consistent_reports(model: RouterModel, data_dir: Path, tmp_path: Path):
    metrics = evaluate_router(model, data_dir, tmp_path)
    assert metrics["n_in_scope"] == 14 and metrics["n_out_of_scope"] == 2
    f1 = metrics["forced_choice"]["macro_f1"]
    assert f1["ci"][0] <= f1["value"] <= f1["ci"][1]
    assert sum(map(sum, metrics["confusion_matrix"]["matrix"])) == 14
    ab = metrics["with_abstention"]
    sent = ab["errors_caught"] + ab["correct_sent_to_human"]
    assert sent == round(14 * (1 - ab["in_scope_coverage"]["value"]))
    for name in ("metrics.json", "curves.json", "classification_report.md", "error_analysis.md"):
        assert (tmp_path / name).exists()


def test_ablation_selects_the_best_row_and_grows_the_training_data(data_dir: Path, tmp_path: Path):
    result = run_ablation(data_dir, tmp_path, n_jobs=1)
    assert result["results"][0]["selection_f1"] == max(r["selection_f1"] for r in result["results"])
    sizes = [step["n_train"] for step in result["training_data_steps"]]
    assert sizes == [42, 56, 64]
    assert "(selected)" in (tmp_path / "ablation.md").read_text("utf-8")


def test_training_never_reads_the_test_split(data_dir: Path, tmp_path: Path):
    for name in ("train", "dev"):
        (tmp_path / f"{name}.csv").write_bytes((data_dir / f"{name}.csv").read_bytes())
    assert main(["train", "--data-dir", str(tmp_path), "--model", str(tmp_path / "m.joblib"),
                 "--no-report"]) == 0  # fmt: skip


def test_feedback_changes_the_model(data_dir: Path, tmp_path: Path):
    text = "zxqv formu"
    path = tmp_path / "feedback.jsonl"
    path.write_text(
        "".join(json.dumps({"text": f"{text} {i}", "label": "internship"}) + "\n" for i in "abcd"),
        "utf-8",
    )
    assert len(load_feedback(path)) == 4
    out = tmp_path / "m.joblib"
    assert main(["train", "--data-dir", str(data_dir), "--model", str(out), "--no-report",
                 "--feedback", str(path)]) == 0  # fmt: skip
    model = RouterModel.load(out)
    assert model.metadata["n_feedback"] == 4
    assert model.route(text).label == "internship"


def test_evaluate_command_with_figures(model_path: Path, data_dir: Path, tmp_path: Path):
    pytest.importorskip("matplotlib")
    code = main(
        ["evaluate", "--model", str(model_path), "--data-dir", str(data_dir),
         "--reports-dir", str(tmp_path)]
    )  # fmt: skip
    assert code == 0
    assert (tmp_path / "figures" / "confusion_matrix.png").stat().st_size > 1000
    assert (tmp_path / "figures" / "risk_coverage.png").exists()


def test_data_loaders_validate(data_dir: Path, tmp_path: Path):
    assert len(load_split("train", data_dir)) == 64
    with pytest.raises(FileNotFoundError, match="build_dataset"):
        load_split("train", tmp_path)
    (tmp_path / "train.csv").write_text("id,text,label,source\n1,merhaba,nope,service\n", "utf-8")
    with pytest.raises(ValueError, match="unknown labels"):
        load_split("train", tmp_path)


def test_evaluate_handles_threshold_nobody_passes(model: RouterModel, data_dir: Path, tmp_path):
    strict = RouterModel(model.pipeline, model.config, threshold=1.01, metadata=model.metadata)
    metrics = evaluate_router(strict, data_dir, tmp_path)["with_abstention"]
    assert metrics["in_scope_coverage"]["value"] == 0.0
    assert metrics["out_of_scope_sent_to_human"]["value"] == 1.0
