import json
from pathlib import Path

import pytest

from message_router.cli import main
from message_router.data import load_test, load_train
from message_router.experiments import evaluate_router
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
    assert metrics["n_test"] == 14 and metrics["n_out_of_scope_test"] == 3
    low, high = metrics["forced_choice"]["accuracy_ci"]
    assert low <= metrics["forced_choice"]["accuracy"] <= high
    matrix = metrics["confusion_matrix"]["matrix"]
    assert sum(map(sum, matrix)) == 14
    ab = metrics["with_abstention"]
    assert (
        ab["errors_caught_by_abstention"] + ab["correct_sent_to_human"]
        == (ab["in_scope_sent_to_human"])
    )
    for name in ("metrics.json", "curves.json", "classification_report.md", "error_analysis.md"):
        assert (tmp_path / name).exists()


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
    assert len(load_train(data_dir)) == 56
    assert load_test(data_dir)["hard"].dtype == bool
    with pytest.raises(FileNotFoundError, match="build_dataset"):
        load_train(tmp_path)
    (tmp_path / "train.csv").write_text("id,text,label\n1,merhaba,unknown_label\n", "utf-8")
    with pytest.raises(ValueError, match="unknown labels"):
        load_train(tmp_path)


def test_evaluate_handles_threshold_nobody_passes(model: RouterModel, data_dir: Path, tmp_path):
    strict = RouterModel(model.pipeline, model.config, threshold=1.01, metadata=model.metadata)
    metrics = evaluate_router(strict, data_dir, tmp_path)
    assert metrics["with_abstention"]["in_scope_coverage"] == 0.0
    assert metrics["with_abstention"]["out_of_scope_rejection_rate"] == 1.0
    assert "n/a" in (tmp_path / "classification_report.md").read_text("utf-8")
