import numpy as np
import pytest

from message_router.labels import ALL_LABELS, AUTO, HUMAN_REVIEW, LABELS
from message_router.model import ModelConfig, RouterModel, build_pipeline

from .conftest import SEEDS


def test_model_knows_all_intents(model: RouterModel):
    assert sorted(model.classes) == sorted(ALL_LABELS)
    assert sorted(model.intents) == sorted(LABELS)


def test_probabilities_sum_to_one(model: RouterModel):
    proba = model.predict_proba(["transkript lazım", "şifremi unuttum"])
    assert proba.shape == (2, len(ALL_LABELS))
    assert np.allclose(proba.sum(axis=1), 1.0)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("OGRENCI BELGESI almak istiyorum", "document_request"),
        ("staj defterimi teslim edeceğim", "internship"),
        ("Şifremi unuttum sisteme giremiyorum", "it_access"),
    ],
)
def test_routes_clear_messages(model: RouterModel, text: str, expected: str):
    assert model.route(text).label == expected


def test_diacritic_free_message_gets_same_label_as_proper_spelling(model: RouterModel):
    assert (
        model.route("burs basvurusu ne zaman").label == model.route("burs başvurusu ne zaman").label
    )


def test_decision_follows_threshold(model: RouterModel):
    result = model.route("transkript nereden alınır")
    strict = RouterModel(model.pipeline, model.config, threshold=1.01)
    lenient = RouterModel(model.pipeline, model.config, threshold=0.0)
    assert strict.route(result.text).decision == HUMAN_REVIEW
    assert lenient.route(result.text).decision == AUTO


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_empty_message_goes_to_human(model: RouterModel, text: str):
    result = model.route(text)
    assert result.decision == HUMAN_REVIEW and result.label is None and result.confidence == 0.0


def test_explanation_is_made_of_features_from_the_message(model: RouterModel):
    result = model.route("staj defterimi teslim edeceğim")
    assert result.top_features
    assert all({"feature", "kind", "weight"} <= set(f) for f in result.top_features)
    assert {f["kind"] for f in result.top_features} <= {"word", "char"}
    weights = [abs(f["weight"]) for f in result.top_features]
    assert weights == sorted(weights, reverse=True)
    assert any("staj" in f["feature"] and f["weight"] > 0 for f in result.top_features)


def test_to_dict_sends_low_confidence_to_review_queue(model: RouterModel):
    strict = RouterModel(model.pipeline, model.config, threshold=1.01)
    payload = strict.route("transkript nereden alınır").to_dict()
    assert payload["unit"] == "Human review queue"
    assert payload["label_title"] == "Document request"


def test_save_and_load_roundtrip(model: RouterModel, tmp_path):
    path = model.save(tmp_path / "nested" / "router.joblib")
    clone = RouterModel.load(path)
    texts = ["harç borcum görünüyor", "diplomam hazır mı"]
    assert np.allclose(clone.predict_proba(texts), model.predict_proba(texts))
    assert clone.threshold == model.threshold
    assert clone.metadata["n_train"] == model.metadata["n_train"]


def test_load_missing_artefact_has_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="message-router train"):
        RouterModel.load(tmp_path / "missing.joblib")


@pytest.mark.parametrize("features", ["word", "prefix5", "snowball", "char", "snowball+char"])
@pytest.mark.parametrize("classifier", ["logreg", "svm"])
def test_every_configuration_trains_and_explains(features: str, classifier: str):
    texts = [t for group in SEEDS.values() for t in group]
    labels = [label for label, group in SEEDS.items() for _ in group]
    config = ModelConfig(features=features, classifier=classifier)  # type: ignore[arg-type]
    fitted = RouterModel.train(texts, labels, config)
    result = fitted.route("sınav sonucuna itiraz")
    assert result.label in LABELS
    assert result.top_features


def test_uncalibrated_svm_is_rejected():
    with pytest.raises(ValueError, match="calibrated"):
        build_pipeline(ModelConfig(classifier="svm", calibrate=False))


def test_out_of_scope_message_is_never_routed(model: RouterModel):
    lenient = RouterModel(model.pipeline, model.config, threshold=0.0)
    result = lenient.route("yemekhanede bugün ne var")
    assert result.decision == HUMAN_REVIEW and result.reason == "out_of_scope"
    assert result.label in LABELS  # the best routable guess is still reported


def test_batch_matches_single_routing(model: RouterModel):
    texts = ["şifremi unuttum", "???", "staj defterimi teslim edeceğim"]
    batch = model.route_many(texts, top_k=8)
    assert [r.to_dict() for r in batch] == [model.route(t).to_dict() for t in texts]
    assert batch[1].reason == "no_text"
    assert model.route_many([]) == []
