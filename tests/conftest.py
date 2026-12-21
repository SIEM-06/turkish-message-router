"""Shared fixtures: a tiny dataset written to a temp dir and a model trained on it.

The tests never touch the network and do not depend on the committed dataset, so they
stay fast and keep passing if the real data changes.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from message_router.experiments import train_router
from message_router.model import ModelConfig, RouterModel

SEEDS: dict[str, list[str]] = {
    "document_request": [
        "öğrenci belgesi almak istiyorum",
        "transkript nereden alınır",
        "ogrenci belgesi lazim",
        "onaylı transkript talep ediyorum",
        "İngilizce öğrenci belgesi verir misiniz",
        "transkriptimi e-posta ile gönderin",
        "belge talebim hazır mı",
        "kimlik kartımı kaybettim yenisi için belge",
    ],
    "course_registration": [
        "ders kaydı ne zaman başlıyor",
        "ders seçimi yapamıyorum kontenjan dolu",
        "danışmanım ders kaydımı onaylamadı",
        "ekle sil haftası hangi tarihte",
        "ders kaydimi yapamadim",
        "üstten ders almak istiyorum",
        "dersten çekilme nasıl yapılır",
        "seçmeli ders değiştirmek istiyorum",
    ],
    "exams": [
        "final sınavı ne zaman",
        "sınav sonucuna itiraz etmek istiyorum",
        "bütünleme sınavı tarihleri",
        "mazeret sınavı için rapor",
        "sinav notum yanlis girilmis",
        "vize sınav programı açıklandı mı",
        "sınav kağıdımı görmek istiyorum",
        "tek ders sınavına başvuru",
    ],
    "fees_scholarships": [
        "harç ücretini nereye yatıracağım",
        "burs başvurusu ne zaman",
        "harc borcum gorunuyor",
        "öğrenim ücreti taksit",
        "bursum bu ay yatmadı",
        "harç iadesi almak istiyorum",
        "burs sonuçları açıklandı mı",
        "ücret ödeme son tarihi",
    ],
    "internship": [
        "staj başvurusu nasıl yapılır",
        "staj defterimi nereye teslim edeceğim",
        "staj sigortası girişi",
        "zorunlu staj kaç gün",
        "stajim kabul edildi mi",
        "staj yeri bulamadım",
        "staj raporu formatı",
        "yaz stajı için son tarih",
    ],
    "it_access": [
        "şifremi unuttum",
        "sisteme giriş yapamıyorum",
        "okul e-posta hesabım kilitlendi",
        "wifi ağına bağlanamıyorum",
        "sifre sifirlama maili gelmiyor",
        "öğrenci bilgi sistemi açılmıyor",
        "doğrulama kodu telefonuma gelmiyor",
        "kullanıcı adı veya parola hatalı diyor",
    ],
    "graduation": [
        "diplomamı ne zaman alabilirim",
        "mezuniyet töreni hangi tarihte",
        "geçici mezuniyet belgesi",
        "ilişik kesme işlemleri",
        "diplomam hazir mi",
        "mezuniyet için kaç kredi gerekiyor",
        "diploma eki veriliyor mu",
        "mezuniyet başvurusu yapmam gerekiyor mu",
    ],
}

OUT_OF_SCOPE = [
    ("campus_life", "yemekhanede bugün ne var", "val"),
    ("chitchat", "merhaba nasılsınız", "val"),
    ("noise", "asdfgh", "val"),
    ("campus_life", "kütüphane kaçta kapanıyor", "test"),
    ("chitchat", "teşekkürler iyi günler", "test"),
    ("everyday", "yarın hava nasıl", "test"),
]


def _write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("data")
    train, test = [], []
    for label, texts in SEEDS.items():
        for i, text in enumerate(texts):
            train.append([f"tr-{label}-{i}", text, label])
        test.append([f"te-{label}-0", texts[0] + " lütfen", label, "0"])
        test.append([f"te-{label}-1", texts[1] + " acil", label, "1"])
    _write_csv(root / "train.csv", ["id", "text", "label"], train)
    _write_csv(root / "test.csv", ["id", "text", "label", "hard"], test)
    _write_csv(
        root / "out_of_scope.csv",
        ["id", "text", "subcategory", "split"],
        [[f"oos-{i}", text, sub, split] for i, (sub, text, split) in enumerate(OUT_OF_SCOPE)],
    )
    return root


@pytest.fixture(scope="session")
def model_path(data_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("models") / "router.joblib"
    train_router(data_dir, path, reports_dir=None, config=ModelConfig())
    return path


@pytest.fixture(scope="session")
def model(model_path: Path) -> RouterModel:
    return RouterModel.load(model_path)
