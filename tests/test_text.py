import pytest

from message_router.text import (
    Preprocessor,
    StemTokenizer,
    fold_diacritics,
    normalize,
    stem,
    tokenize,
    tr_lower,
)


def test_python_lower_is_wrong_for_turkish_and_tr_lower_fixes_it():
    assert "ISPARTA".lower() == "isparta"  # what Python does
    assert tr_lower("ISPARTA") == "ısparta"  # what Turkish needs
    assert tr_lower("İSTANBUL") == "istanbul"
    assert "\u0307" not in tr_lower("İ")


def test_tr_lower_keeps_other_letters():
    assert tr_lower("ÖĞRENCİ BELGESİ") == "öğrenci belgesi"
    assert tr_lower("Şifre ÇALIŞMIYOR") == "şifre çalışmıyor"


def test_fold_diacritics_maps_to_ascii():
    assert fold_diacritics("öğrenci belgesi çıktısı şüpheli") == "ogrenci belgesi ciktisi supheli"


def test_normalize_makes_typed_variants_equal_when_folding():
    variants = ["Öğrenci Belgesi", "ogrenci belgesi", "OGRENCI BELGESI", "  öğrenci   belgesi "]
    assert {normalize(v, fold=True) for v in variants} == {"ogrenci belgesi"}
    assert len({normalize(v, fold=False) for v in variants}) > 1


def test_tokenize_drops_punctuation_and_splits_apostrophes():
    assert tokenize("wifi'a bağlanamıyorum, yardım!") == ["wifi", "a", "bağlanamıyorum", "yardım"]
    assert tokenize("?? ..") == []


def test_prefix5_breaks_on_consonant_alternation():
    # kayıt -> kaydı: the stem changes inside the first five letters.
    assert stem("kayıt", "prefix5") != stem("kaydımı", "prefix5")
    assert stem("belgesi", "prefix5") == stem("belgeleri", "prefix5") == "belge"


def test_snowball_stemmer_strips_suffixes():
    assert stem("sınavına", "snowball") == "sınav"
    assert stem("transkriptimi", "snowball") == "transkript"
    assert stem("öğrencilerin", "snowball") == "öğrenci"


def test_stem_rejects_unknown_mode():
    with pytest.raises(ValueError):
        stem("kelime", "magic")  # type: ignore[arg-type]


def test_stem_tokenizer_stems_before_folding():
    tokenizer = StemTokenizer(mode="snowball", fold=True)
    assert tokenizer("şifremi unuttum") == ["sifre", "unut"]


def test_callables_are_picklable():
    import pickle

    for obj in (Preprocessor(fold=True), StemTokenizer(mode="snowball", fold=True)):
        clone = pickle.loads(pickle.dumps(obj))
        assert clone("Şifremi UNUTTUM") == obj("Şifremi UNUTTUM")
