"""Intent labels and the units they map to (the running example is a student-affairs desk)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Intent:
    """One routable intent."""

    name: str
    title: str
    title_tr: str
    unit: str


INTENTS: tuple[Intent, ...] = (
    Intent("document_request", "Document request", "Belge talebi", "Documents desk"),
    Intent(
        "course_registration",
        "Course registration",
        "Ders kaydı",
        "Registration and advising",
    ),
    Intent("exams", "Exams and grades", "Sınav işlemleri", "Exams office"),
    Intent(
        "fees_scholarships",
        "Fees and scholarships",
        "Harç ve burs",
        "Student finance and scholarships",
    ),
    Intent("internship", "Internship", "Staj", "Internship coordination"),
    Intent("it_access", "IT and account access", "BT ve hesap erişimi", "IT help desk"),
    Intent("graduation", "Graduation and diploma", "Mezuniyet ve diploma", "Graduation desk"),
)

LABELS: tuple[str, ...] = tuple(intent.name for intent in INTENTS)
INTENT_BY_NAME: dict[str, Intent] = {intent.name: intent for intent in INTENTS}

OUT_OF_SCOPE = "out_of_scope"
"""Background class: the message belongs to none of the units. Never routed automatically."""

ALL_LABELS: tuple[str, ...] = (*LABELS, OUT_OF_SCOPE)

HUMAN_REVIEW = "human_review"
AUTO = "auto"
