"""Normalisers in scripts/download_data.py, on rows copied from the HF viewer."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "download_data",
    Path(__file__).resolve().parents[1] / "scripts" / "download_data.py",
)
download_data = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(download_data)

MEDQA_ROW = {
    "id": "82660913",
    "data": {
        "Correct Answer": "Nitrofurantoin",
        "Correct Option": "D",
        "Options": {
            "A": "Ampicillin",
            "B": "Ceftriaxone",
            "C": "Doxycycline",
            "D": "Nitrofurantoin",
        },
        "Question": "Which of the following is the best treatment for this patient?",
    },
    "subject_name": "",
}

MEDMCQA_ROW = {
    "id": "e9ad821a",
    "question": "Chronic urethral obstruction can lead to the following change",
    "opa": "Hyperplasia",
    "opb": "Hyperophy",
    "opc": "Atrophy",
    "opd": "Dyplasia",
    "cop": 2,
    "choice_type": "single",
    "exp": "...",
    "subject_name": "Anatomy",
    "topic_name": "Urinary tract",
}


def test_medqa_normalised():
    record = download_data.normalise_medqa(MEDQA_ROW)
    assert record == {
        "id": "82660913",
        "question": MEDQA_ROW["data"]["Question"],
        "options": MEDQA_ROW["data"]["Options"],
        "answer_idx": "D",
        "answer": "Nitrofurantoin",
    }


def test_medqa_rejects_non_four_option_rows():
    row = {**MEDQA_ROW, "data": {**MEDQA_ROW["data"], "Options": {"A": "x", "B": "y"}}}
    assert download_data.normalise_medqa(row) is None


def test_medmcqa_cop_maps_to_letter_and_answer_text():
    record = download_data.normalise_medmcqa(MEDMCQA_ROW)
    assert record["answer_idx"] == "C"
    assert record["answer"] == "Atrophy"
    assert record["options"] == {
        "A": "Hyperplasia",
        "B": "Hyperophy",
        "C": "Atrophy",
        "D": "Dyplasia",
    }


def test_medmcqa_unlabelled_test_rows_skipped():
    assert download_data.normalise_medmcqa({**MEDMCQA_ROW, "cop": -1}) is None


def test_medreason_normalised():
    row = {
        "dataset_name": "medmcqa",
        "id_in_dataset": 7131,
        "question": "Urogenital Diaphragm is made up of the following, except:",
        "answer": "Colle's fascia. Explanation: ...",
        "reasoning": "...",
        "options": "A. x\nB. y",
    }
    record = download_data.normalise_medreason(row, 5)
    assert record == {
        "id": "medreason_5",
        "question": row["question"],
        "answer": row["answer"],
        "options": row["options"],
        "dataset_name": "medmcqa",
    }
