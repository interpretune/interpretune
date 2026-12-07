"""Fetching treatments by reference (#887): local paths, inline documents and store references, pinned."""

import pytest
import yaml

pytest.importorskip("venngram", reason="the venngram extra is not installed")

from interpretune.testing.venngram_books import treatment_book
from interpretune.analysis.venngram import load_treatment
from interpretune.utils import MisconfigurationException

TREATMENT = {
    "schema_version": 2,
    "name": "dose-the-units",
    "model": {"id": "m", "revision": "r1"},
    "book": {
        "schema_version": 14,
        "name": "units",
        "portability": "checkpoint",
        "applies_to": {"models": [{"id": "m", "revision": "r1"}]},
        "sets": {"chess": {"point": "mlp.out.hook_in", "layers": [15], "units": {15: [7, 4041]}}},
    },
    "stages": [
        {
            "site": "mlp.hook_out",
            "ops": [{"op": "add", "target": {"set": "chess"}, "value": {"dose": 0.8}}],
        }
    ],
}


def test_a_mapping_and_a_treatment_pass_through():
    from venngram.treatment import Treatment

    fetched = load_treatment(treatment_book(TREATMENT))
    assert isinstance(fetched.treatment, Treatment) and fetched.reference is None and fetched.source == "<inline>"
    assert load_treatment(fetched.treatment).treatment is fetched.treatment


def test_a_local_path_reads_the_file(tmp_path):
    path = tmp_path / "treatment.yaml"
    path.write_text(yaml.safe_dump(treatment_book(TREATMENT)), encoding="utf-8")
    fetched = load_treatment(path)
    assert fetched.treatment.name == "dose-the-units" and fetched.reference is None and fetched.source == str(path)


def test_a_store_reference_fetches_and_pins(tmp_path):
    """A store publishes a recipe as a treatment of its address book (venngram retired the standalone recipe
    kind)."""
    from venngram import store

    root = tmp_path / "published"
    root.mkdir()
    treatment = {"model": TREATMENT["model"], "stages": TREATMENT["stages"]}
    book = {**TREATMENT["book"], "treatments": {TREATMENT["name"]: treatment}}
    (root / "book.yaml").write_text(yaml.safe_dump(book), encoding="utf-8")
    store.publish("local", str(root), root, documents=[("address_book", "book.yaml")])

    fetched = load_treatment(f"local:{root}:book.yaml")
    assert fetched.treatment.name == "dose-the-units"
    assert fetched.reference is not None and "#" in fetched.reference  # pinned by content
    assert store.pin(fetched.reference).__str__() == fetched.reference  # already exact


def test_a_non_treatment_document_and_a_bare_number_refuse(tmp_path):
    from venngram import store

    root = tmp_path / "published"
    root.mkdir()
    (root / "book.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 14,
                "name": "b",
                "portability": "checkpoint",
                "applies_to": {"models": [{"id": "m", "revision": "r1"}]},
                "sets": {"any": "component:mlp.out & layers:0"},
            }
        ),
        encoding="utf-8",
    )
    store.publish("local", str(root), root, documents=[("address_book", "book.yaml")])
    with pytest.raises(MisconfigurationException, match="not a treatment"):
        load_treatment(f"local:{root}:book.yaml")
    with pytest.raises(MisconfigurationException, match="must be a document reference"):
        load_treatment(42)


class TestBookTreatments:
    BOOK = {
        "schema_version": 14,
        "name": "units",
        "portability": "checkpoint",
        "applies_to": {"models": [{"id": "m", "revision": "r1"}]},
        "sets": {"chess": {"point": "mlp.hook_out", "layers": [15], "units": {15: [7]}}},
    }
    BODY = {
        "model": {"id": "m", "revision": "r1"},
        "stages": [{"site": "mlp.hook_out", "ops": [{"op": "add", "target": {"set": "chess"}, "value": {"dose": 1}}]}],
    }

    def _book(self, *names):
        return {**self.BOOK, "treatments": {name: self.BODY for name in names}}

    def test_a_book_with_one_treatment_reads_it_from_every_source(self, tmp_path):
        from venngram import store

        book = self._book("dose")
        assert load_treatment(book).treatment.name == "dose"
        root = tmp_path / "published"
        root.mkdir()
        (root / "book.yaml").write_text(yaml.safe_dump(book), encoding="utf-8")
        assert load_treatment(root / "book.yaml").treatment.name == "dose"
        store.publish("local", str(root), root, documents=[("address_book", "book.yaml")])
        fetched = load_treatment(f"local:{root}:book.yaml")
        assert fetched.treatment.name == "dose" and "#" in fetched.reference

    def test_a_book_with_several_treatments_needs_a_name(self):
        book = self._book("first", "second")
        assert load_treatment(book, treatment="second").treatment.name == "second"
        with pytest.raises(MisconfigurationException, match=r"name one of the book's treatments \['first', 'second'\]"):
            load_treatment(book)
        with pytest.raises(MisconfigurationException, match="not 'third'"):
            load_treatment(book, treatment="third")
