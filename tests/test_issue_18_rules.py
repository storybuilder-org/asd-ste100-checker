"""Rules added for process issue 18, proposal 6: each break below passed a
clean check before."""

from __future__ import annotations

from ste100.core.analyzer import analyze


def _rules(result) -> list[str]:
    return [f.rule_id for f in result.findings]


def _refs(result, rule_id: str) -> list[str]:
    return [f.evidence.get("rule_ref") for f in result.findings if f.rule_id == rule_id]


# Rule 8.1: no semicolon.


def test_semicolon_in_description_is_a_finding() -> None:
    text = "The tool reads the file; the tool shows the errors.\n"
    result = analyze(text, text_type="description", markdown=True)
    assert _refs(result, "STE-SEMICOLON") == ["Rule 8.1"]
    finding = next(f for f in result.findings if f.rule_id == "STE-SEMICOLON")
    assert text[finding.start : finding.end] == ";"


def test_semicolon_in_procedure_is_a_finding() -> None:
    text = "1. Examine the removed parts; replace the damaged parts.\n"
    result = analyze(text, text_type="procedure", markdown=True)
    assert "STE-SEMICOLON" in _rules(result)


def test_semicolon_in_plain_text_is_a_finding() -> None:
    result = analyze("The tool reads the file; the tool shows the errors.", "description")
    assert "STE-SEMICOLON" in _rules(result)


def test_semicolon_in_code_is_not_a_finding() -> None:
    text = (
        "The tool reads the value `a = 1; b = 2` from the file.\n"
        "\n"
        "```\n"
        "int a = 1; int b = 2;\n"
        "```\n"
    )
    result = analyze(text, text_type="description", markdown=True)
    assert "STE-SEMICOLON" not in _rules(result)


def test_semicolon_in_plain_english_part_is_not_a_finding() -> None:
    text = (
        "<!-- ste100: plain-english -->\n"
        "\n"
        "We read the file; then we show the errors.\n"
        "\n"
        "<!-- ste100: description -->\n"
        "\n"
        "The tool reads the file.\n"
    )
    result = analyze(text, text_type="description", markdown=True)
    assert "STE-SEMICOLON" not in _rules(result)


# Rule 6.6: no paragraph of more than six sentences.

SENTENCE = "The tool reads the file. "


def test_paragraph_of_seven_sentences_is_a_finding() -> None:
    text = SENTENCE * 7 + "\n"
    result = analyze(text, text_type="description", markdown=True)
    assert _refs(result, "STE-PARAGRAPH-LENGTH") == ["Rule 6.6"]


def test_paragraph_of_seven_sentences_in_plain_text_is_a_finding() -> None:
    result = analyze(SENTENCE * 7, text_type="description")
    assert "STE-PARAGRAPH-LENGTH" in _rules(result)


def test_paragraph_of_six_sentences_is_not_a_finding() -> None:
    text = SENTENCE * 6 + "\n\n" + SENTENCE * 6 + "\n"
    result = analyze(text, text_type="description", markdown=True)
    assert "STE-PARAGRAPH-LENGTH" not in _rules(result)


def test_list_items_and_table_rows_are_not_one_paragraph() -> None:
    items = "".join(f"- {SENTENCE}\n" for _ in range(7))
    rows = "| A | B |\n|---|---|\n" + "".join(f"| {SENTENCE} | {SENTENCE} |\n" for _ in range(4))
    result = analyze(items + "\n" + rows, text_type="description", markdown=True)
    assert "STE-PARAGRAPH-LENGTH" not in _rules(result)


def test_lines_of_code_are_not_sentences_of_a_paragraph() -> None:
    text = SENTENCE * 5 + "\n```\nrun a.\nrun b.\nrun c.\n```\n"
    result = analyze(text, text_type="description", markdown=True)
    assert "STE-PARAGRAPH-LENGTH" not in _rules(result)


def test_paragraph_rule_is_for_description_only() -> None:
    text = "Close the valve. " * 7 + "\n"
    result = analyze(text, text_type="procedure", markdown=True)
    assert "STE-PARAGRAPH-LENGTH" not in _rules(result)
