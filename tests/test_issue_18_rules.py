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
