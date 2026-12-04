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


# Rule 3.5: the "-ing" form of a verb only as a technical noun or as a
# modifier in a technical noun.


def _ing(result) -> list[str]:
    return [f.evidence.get("word") for f in result.findings if f.rule_id == "STE-ING-FORM"]


def test_ing_form_of_approved_verb_as_verb_is_a_finding() -> None:
    result = analyze("1. Run the check before starting the build.\n", "procedure", markdown=True)
    assert _ing(result) == ["starting"]
    assert _refs(result, "STE-ING-FORM") == ["Rule 3.5"]


def test_ing_form_in_description_is_a_finding() -> None:
    result = analyze("The tool stops the test after starting the build.\n", "description",
                     markdown=True)
    assert _ing(result) == ["starting"]


def test_approved_ing_nouns_and_adjectives_are_not_findings() -> None:
    text = "Close the opening. Install the missing bolts. Remove the remaining parts.\n"
    result = analyze(text, "procedure", markdown=True)
    assert _ing(result) == []


def test_ing_modifier_in_a_technical_noun_is_not_a_finding() -> None:
    result = analyze("Clean the grinding wheel.\n", "procedure", markdown=True)
    assert _ing(result) == []


def test_ing_word_list_entry_is_not_a_finding(tmp_path) -> None:
    glossary = tmp_path / "words.yaml"
    glossary.write_text("technical_nouns:\n  - word: logging\n", encoding="utf-8")
    result = analyze("The tool stops logging the errors.\n", "description",
                     [str(glossary)], markdown=True)
    assert _ing(result) == []


def test_ing_name_in_code_is_not_a_finding(tmp_path) -> None:
    glossary = tmp_path / "words.yaml"
    glossary.write_text("technical_nouns:\n  - word: starting\n", encoding="utf-8")
    result = analyze("The tool reads `starting` from the file.\n", "description",
                     [str(glossary)], markdown=True)
    assert _ing(result) == []


# Rules 1.7 and 1.13: a technical noun is not a verb, and a technical verb is
# not a noun.

WORD_LIST = (
    "technical_nouns:\n"
    "  - word: review\n"
    "  - word: reviewer\n"
    "  - word: branch\n"
    "  - word: commit\n"
    "  - word: check\n"
    "technical_verbs:\n"
    "  - word: merge\n"
    "  - word: commit\n"
)


def _pos(tmp_path, text: str, text_type: str = "description") -> list[tuple[str, str]]:
    glossary = tmp_path / "words.yaml"
    glossary.write_text(WORD_LIST, encoding="utf-8")
    result = analyze(text, text_type, [str(glossary)], markdown=True)
    return [
        (f.evidence.get("word"), f.evidence.get("rule_ref"))
        for f in result.findings
        if f.rule_id == "STE-WORD-LIST-POS"
    ]


def test_noun_only_entry_used_as_verb_is_a_finding(tmp_path) -> None:
    assert _pos(tmp_path, "The reviewer reviews the design.\n") == [("reviews", "Rule 1.7")]


def test_verb_only_entry_used_as_noun_is_a_finding(tmp_path) -> None:
    assert _pos(tmp_path, "1. Do the merge.\n", "procedure") == [("merge", "Rule 1.13")]


def test_entries_used_in_their_own_part_of_speech_are_not_findings(tmp_path) -> None:
    text = "The reviewer writes the review.\n\nMerge the branch.\n"
    assert _pos(tmp_path, text) == []


def test_entry_listed_as_noun_and_verb_is_not_a_finding(tmp_path) -> None:
    text = "1. Commit the change.\n2. Push the commit.\n"
    assert _pos(tmp_path, text, "procedure") == []


def test_noun_entry_with_an_approved_verb_is_not_a_finding(tmp_path) -> None:
    assert _pos(tmp_path, "1. Check the branch.\n", "procedure") == []


# Rule 3.6: in descriptive writing, the passive only if the agent is unknown.


def _passive(text: str, text_type: str) -> list[str]:
    result = analyze(text, text_type, markdown=True)
    return [text[f.start : f.end] for f in result.findings if f.rule_id == "STE-PASSIVE"]


def test_description_passive_with_by_agent_is_a_finding() -> None:
    assert _passive("The file is read by the reviewer.\n", "description") == ["read"]


def test_description_passive_without_agent_is_not_a_finding() -> None:
    assert _passive("The file is read.\n", "description") == []


def test_procedure_passive_without_agent_is_still_a_finding() -> None:
    assert _passive("1. The valve is closed by the operator.\n2. The file is read.\n",
                    "procedure") != []


# The rule numbers of two findings.

LONG_SENTENCE = (
    "The tool reads each line of the file and then the tool shows each error of "
    "the text on the screen of the computer for the person who uses it."
)  # 30 words


def _finding(text: str, text_type: str, rule_id: str):
    return next(f for f in analyze(text, text_type).findings if f.rule_id == rule_id)


def test_sentence_length_cites_rule_5_1_in_procedure() -> None:
    finding = _finding(LONG_SENTENCE, "procedure", "STE-SENTENCE-LENGTH")
    assert finding.evidence["rule_ref"] == "Rule 5.1"
    assert "(Rule 5.1)" in finding.message


def test_sentence_length_cites_rule_6_3_in_description() -> None:
    finding = _finding(LONG_SENTENCE, "description", "STE-SENTENCE-LENGTH")
    assert finding.evidence["rule_ref"] == "Rule 6.3"
    assert "(Rule 6.3)" in finding.message


def test_one_instruction_cites_rule_5_2() -> None:
    finding = _finding("Remove the cover and clean the surface.", "procedure",
                       "STE-ONE-INSTRUCTION")
    assert finding.evidence["rule_ref"] == "Rule 5.2"
    assert "(Rule 5.2)" in finding.message
