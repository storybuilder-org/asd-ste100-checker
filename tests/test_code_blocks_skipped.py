"""process #24: a fenced code block is left out of the check, wherever it sits.

The result lists each skipped block with its first and last line, the way it
lists the parts, so a reader can see what was not checked.
"""

from __future__ import annotations

from ste100.core.analyzer import analyze


def _inside(text: str, start: str, end: str, markdown: bool = True):
    a = text.index(start)
    b = text.index(end, text.index("\n", a)) + len(end)  # after the opening line
    result = analyze(text, text_type="procedure", markdown=markdown)
    return [f for f in result.findings if a <= f.start < b], result


def test_words_in_code_comments_are_not_checked() -> None:
    text = (
        "Do the test.\n\n"
        "```csharp\n"
        "// The copy may stand alone; nothing else is needed.\n"
        "int total = Count(items);\n"
        "```\n"
    )
    inside, _ = _inside(text, "```csharp", "```\n")
    assert inside == []


def test_a_block_under_a_numbered_step_is_not_checked() -> None:
    text = (
        "1. Do the first step.\n"
        "   1. Add this code:\n\n"
        "      ```csharp\n"
        "      int total = Count(items);\n"
        "      ```\n\n"
        "2. Do the second step.\n"
    )
    inside, _ = _inside(text, "      ```csharp", "      ```\n")
    assert inside == []


def test_a_tilde_fence_is_not_checked() -> None:
    text = "Do the test.\n\n~~~\nvar x = Foo.Bar(1);\n~~~\n"
    inside, _ = _inside(text, "~~~", "~~~\n")
    assert inside == []


def test_the_result_lists_each_skipped_block() -> None:
    text = (
        "Do the test.\n"            # line 1
        "\n"                        # line 2
        "```csharp\n"               # line 3
        "int a = 1;\n"              # line 4
        "```\n"                     # line 5
        "\n"                        # line 6
        "Do the next test.\n"       # line 7
        "\n"                        # line 8
        "   ```\n"                  # line 9
        "int b = 2;\n"              # line 10
        "int c = 3;\n"              # line 11
        "   ```\n"                  # line 12
    )
    result = analyze(text, text_type="procedure", markdown=True)
    assert result.code_blocks == [
        {"first_line": 3, "last_line": 5},
        {"first_line": 9, "last_line": 12},
    ]


def test_text_after_a_block_is_still_checked() -> None:
    text = "Do the test.\n\n```\nint a = 1;\n```\n\nYou should do the test.\n"
    after = text.index("You should")
    result = analyze(text, text_type="procedure", markdown=True)
    assert [f for f in result.findings if f.start >= after] != []


def test_plain_text_has_no_code_blocks() -> None:
    result = analyze("Do the test.\n", text_type="procedure", markdown=False)
    assert result.code_blocks == []
