"""Tier-3 semantic heuristics: pronouns, topic sentence, POS mismatch."""

from __future__ import annotations

from typing import Never

from spacy.tokens import Doc, Span, Token

from ste100.core.schema import (
    DictionaryRecord,
    Finding,
    Severity,
    Suggestion,
    TextType,
    WordStatus,
)
from ste100.rules.context import AnalysisContext
from ste100.rules.spacy_util import (
    content_tokens,
    is_fragment,
    is_heading_or_label,
    sentence_index,
)

RULE_PRONOUN = "STE-PRONOUN-AMBIG"
RULE_TOPIC = "STE-TOPIC-SENTENCE"
RULE_POS = "STE-POS-MISMATCH"
RULE_WORD_LIST_POS = "STE-WORD-LIST-POS"

_SINGULAR_PRONOUNS = frozenset({"it", "this"})
_PLURAL_PRONOUNS = frozenset({"these", "those", "they"})
_TARGET_PRONOUNS = _SINGULAR_PRONOUNS | _PLURAL_PRONOUNS

_COORD_STARTERS = frozenset({"and", "but", "or", "nor", "yet", "so"})
_DUMMY_IT_PREDICATES = frozenset(
    {"important", "necessary", "essential", "recommended"}
)
_META_OPENERS = frozenset(
    {
        "note",
        "notice",
        "remember",
        "important",
        "warning",
        "caution",
        "tip",
        "overview",
        "introduction",
        "summary",
        "section",
        "chapter",
        "paragraph",
    }
)

_SPACY_TO_COARSE = {
    "VERB": "verb",
    "AUX": "verb",
    "NOUN": "noun",
    "PROPN": "noun",
    "ADJ": "adjective",
}

_DICT_POS_ALIASES = {
    "verb": "verb",
    "v": "verb",
    "noun": "noun",
    "n": "noun",
    "adjective": "adjective",
    "adj": "adjective",
    "a": "adjective",
}

# Coarse conflicts we report (plan-locked).
_CONFLICT_PAIRS = frozenset(
    {
        frozenset({"verb", "noun"}),
        frozenset({"adjective", "noun"}),
    }
)

_SKIP_STATUSES = frozenset(
    {
        WordStatus.UNAPPROVED,
        WordStatus.FORBIDDEN,
        WordStatus.NOT_APPROVED_TECHNICAL_VERB,
        WordStatus.TECHNICAL_NOUN,
        WordStatus.TECHNICAL_VERB,
    }
)


def _normalize_dict_pos(raw: str | None) -> str | None:
    if not raw:
        return None
    key = raw.strip().lower()
    return _DICT_POS_ALIASES.get(key)


def _spacy_coarse(token: Token) -> str | None:
    return _SPACY_TO_COARSE.get(token.pos_)


def _is_plural_noun(token: Token) -> bool:
    if token.tag_ in {"NNS", "NNPS"}:
        return True
    if token.pos_ in {"NOUN", "PROPN"} and token.morph.get("Number") == ["Plur"]:
        return True
    return False


def _is_coordinated_plural(token: Token) -> bool:
    """True when a singular noun is coordinated (A and B → plural antecedent)."""
    if any(c.dep_ == "cc" for c in token.children):
        return True
    if token.dep_ == "conj":
        return True
    return False


def _core_noun_candidates(sent: Span, *, plural: bool) -> list[Token]:
    """Core-argument nouns that could antecede a pronoun of the given number."""
    out: list[Token] = []
    for token in sent:
        if token.pos_ not in {"NOUN", "PROPN"}:
            continue
        if token.dep_ not in {"nsubj", "nsubjpass", "dobj", "attr", "pobj", "appos"}:
            continue
        if token.dep_ == "compound":
            continue
        is_pl = _is_plural_noun(token) or _is_coordinated_plural(token)
        if plural == is_pl:
            out.append(token)
    return out


def _subject_candidates(sent: Span, *, plural: bool) -> list[Token]:
    """Subject nouns only — preferred clear antecedents for it/they."""
    out: list[Token] = []
    for token in sent:
        if token.pos_ not in {"NOUN", "PROPN"}:
            continue
        if token.dep_ not in {"nsubj", "nsubjpass"}:
            continue
        is_pl = _is_plural_noun(token) or _is_coordinated_plural(token)
        if plural == is_pl:
            out.append(token)
    return out


def _pronoun_number(lemma: str) -> bool | None:
    """Return True if plural, False if singular, None if unknown."""
    if lemma in _PLURAL_PRONOUNS:
        return True
    if lemma in _SINGULAR_PRONOUNS:
        return False
    return None


def check_pronoun_ambiguity(doc: Doc, context: AnalysisContext) -> list[Finding]:
    """Flag ambiguous it/this/these/those/they (WARNING; both text types).

    Conservative: flag when the prior sentence has no clear same-number noun
    antecedent, or has multiple same-number noun candidates.
    A single matching subject in the prior sentence is treated as clear.
    """
    text_type = context.text_type
    if text_type is TextType.PROCEDURE:
        resolved = TextType.PROCEDURE
    elif text_type is TextType.DESCRIPTION:
        resolved = TextType.DESCRIPTION
    else:
        _exhaustive: Never = text_type
        raise AssertionError(f"Unhandled TextType: {_exhaustive}")

    sents = list(doc.sents)
    findings: list[Finding] = []
    for sent_i, sent in enumerate(sents):
        if is_heading_or_label(sent):
            continue
        for token in sent:
            lemma = token.lemma_.lower()
            surface = token.text.lower()
            key = lemma if lemma in _TARGET_PRONOUNS else surface
            if key not in _TARGET_PRONOUNS:
                continue
            # Focus on subject / core argument uses (conservative).
            if token.pos_ not in {"PRON", "DET"}:
                continue
            if token.dep_ not in {"nsubj", "nsubjpass", "expl", "dobj", "pobj", "attr"}:
                continue

            # Expletive / "It is important…" — topic rule handles this.
            if key == "it" and (
                token.dep_ == "expl"
                or any(t.lemma_.lower() in _DUMMY_IT_PREDICATES for t in sent)
            ):
                continue

            plural = _pronoun_number(key)
            if plural is None:
                continue

            if sent_i == 0:
                cue = "no_prior_sentence"
                candidates: list[str] = []
            else:
                prior = sents[sent_i - 1]
                subjects = _subject_candidates(prior, plural=plural)
                if len(subjects) == 1:
                    # Clear subject antecedent — do not flag.
                    continue
                nouns = _core_noun_candidates(prior, plural=plural)
                candidates = [t.text for t in nouns]
                if len(subjects) == 0 and len(nouns) == 1:
                    continue
                if len(nouns) == 0 and len(subjects) == 0:
                    cue = "no_clear_antecedent"
                else:
                    cue = "multiple_antecedents"
                    candidates = [t.text for t in (subjects or nouns)]

            conf = 0.7 if cue == "multiple_antecedents" else 0.6
            findings.append(
                Finding(
                    rule_id=RULE_PRONOUN,
                    severity=Severity.WARNING,
                    message=(
                        f"Pronoun '{token.text}' may be ambiguous; name the noun "
                        "instead of using a vague pronoun."
                    ),
                    start=token.idx,
                    end=token.idx + len(token.text),
                    sentence=sentence_index(doc, sent),
                    evidence={
                        "confidence": conf,
                        "parse_cue": cue,
                        "text_type": resolved.value,
                        "rule_ref": "STE pronoun clarity",
                        "pronoun": token.text,
                        "candidates": candidates,
                    },
                    suggestions=[
                        Suggestion(
                            replacement=f"Name the noun instead of '{token.text}'",
                            confidence=conf,
                            automatic=False,
                        )
                    ],
                )
            )
    return findings


def _first_content_sentence(
    doc: Doc, headings: tuple[tuple[int, int], ...] = (), markdown: bool = False
) -> Span | None:
    for sent in doc.sents:
        if is_heading_or_label(sent):
            continue
        if any(a <= sent.start_char < b for a, b in headings):
            continue  # a Markdown heading is not the topic sentence
        if markdown and is_fragment(sent):
            continue  # a label line or a table cell is not the topic sentence
        if not content_tokens(sent):
            continue
        return sent
    return None


def _starts_with_pronoun_or_demonstrative(sent: Span) -> bool:
    tokens = content_tokens(sent)
    if not tokens:
        return False
    first = tokens[0]
    lemma = first.lemma_.lower()
    surface = first.text.lower()
    if lemma in _TARGET_PRONOUNS or surface in _TARGET_PRONOUNS:
        return True
    if first.pos_ == "PRON":
        return True
    if first.tag_ == "DT" and surface in {"this", "these", "those", "that"}:
        return True
    return False


def _is_pure_coordination(sent: Span) -> bool:
    tokens = content_tokens(sent)
    if not tokens:
        return False
    return tokens[0].text.lower() in _COORD_STARTERS


def _is_meta_comment_without_topic(sent: Span) -> bool:
    """Meta openers like 'Note that...' / 'This section...' without a topic noun subject."""
    tokens = content_tokens(sent)
    if not tokens:
        return False
    first = tokens[0]
    first_l = first.lemma_.lower()
    surface = first.text.lower()

    # "It is important / necessary / recommended ..."
    if surface == "it" and len(tokens) >= 2:
        if any(t.lemma_.lower() in _DUMMY_IT_PREDICATES for t in tokens[:6]):
            return True

    # "Note that...", "Remember that...", "Warning: ..."
    if first_l in _META_OPENERS or surface in _META_OPENERS:
        # ALL-CAPS WARNING/CAUTION labels glued to the next line by spaCy.
        if first.text.isupper() and any(
            t.dep_ in {"nsubj", "nsubjpass"}
            and t.pos_ in {"NOUN", "PROPN"}
            and t.i > first.i
            for t in sent
        ):
            return False
        return True

    # "This section / chapter / paragraph ..."
    if surface in {"this", "these"} and len(tokens) >= 2:
        if tokens[1].lemma_.lower() in _META_OPENERS:
            return True
    return False


def _topic_fragment(sent: Span) -> bool:
    """Structural fragment for topic checks (avoid spaCy verb/noun mis-tags)."""
    tokens = content_tokens(sent)
    if len(tokens) <= 2:
        return True
    has_noun_subj = any(
        t.dep_ in {"nsubj", "nsubjpass"} and t.pos_ in {"NOUN", "PROPN"} for t in sent
    )
    if has_noun_subj:
        return False
    if is_fragment(sent):
        return True
    return False


def check_topic_sentence(doc: Doc, context: AnalysisContext) -> list[Finding]:
    """Flag weak opening topic sentences in descriptions only (WARNING)."""
    if context.text_type is TextType.PROCEDURE:
        return []
    if context.text_type is not TextType.DESCRIPTION:
        _exhaustive: Never = context.text_type
        raise AssertionError(f"Unhandled TextType: {_exhaustive}")

    sent = _first_content_sentence(doc, context.heading_spans, context.markdown)
    if sent is None:
        return []

    cues: list[str] = []
    if _starts_with_pronoun_or_demonstrative(sent):
        cues.append("pronoun_or_demonstrative_start")
    if _topic_fragment(sent):
        cues.append("fragment")
    if _is_pure_coordination(sent):
        cues.append("pure_coordination")
    if _is_meta_comment_without_topic(sent):
        cues.append("meta_comment")

    if not cues:
        return []

    conf = 0.65
    start = sent.start_char
    end = sent.end_char
    return [
        Finding(
            rule_id=RULE_TOPIC,
            severity=Severity.WARNING,
            message=(
                "The first sentence should state the topic clearly; this opener "
                "looks weak (pronoun/demonstrative, fragment, coordination, or "
                "meta-comment)."
            ),
            start=start,
            end=end,
            sentence=sentence_index(doc, sent),
            evidence={
                "confidence": conf,
                "parse_cue": "+".join(cues),
                "text_type": TextType.DESCRIPTION.value,
                "rule_ref": "STE topic sentence",
            },
            suggestions=[
                Suggestion(
                    replacement="Put the topic noun in the first sentence",
                    confidence=conf,
                    automatic=False,
                )
            ],
        )
    ]


def _has_determiner(token: Token) -> bool:
    return any(c.dep_ == "det" for c in token.children)


def _pos_high_confidence(token: Token, observed: str, approved: str) -> bool:
    """High-confidence when the clash is a clear ROOT / verbal or nominal use."""
    if observed == "verb" and approved == "noun":
        if token.dep_ == "ROOT" and token.tag_ in {"VB", "VBD", "VBZ", "VBP", "VBN", "VBG"}:
            return True
        if token.pos_ == "VERB" and token.dep_ in {"ROOT", "xcomp", "ccomp", "advcl"}:
            return True
    if observed == "noun" and approved == "verb":
        # Require determiner / clear NP use — avoid 3sg verb mis-tagged as NNS.
        if not _has_determiner(token) and token.tag_ in {"NNS", "NNPS"}:
            return False
        if token.pos_ in {"NOUN", "PROPN"} and _has_determiner(token):
            if token.dep_ in {"nsubj", "nsubjpass", "dobj", "pobj", "attr", "ROOT"}:
                return True
        return False
    if observed == "noun" and approved == "adjective":
        if token.pos_ in {"NOUN", "PROPN"} and token.dep_ in {
            "nsubj",
            "dobj",
            "pobj",
            "attr",
            "ROOT",
        }:
            return True
    if observed == "adjective" and approved == "noun":
        if token.pos_ == "ADJ" and token.dep_ in {"amod", "acomp", "ROOT"}:
            return True
    return False


def _is_likely_verb_mistagged_as_noun(token: Token, approved: str) -> bool:
    """Skip common spaCy sm mis-tags of 3sg verbs (e.g. 'supplies' as NNS)."""
    if approved != "verb":
        return False
    if token.pos_ not in {"NOUN", "PROPN"}:
        return False
    if _has_determiner(token):
        return False
    # Bare finite-looking form without NP cues.
    if token.tag_ in {"NNS", "NNPS"} and token.dep_ in {"ROOT", "ccomp", "xcomp"}:
        return True
    return False


def check_pos_mismatch(doc: Doc, context: AnalysisContext) -> list[Finding]:
    """Flag approved-dictionary POS clashes (verb↔noun / adj↔noun).

    Skips unapproved vocabulary (owned by Tier-1) and TN/TV seeds.
    Default WARNING; ERROR only for high-confidence clashes.
    """
    text_type = context.text_type
    if text_type is TextType.PROCEDURE:
        resolved = TextType.PROCEDURE
    elif text_type is TextType.DESCRIPTION:
        resolved = TextType.DESCRIPTION
    else:
        _exhaustive: Never = text_type
        raise AssertionError(f"Unhandled TextType: {_exhaustive}")

    engine = context.dictionary
    findings: list[Finding] = []
    seen: set[int] = set()

    for sent in doc.sents:
        if is_heading_or_label(sent):
            continue
        fragment = is_fragment(sent)
        for token in sent:
            if (
                token.i in seen
                or token.i in context.term_tokens
                or token.i in context.name_tokens
                or token.i in context.code_word_tokens
            ):
                continue
            if token.is_space or token.is_punct or token.tag_ == "LS":
                continue
            observed = _spacy_coarse(token)
            if observed is None:
                continue

            records = engine.lookup_records(token.text)
            if not records:
                # Try lemma for inflected forms already indexed via inflections.
                records = engine.lookup_records(token.lemma_)
            if not records:
                continue
            # There is no clash if any recorded sense is approved for the part
            # of speech actually used: "set" is approved as both noun and verb,
            # and a POS-blind lookup keeps only whichever sense indexed last.
            if any(
                r.status is WordStatus.APPROVED
                and _normalize_dict_pos(r.part_of_speech) == observed
                for r in records
            ):
                continue
            # Report against a sense that genuinely conflicts, not whichever
            # one happened to be indexed last.
            record = next(
                (
                    r
                    for r in records
                    if frozenset(
                        {_normalize_dict_pos(r.part_of_speech), observed}
                    )
                    in _CONFLICT_PAIRS
                ),
                records[0],
            )
            if record.status in _SKIP_STATUSES:
                continue
            if record.status is not WordStatus.APPROVED:
                continue

            approved = _normalize_dict_pos(record.part_of_speech)
            if approved is None or approved == observed:
                continue
            if frozenset({approved, observed}) not in _CONFLICT_PAIRS:
                continue
            if _is_likely_verb_mistagged_as_noun(token, approved):
                continue

            high = _pos_high_confidence(token, observed, approved) and not fragment
            sev = Severity.ERROR if high else Severity.WARNING
            conf = 0.9 if high else (0.5 if fragment else 0.65)
            findings.append(
                Finding(
                    rule_id=RULE_POS,
                    severity=sev,
                    message=(
                        f"Word '{token.text}' is approved as {approved} but appears "
                        f"used as {observed}; use the approved part of speech "
                        "(or an approved alternative)."
                    ),
                    start=token.idx,
                    end=token.idx + len(token.text),
                    sentence=sentence_index(doc, sent),
                    evidence={
                        "confidence": conf,
                        "parse_cue": f"dict:{approved}|spacy:{observed}|{token.tag_}/{token.dep_}",
                        "text_type": resolved.value,
                        "rule_ref": "Rule 1.2 / 1.3",
                        "word": token.text,
                        "approved_pos": approved,
                        "observed_pos": observed,
                        "status": record.status.value,
                    },
                    suggestions=[
                        Suggestion(
                            replacement="Use the approved part of speech",
                            confidence=conf,
                            automatic=False,
                        )
                    ],
                )
            )
            seen.add(token.i)
    return findings


# Places of a noun: a word in one of them is not a clear verb.
_NOMINAL_DEPS = frozenset(
    {
        "nsubj", "nsubjpass", "dobj", "pobj", "appos", "dative", "attr",
        "npadvmod", "compound", "amod", "nmod", "poss",
    }
)
# Dependents after a verb that complete it: an object, a preposition, an
# adverb, a clause.
_COMPLEMENT_DEPS = frozenset(
    {
        "dobj", "dative", "prep", "advmod", "advcl", "ccomp", "xcomp", "prt",
        "neg", "acomp", "attr", "oprd", "npadvmod",
    }
)
# Places of a clear noun, with a determiner or a possessive in front of it.
_NOUN_DEPS = frozenset({"nsubj", "nsubjpass", "dobj", "pobj", "attr", "conj", "appos"})


def _word_list_only(
    records: list[DictionaryRecord], status: WordStatus, pos: str, words: set[str]
) -> DictionaryRecord | None:
    """The word-list record of ``status`` if the dictionary and the word lists
    have no sense of the form in the other part of speech, ``pos``."""
    if any((r.part_of_speech or "").lower() == pos for r in records):
        return None
    return next(
        (r for r in records if r.status is status and r.word.strip().lower() in words),
        None,
    )


def _subject(token: Token) -> Token | None:
    """The subject of a verb, or of the verb that it is joined to by "and"."""
    for verb in (token, token.head if token.dep_ == "conj" else None):
        if verb is None or verb.pos_ not in {"VERB", "AUX"}:
            continue
        for child in verb.children:
            if child.dep_ in {"nsubj", "nsubjpass"}:
                return child
    return None


def _clear_verb(token: Token) -> bool:
    """True if the parse makes ``token`` a verb with no doubt.

    The parser often reads a noun as a verb in a list of nouns, a table cell
    or before a number ("lines 207 to 251"). So a word with the dependents of
    a noun ("the card labels") is not a verb, and each form needs its own cue:

    - a past participle: a passive or perfect auxiliary ("was reviewed");
    - an "-ing" form: an object ("setting the field");
    - a base form: a modal or "do" ("would not update"), or the imperative at
      the start of a sentence, with an object ("Review the design.");
    - a present or past form: a subject, and an object, a preposition, an
      adverb or a clause after it ("The reviewer reviews the design."). The
      "-s" form is also the form of a plural noun, so its subject must be
      singular, and not a capitalized word just in front of it ("Character
      fields"). The plural present form must not have a singular noun as its
      subject ("host name, server details").
    """
    if token.pos_ != "VERB" or token.dep_ in _NOMINAL_DEPS:
        return False
    doc = token.doc
    nxt = doc[token.i + 1] if token.i + 1 < len(doc) else None
    if nxt is not None and any(ch.isdigit() for ch in nxt.text):
        return False  # a label and a number: "line 203", "tests BT-005"
    if token.text[:1].isupper() and nxt is not None and nxt.text[:1].isupper():
        return False  # a name of more than one word: "Setting Builder"
    kids = list(token.children)
    deps = {c.dep_ for c in kids}
    if deps & {"det", "compound", "amod", "poss", "nummod"}:
        return False  # the dependents of a noun: "the card labels"
    tag = token.tag_
    if tag == "VBN":
        return bool(deps & {"auxpass", "aux"})
    if tag == "VBG":
        return "dobj" in deps
    if tag == "VB":
        if any(c.dep_ in {"aux", "neg"} and (c.tag_ == "MD" or c.lemma_ == "do") for c in kids):
            return True
        first = next((t for t in token.sent if not t.is_space and not t.is_punct), None)
        return (
            token.dep_ == "ROOT"
            and first is not None
            and first.i == token.i
            and "dobj" in deps
            and not deps & {"nsubj", "nsubjpass"}
        )
    if tag not in {"VBZ", "VBD", "VBP"}:
        return False
    if not any(c.i > token.i and c.dep_ in _COMPLEMENT_DEPS for c in kids):
        return False
    subject = _subject(token)
    if subject is None:
        return False
    if tag == "VBZ":
        # Also the form of a plural noun ("Character fields", "repairs outlines").
        if subject.tag_ not in {"NN", "NNP", "PRP", "WDT"} and subject.pos_ != "PRON":
            return False
        if subject.i == token.i - 1 and subject.text[:1].isupper():
            return False
    if tag == "VBP" and subject.tag_ in {"NN", "NNP"}:
        return False  # "host name, server details": a singular noun before
    return True


def _clear_noun(token: Token) -> bool:
    if token.pos_ != "NOUN" or token.tag_ not in {"NN", "NNS"}:
        return False
    if token.dep_ not in _NOUN_DEPS:
        return False
    return any(c.dep_ in {"det", "poss"} for c in token.children)


def check_word_list_pos(doc: Doc, context: AnalysisContext) -> list[Finding]:
    """Flag a word-list technical noun used as a verb (Rule 1.7) and a
    word-list technical verb used as a noun (Rule 1.13).

    "The reviewer reviews the design." with ``review`` listed only as a noun.
    Not flagged: a word that the dictionary or a word list also has in the
    part of speech used, a name or a word in code, a term of more than one
    word, and a heading. A verb needs a subject, an auxiliary or an object; a
    noun needs a determiner or a possessive.
    """
    engine = context.dictionary
    words = engine.glossary_words
    if not words:
        return []
    findings: list[Finding] = []
    for sent in doc.sents:
        if is_heading_or_label(sent):
            continue
        if any(a <= sent.start_char < b for a, b in context.heading_spans):
            continue
        for token in sent:
            if (
                token.i in context.term_tokens
                or token.i in context.name_tokens
                or token.i in context.code_word_tokens
            ):
                continue
            if token.pos_ == "VERB":  # tested with _clear_verb after the lookup
                status, other, rule_ref, used = (
                    WordStatus.TECHNICAL_NOUN, "verb", "Rule 1.7", "verb")
            elif _clear_noun(token):
                status, other, rule_ref, used = (
                    WordStatus.TECHNICAL_VERB, "noun", "Rule 1.13", "noun")
            else:
                continue
            records = engine.lookup_records(token.text)
            if not records and token.lemma_.lower() != token.text.lower():
                records = engine.lookup_records(token.lemma_)
            record = _word_list_only(records, status, other, words)
            if record is None:
                continue
            if used == "verb" and not _clear_verb(token):
                continue
            listed = "technical noun" if used == "verb" else "technical verb"
            findings.append(
                Finding(
                    rule_id=RULE_WORD_LIST_POS,
                    severity=Severity.ERROR,
                    message=(
                        f"'{record.word}' is in the word list only as a {listed}. "
                        f"Do not use '{token.text}' as a {used} ({rule_ref})."
                    ),
                    start=token.idx,
                    end=token.idx + len(token.text),
                    sentence=sentence_index(doc, sent),
                    evidence={
                        "rule_ref": rule_ref,
                        "word": token.text,
                        "entry": record.word,
                        "listed_pos": "noun" if used == "verb" else "verb",
                        "observed_pos": used,
                        "parse_cue": f"{token.tag_}/{token.dep_}",
                    },
                    suggestions=[],
                )
            )
    return findings


def check_semantic(doc: Doc, context: AnalysisContext) -> list[Finding]:
    """Run all Tier-3 semantic checks (convenience aggregator)."""
    findings: list[Finding] = []
    findings.extend(check_pronoun_ambiguity(doc, context))
    findings.extend(check_topic_sentence(doc, context))
    findings.extend(check_pos_mismatch(doc, context))
    return findings
