"""
Error CLASSIFICATION: maps ERRANT edit types (Bryant et al., 2017) onto the
assignment's error categories and produces a human-readable explanation.

ERRANT aligns the original and corrected sentence, extracts minimal edits and
labels each edit as  <op>:<type>  where op is M (missing), U (unnecessary) or
R (replacement), e.g. R:VERB:SVA, M:DET, U:PREP, R:NOUN:NUM, R:WO.
"""
from .rules import SVA, TENSE, DET, PREP, PRON, WO, NUM

OTHER_LABELS = {
    "SPELL": "Spelling", "ORTH": "Capitalisation / orthography", "PUNCT": "Punctuation",
    "VERB:FORM": "Verb form", "VERB:INFL": "Verb form", "MORPH": "Word form (morphology)",
    "VERB": "Word choice (verb)", "NOUN": "Word choice (noun)", "ADJ": "Word choice (adjective)",
    "ADV": "Word choice (adverb)", "ADJ:FORM": "Adjective form", "CONJ": "Conjunction",
    "PART": "Particle", "CONTR": "Contraction", "NOUN:POSS": "Possessive", "OTHER": "Other",
}

CORE_CATEGORIES = [SVA, TENSE, DET, PREP, PRON, WO, NUM]


def errant_to_category(etype: str) -> str:
    """'R:VERB:SVA' -> 'Subject-verb agreement' etc."""
    parts = etype.split(":", 1)
    body = parts[1] if len(parts) > 1 else parts[0]
    if body == "VERB:SVA":
        return SVA
    if body in ("VERB:TENSE",):
        return TENSE
    if body == "DET":
        return DET
    if body == "PREP":
        return PREP
    if body == "PRON":
        return PRON
    if body == "WO":
        return WO
    if body in ("NOUN:NUM", "NOUN:INFL"):
        return NUM
    return OTHER_LABELS.get(body, "Other")


def explain(category: str, op: str, o: str, c: str) -> str:
    """Template explanation for an edit coming from the neural model."""
    o, c = o.strip(), c.strip()
    if op == "M":
        act = f"insert '{c}'"
    elif op == "U":
        act = f"remove '{o}'"
    else:
        act = f"replace '{o}' with '{c}'"
    why = {
        SVA: "the verb must agree in number and person with its subject",
        TENSE: "the verb tense/aspect must match the time reference given by the context",
        DET: "the noun phrase needs the correct article or determiner",
        PREP: "this word combination requires a different preposition (collocation)",
        PRON: "the pronoun must agree with its antecedent and have the right case",
        WO: "English word order requires this arrangement",
        NUM: "the noun must be singular or plural to match its determiner/quantifier",
        "Spelling": "the word is misspelled",
        "Punctuation": "punctuation is missing or incorrect",
        "Capitalisation / orthography": "capitalisation or orthography is incorrect",
        "Verb form": "the wrong form of the verb is used (e.g. infinitive vs. participle)",
    }.get(category, "it makes the sentence grammatical and fluent")
    return f"{act[0].upper() + act[1:]} because {why}."
