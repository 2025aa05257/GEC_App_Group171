"""
Rule-based grammatical error DETECTOR built on spaCy dependency parses.

Each rule inspects the parse of ONE sentence and returns `RuleIssue` objects
with: the error category, the token span in the sentence, a suggested
replacement and a human-readable explanation.

The rules are deliberately high-precision (they only fire on clear patterns).
They serve three purposes in the hybrid pipeline:
  1. Detection + classification evidence (which category, which words).
  2. A fallback correction when the neural model misses an error.
  3. A "licence" for the over-correction guard: model edits that coincide
     with a rule detection are trusted more.

Covered categories (assignment Task 1):
  Subject-verb agreement, Verb tense and aspect, Article and determiner,
  Preposition, Pronoun agreement, Word order, Singular/plural noun.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

from lemminflect import getInflection, getLemma

# ----------------------------------------------------------------------------
# Category names (shared with the classifier so labels are identical)
# ----------------------------------------------------------------------------
SVA = "Subject-verb agreement"
TENSE = "Verb tense and aspect"
DET = "Article and determiner"
PREP = "Preposition"
PRON = "Pronoun agreement"
WO = "Word order"
NUM = "Singular/plural noun"


@dataclass
class RuleIssue:
    category: str
    start: int            # token index (inclusive) in the sentence Doc
    end: int              # token index (exclusive)
    replacement: str      # text that should replace tokens[start:end]
    explanation: str
    rule_id: str
    confidence: float = 0.9
    extra: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            "category": self.category, "start": self.start, "end": self.end,
            "replacement": self.replacement, "explanation": self.explanation,
            "rule_id": self.rule_id, "confidence": self.confidence,
        }


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
SING_PRON = {"he", "she", "it", "this", "that", "everyone", "everybody", "someone",
             "somebody", "anyone", "anybody", "nobody", "no one", "each", "everything",
             "something", "nothing", "anything", "one", "either", "neither"}
PLUR_PRON = {"we", "they", "these", "those", "both", "many", "few", "several"}
SING_DETS = {"each", "every", "a", "an", "one", "this", "that", "another"}
PLUR_DETS = {"two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
             "many", "several", "few", "these", "those", "both", "various", "numerous",
             "multiple", "hundreds", "thousands", "dozens"}

PAST_TIME_WORDS = {"yesterday", "ago", "last"}
PAST_TIME_PHRASES = [r"\byesterday\b", r"\b\w+ ago\b", r"\blast (night|week|month|year|monday|tuesday|wednesday|thursday|friday|saturday|sunday|semester|summer|winter|time)\b",
                     r"\bin (19|20)\d\d\b", r"\bon (monday|tuesday|wednesday|thursday|friday|saturday|sunday) last\b"]

SUBJ_TO_OBJ = {"i": "me", "he": "him", "she": "her", "we": "us", "they": "them"}
OBJ_TO_SUBJ = {v: k for k, v in SUBJ_TO_OBJ.items()}
REFLEXIVE = {"i": "myself", "you": "yourself", "he": "himself", "she": "herself", "it": "itself",
             "we": "ourselves", "they": "themselves"}

# Head word -> preposition it requires ("" = takes a direct object, no preposition)
PREP_COLLOCATIONS = {
    # adjectives / participles
    ("interested", "ADJ"): "in", ("interested", "VERB"): "in",
    ("good", "ADJ"): "at", ("afraid", "ADJ"): "of", ("aware", "ADJ"): "of",
    ("capable", "ADJ"): "of", ("responsible", "ADJ"): "for", ("famous", "ADJ"): "for",
    ("married", "VERB"): "to", ("married", "ADJ"): "to", ("similar", "ADJ"): "to",
    ("different", "ADJ"): "from", ("proud", "ADJ"): "of", ("fond", "ADJ"): "of",
    ("addicted", "ADJ"): "to", ("addicted", "VERB"): "to", ("keen", "ADJ"): "on",
    ("dependent", "ADJ"): "on", ("satisfied", "ADJ"): "with", ("satisfied", "VERB"): "with",
    ("excited", "ADJ"): "about", ("bored", "ADJ"): "with",
    # verbs (lemma)
    ("depend", "VERB"): "on", ("rely", "VERB"): "on", ("insist", "VERB"): "on",
    ("focus", "VERB"): "on", ("concentrate", "VERB"): "on", ("consist", "VERB"): "of",
    ("listen", "VERB"): "to", ("belong", "VERB"): "to", ("succeed", "VERB"): "in",
    ("participate", "VERB"): "in", ("believe", "VERB"): "in", ("agree", "VERB"): "with",
    ("apologize", "VERB"): "for", ("wait", "VERB"): "for", ("search", "VERB"): "for",
    ("arrive", "VERB"): None,  # "at"/"in" both valid -> only "to" is wrong
    # transitive verbs that take NO preposition
    ("discuss", "VERB"): "", ("emphasize", "VERB"): "", ("emphasise", "VERB"): "",
    ("enter", "VERB"): "", ("reach", "VERB"): "", ("comprise", "VERB"): "",
    ("attend", "VERB"): "", ("approach", "VERB"): "", ("resemble", "VERB"): "",
    ("mention", "VERB"): "", ("describe", "VERB"): "", ("explain", "VERB"): "",
    ("marry", "VERB"): "", ("answer", "VERB"): "", ("request", "VERB"): "",
}
WRONG_ONLY = {("arrive", "VERB"): {"to"}}   # only flag these specific preps

FREQ_ADVERBS = {"always", "usually", "often", "never", "sometimes", "rarely", "seldom",
                "frequently", "generally", "normally", "hardly", "ever"}
WH_WORDS = {"where", "what", "when", "why", "how", "who", "which"}
EMBED_VERBS = {"know", "wonder", "tell", "ask", "understand", "remember", "forget",
               "explain", "show", "see", "find", "say", "guess", "decide", "learn"}

# words starting with a vowel letter but a consonant SOUND  -> "a"
UNCOUNTABLE_PLURALS = {"informations": "information", "advices": "advice", "furnitures": "furniture",
                       "equipments": "equipment", "luggages": "luggage", "baggages": "baggage",
                       "homeworks": "homework", "knowledges": "knowledge", "evidences": "evidence",
                       "feedbacks": "feedback", "softwares": "software", "machineries": "machinery",
                       "sceneries": "scenery", "jewelleries": "jewellery", "jewelries": "jewelry"}

A_EXCEPTIONS = re.compile(r"^(uni|use|usu|uti|ure|euro|eu|one|once|ubiq|ufo|uk\b|us\b|u\.)", re.I)
# words starting with a consonant letter but a vowel SOUND -> "an"
AN_EXCEPTIONS = re.compile(r"^(hour|honest|honor|honour|heir|herb\b)", re.I)
AN_ACRONYM_LETTERS = set("AEFHILMNORSX")


def _inflect(lemma: str, tag: str) -> Optional[str]:
    res = getInflection(lemma, tag)
    return res[0] if res else None


def _lemma(tok) -> str:
    if tok.lemma_ and tok.lemma_ != "-PRON-":
        return tok.lemma_.lower()
    upos = "VERB" if tok.pos_ in ("VERB", "AUX") else tok.pos_
    res = getLemma(tok.text.lower(), upos=upos)
    return res[0] if res else tok.text.lower()


def match_case(src: str, tgt: str) -> str:
    if src.isupper() and len(src) > 1:
        return tgt.upper()
    if src[:1].isupper():
        return tgt[:1].upper() + tgt[1:]
    return tgt


def needs_an(word: str) -> bool:
    """Phonetic heuristic for the a/an choice (based on SOUND, not spelling)."""
    w = word.strip("\"'(")
    if not w:
        return False
    if w.isupper() and len(w) <= 5 and w.isalpha():          # acronym: an MBA, a NASA?
        return w[0] in AN_ACRONYM_LETTERS
    if w[0].isdigit():
        return w.startswith(("8", "11", "18"))
    if AN_EXCEPTIONS.match(w):
        return True
    if A_EXCEPTIONS.match(w):
        return False
    return w[0].lower() in "aeiou"


# ----------------------------------------------------------------------------
# Subject number detection
# ----------------------------------------------------------------------------
def subject_number(subj) -> Optional[str]:
    """Return 'sing', 'plur', '1sg' (I), '2' (you) or None if unknown."""
    low = subj.text.lower()
    if low in UNCOUNTABLE_PLURALS:
        return "sing"
    # "either/neither ... or/nor": verb agrees with the nearer noun -> do not judge
    if any(c.lower_ in ("or", "nor") for c in subj.children) or \
            any(t.lower_ in ("neither", "either") for t in subj.subtree):
        return None
    # coordinated subject: "John and Mary"
    if any(c.dep_ == "conj" for c in subj.children) and any(c.lower_ == "and" for c in subj.children):
        return "plur"
    if low == "i":
        return "1sg"
    if low == "you":
        return "2"
    if low in SING_PRON:
        return "sing"
    if low in PLUR_PRON:
        return "plur"
    dets = {c.lower_ for c in subj.children if c.dep_ in ("det", "nummod", "amod", "predet")}
    if dets & {"each", "every"}:
        return "sing"
    if subj.tag_ in ("NN", "NNP") or (subj.pos_ == "PROPN" and subj.tag_ != "NNPS"):
        # collective/mass nouns behave as singular; "number of" handled loosely
        return "sing"
    if subj.tag_ in ("NNS", "NNPS"):
        return "plur"
    if subj.tag_ in ("VBG",):           # gerund subject: "Swimming is ..."
        return "sing"
    return None


def finite_verb(head):
    """Return the token that carries agreement for a clause headed by `head`."""
    auxes = [c for c in head.children if c.dep_ in ("aux", "auxpass") and c.i < head.i]
    if auxes:
        return auxes[0]
    return head


def agree_form(verb, number: str) -> Optional[str]:
    """Correct present/past form of `verb` for subject `number`, or None if already fine."""
    low = verb.text.lower()
    lemma = _lemma(verb)
    # modal verbs never inflect
    if verb.tag_ == "MD" or low in {"can", "could", "will", "would", "shall", "should", "may", "might", "must"}:
        return None
    if lemma == "be" or low in {"am", "is", "are", "was", "were"}:
        past = low in {"was", "were"}
        if number == "1sg":
            want = "was" if past else "am"
        elif number in ("plur", "2"):
            want = "were" if past else "are"
        else:
            want = "was" if past else "is"
        return None if low == want else want
    if verb.tag_ in ("VBD", "VBN", "VBG", "TO") or low.endswith("ed"):
        return None
    if verb.tag_ not in ("VBZ", "VBP", "VB"):
        return None
    if number == "sing":
        want = _inflect(lemma, "VBZ")
    else:
        want = _inflect(lemma, "VBP") or lemma
    if not want:
        return None
    return None if low == want.lower() else want


# ----------------------------------------------------------------------------
# Individual rules
# ----------------------------------------------------------------------------
def rule_subject_verb(doc) -> List[RuleIssue]:
    issues = []
    for tok in doc:
        if tok.dep_ not in ("nsubj", "nsubjpass", "expl"):
            continue
        head = tok.head
        if head.pos_ not in ("VERB", "AUX") and not (head.dep_ == "ROOT" and any(c.dep_ in ("aux", "cop") for c in head.children)):
            # copular sentences: "The results ... is significant" -> head is ADJ, verb is child 'cop'
            cops = [c for c in head.children if c.dep_ in ("cop", "aux", "auxpass") and c.i < head.i]
            if not cops:
                continue
            verb = cops[0]
        else:
            verb = finite_verb(head)
            if verb is head:
                cops = [c for c in head.children if c.dep_ == "cop"]
                if cops:
                    verb = cops[0]
        # Imperatives / infinitives / verbs after modal: skip
        if any(c.tag_ == "MD" for c in head.children if c.i < head.i) and verb.tag_ != "MD":
            continue
        if verb.text.startswith("'") or verb.text.lower() in ("'s", "'re", "'m"):
            continue                                 # contractions: leave to the model
        if tok.dep_ == "expl":                       # "There is/are + NP"
            attrs = [c for c in head.children if c.dep_ in ("attr", "nsubj")]
            if not attrs:
                continue
            number = subject_number(attrs[0])
        elif tok.lower_ in ("that", "which", "who") and head.dep_ == "relcl":
            number = subject_number(head.head)       # relative clause: agree with antecedent
        else:
            number = subject_number(tok)
            if tok.left_edge.tag_ == "VBG" and tok.left_edge.i < tok.i:
                number = "sing"                      # gerund phrase subject: "Understanding the concepts is"
        if not number:
            continue
        want = agree_form(verb, number)
        if want and verb.lower_ == "were" and number in ("sing", "1sg") and \
                any(t.lower_ in ("if", "wish", "though", "suppose", "imagine") for t in doc[:tok.i]):
            want = None          # subjunctive mood: "If I were you", "I wish she were here"
        if want:
            subj_txt = tok.text if tok.dep_ != "expl" else "the noun after 'there'"
            numtxt = {"sing": "singular (third person)", "plur": "plural", "1sg": "first person 'I'", "2": "'you'"}[number]
            issues.append(RuleIssue(
                SVA, verb.i, verb.i + 1, match_case(verb.text, want),
                f"The subject '{subj_txt}' is {numtxt}, so the verb '{verb.text}' should be '{want}'.",
                "SVA-1", 0.9, {"subject": subj_txt}))
    return issues


def _has_past_time_marker(doc) -> Optional[str]:
    text = doc.text.lower()
    for pat in PAST_TIME_PHRASES:
        m = re.search(pat, text)
        if m:
            return m.group(0)
    return None


def rule_tense(doc) -> List[RuleIssue]:
    """Present perfect / present simple used with a finished past-time adverbial."""
    issues = []
    marker = _has_past_time_marker(doc)
    if not marker:
        return issues
    for tok in doc:
        # present perfect: have/has + VBN  -> simple past
        if tok.tag_ == "VBN" and tok.pos_ == "VERB":
            auxes = [c for c in tok.children if c.dep_ == "aux" and c.lower_ in ("have", "has", "'ve", "'s")]
            if auxes and not any(c.dep_ == "auxpass" for c in tok.children):
                aux = auxes[0]
                past = _inflect(_lemma(tok), "VBD") or tok.text
                if aux.i + 1 == tok.i:
                    issues.append(RuleIssue(
                        TENSE, aux.i, tok.i + 1, past,
                        f"'{marker}' refers to a finished time in the past, so the simple past '{past}' is required instead of the present perfect '{aux.text} {tok.text}'.",
                        "TENSE-PP-PAST", 0.9, {"marker": marker}))
                else:   # adverb in between: "have already seen" -> drop aux only
                    issues.append(RuleIssue(
                        TENSE, aux.i, aux.i + 1, "", f"'{marker}' requires the simple past, not the present perfect.",
                        "TENSE-PP-PAST2", 0.7, {"marker": marker}))
                    issues.append(RuleIssue(TENSE, tok.i, tok.i + 1, past, "", "TENSE-PP-PAST2b", 0.7))
        # present simple main verb with past marker: "Yesterday I go" -> went
        elif tok.tag_ in ("VBZ", "VBP") and tok.pos_ == "VERB" and tok.dep_ in ("ROOT", "conj") \
                and not any(c.dep_ in ("aux",) for c in tok.children):
            past = _inflect(_lemma(tok), "VBD")
            if past and past.lower() != tok.lower_:
                issues.append(RuleIssue(
                    TENSE, tok.i, tok.i + 1, match_case(tok.text, past),
                    f"The time expression '{marker}' places the action in the past, so '{tok.text}' should be '{past}'.",
                    "TENSE-PRES-PAST", 0.8, {"marker": marker}))
    return issues


def rule_articles(doc) -> List[RuleIssue]:
    issues = []
    for tok in doc[:-1]:
        low = tok.lower_
        if low not in ("a", "an") or tok.pos_ != "DET":
            continue
        nxt = doc[tok.i + 1]
        if not nxt.is_alpha and not nxt.text[:1].isdigit():
            continue
        want = "an" if needs_an(nxt.text) else "a"
        if want != low:
            issues.append(RuleIssue(
                DET, tok.i, tok.i + 1, match_case(tok.text, want),
                f"Use '{want}' before '{nxt.text}' because it begins with a {'vowel' if want == 'an' else 'consonant'} sound.",
                "DET-A-AN", 0.95))
    return issues


def rule_noun_number(doc) -> List[RuleIssue]:
    issues = []
    for tok in doc:
        if tok.lower_ in UNCOUNTABLE_PLURALS:
            sing = match_case(tok.text, UNCOUNTABLE_PLURALS[tok.lower_])
            issues.append(RuleIssue(NUM, tok.i, tok.i + 1, sing,
                                    f"'{sing}' is an uncountable noun and has no plural form.", "NUM-UNCOUNT", 0.95))
            continue
        if tok.pos_ != "NOUN":
            continue
        mods = [c for c in tok.children if c.dep_ in ("det", "nummod", "amod", "quantmod") and c.i < tok.i]
        mod_words = {m.lower_ for m in mods}
        # "one of the + singular"
        one_of = False
        for k in range(tok.i - 1, max(tok.i - 5, 0), -1):     # "one of the (best) movie"
            if doc[k].lower_ == "of":
                one_of = k >= 1 and doc[k - 1].lower_ in ("one", "each", "some", "many", "most", "all", "none") \
                    and all(t.pos_ in ("DET", "ADJ", "PRON", "ADV") for t in doc[k + 1:tok.i])
                break
            if doc[k].pos_ not in ("DET", "ADJ", "PRON", "ADV"):
                break
        if tok.tag_ == "NN" and ((mod_words & PLUR_DETS) or one_of or any(m.like_num and m.lower_ not in ("one", "1") for m in mods if m.dep_ == "nummod")):
            plural = _inflect(_lemma(tok), "NNS")
            if plural and plural.lower() != tok.lower_ and tok.lemma_.lower() not in {"information", "advice", "equipment", "furniture", "research", "news", "software", "luggage", "homework", "knowledge", "evidence", "feedback", "staff", "data"}:
                trig = next(iter(mod_words & PLUR_DETS), None) or ("one of the" if one_of else [m.text for m in mods if m.like_num][0])
                issues.append(RuleIssue(
                    NUM, tok.i, tok.i + 1, match_case(tok.text, plural),
                    f"'{trig}' requires a plural noun, so '{tok.text}' should be '{plural}'.",
                    "NUM-PLURAL", 0.85))
        elif tok.tag_ == "NNS" and (mod_words & {"a", "an", "one", "each", "every", "another", "this", "that"}):
            sing = _inflect(_lemma(tok), "NN")
            if sing and sing.lower() != tok.lower_:
                trig = next(iter(mod_words & {"a", "an", "one", "each", "every", "another", "this", "that"}))
                issues.append(RuleIssue(
                    NUM, tok.i, tok.i + 1, match_case(tok.text, sing),
                    f"'{trig}' must be followed by a singular noun, so '{tok.text}' should be '{sing}'.",
                    "NUM-SINGULAR", 0.85))
    return issues


def rule_prepositions(doc) -> List[RuleIssue]:
    issues = []
    for tok in doc:
        if tok.dep_ != "prep" and not (tok.pos_ == "ADP" and tok.dep_ in ("prep", "dative", "agent")):
            continue
        head = tok.head
        lemma = _lemma(head)
        pos = "VERB" if head.pos_ in ("VERB", "AUX") else head.pos_
        key = (head.lower_, pos) if (head.lower_, pos) in PREP_COLLOCATIONS else (lemma, pos)
        if key not in PREP_COLLOCATIONS:
            continue
        # only consider the preposition directly after the head (or after its object for verbs)
        if tok.i != head.i + 1:
            continue
        wanted = PREP_COLLOCATIONS[key]
        if key in WRONG_ONLY:
            if tok.lower_ in WRONG_ONLY[key]:
                issues.append(RuleIssue(PREP, tok.i, tok.i + 1, "at",
                                        f"'{head.text}' is used with 'at' or 'in', not '{tok.text}'.", "PREP-ARRIVE", 0.8))
            continue
        if wanted is None or tok.lower_ == wanted:
            continue
        if wanted == "":
            issues.append(RuleIssue(
                PREP, tok.i, tok.i + 1, "",
                f"'{head.text}' is a transitive verb and takes a direct object; the preposition '{tok.text}' is unnecessary.",
                "PREP-UNNEEDED", 0.9))
        else:
            issues.append(RuleIssue(
                PREP, tok.i, tok.i + 1, wanted,
                f"The correct collocation is '{lemma if pos == 'VERB' else head.text} {wanted}', not '{head.text} {tok.text}'.",
                "PREP-COLLOC", 0.9))
    return issues


def rule_pronouns(doc) -> List[RuleIssue]:
    issues = []
    subj = None
    for tok in doc:
        low = tok.lower_
        # object pronoun used as subject: "Me and him went", "Him is"
        if tok.dep_ in ("nsubj", "nsubjpass", "conj") and low in OBJ_TO_SUBJ:
            is_subj = tok.dep_ in ("nsubj", "nsubjpass") or (tok.dep_ == "conj" and tok.head.dep_ in ("nsubj", "nsubjpass"))
            v = tok.head if tok.dep_ != "conj" else tok.head.head
            finite = v.tag_ in ("VBZ", "VBP", "VBD", "MD") or any(
                c.dep_ in ("aux", "auxpass") and c.tag_ in ("VBZ", "VBP", "VBD", "MD") for c in v.children)
            if low in ("us", "them", "me", "him", "her") and not finite:
                is_subj = False                      # "help us to improve", "for us to understand"
            if is_subj:
                want = OBJ_TO_SUBJ[low]
                issues.append(RuleIssue(PRON, tok.i, tok.i + 1, match_case(tok.text, want) if want != "i" else "I",
                                        f"'{tok.text}' is an object pronoun; the subject form '{'I' if want == 'i' else want}' is required here.",
                                        "PRON-CASE-SUBJ", 0.85))
        # subject pronoun after a preposition / as object: "between you and I", "to he"
        if low in SUBJ_TO_OBJ and low != "i" and tok.dep_ in ("pobj", "dobj"):
            want = SUBJ_TO_OBJ[low]
            issues.append(RuleIssue(PRON, tok.i, tok.i + 1, want,
                                    f"'{tok.text}' is a subject pronoun; after a verb or preposition the object form '{want}' is required.",
                                    "PRON-CASE-OBJ", 0.85))
        if low in ("i", "i.") and (tok.dep_ in ("pobj", "dobj") or (tok.dep_ == "conj" and tok.head.dep_ in ("pobj", "dobj", "dative"))):
            issues.append(RuleIssue(PRON, tok.i, tok.i + 1, "me" + tok.text[1:],
                                    "After a verb or preposition, use the object pronoun 'me' instead of 'I'.", "PRON-CASE-I", 0.8))
        if tok.dep_ in ("nsubj",) and subj is None:
            subj = tok
    # reflexive agreement with the clause subject: "She hurt himself"
    for tok in doc:
        if tok.lower_ in REFLEXIVE.values() and tok.dep_ in ("dobj", "pobj", "npadvmod", "appos"):
            verb = tok.head if tok.dep_ == "dobj" else tok.head.head
            subjects = [c for c in verb.children if c.dep_ == "nsubj"]
            if not subjects:
                continue
            s = subjects[0]
            want = REFLEXIVE.get(s.lower_)
            if want is None:
                num = subject_number(s)
                if num == "plur":
                    want = "themselves"
                elif num == "sing" and s.pos_ in ("NOUN", "PROPN"):
                    continue  # gender unknown -> do not guess
            if want and want != tok.lower_:
                issues.append(RuleIssue(PRON, tok.i, tok.i + 1, want,
                                        f"The reflexive pronoun must agree with the subject '{s.text}': use '{want}'.",
                                        "PRON-REFLEX", 0.85))
    # possessive determiner after plural subject referring back: "The students submitted his reports"
    for tok in doc:
        if tok.lower_ in ("his", "her", "its") and tok.dep_ == "poss":
            verb = tok.head.head
            subjects = [c for c in verb.children if c.dep_ == "nsubj"]
            if subjects and subjects[0].tag_ == "NNS" and not any(c.dep_ == "conj" for c in subjects[0].children):
                issues.append(RuleIssue(PRON, tok.i, tok.i + 1, "their",
                                        f"The possessive should agree with the plural antecedent '{subjects[0].text}': use 'their'.",
                                        "PRON-POSS", 0.7))
    return issues


def rule_word_order(doc) -> List[RuleIssue]:
    issues = []
    toks = list(doc)
    # 1) frequency adverb AFTER a lexical verb: "I go always to school" -> "I always go to school"
    for tok in toks[1:]:
        prev = doc[tok.i - 1]
        if tok.lower_ in FREQ_ADVERBS and prev.pos_ == "VERB" and prev.lemma_ != "be" and prev.tag_ in ("VBZ", "VBP", "VBD") \
                and not any(c.dep_ == "aux" for c in prev.children):
            repl = f"{match_case(prev.text, tok.lower_)} {prev.text.lower() if prev.i == 0 else prev.text}"
            issues.append(RuleIssue(WO, prev.i, tok.i + 1, repl,
                                    f"Adverbs of frequency such as '{tok.text}' go before the main verb ('{tok.lower_} {prev.text}').",
                                    "WO-FREQADV", 0.85))
    # 2) "very much" between verb and object: "I like very much football"
    for tok in toks[:-2]:
        if tok.lower_ == "very" and doc[tok.i + 1].lower_ == "much" and tok.i > 0 and doc[tok.i - 1].pos_ == "VERB":
            obj_start = tok.i + 2
            obj_end = obj_start
            while obj_end < len(doc) and not doc[obj_end].is_punct:
                obj_end += 1
            if obj_end > obj_start:
                obj = doc[obj_start:obj_end].text
                issues.append(RuleIssue(WO, tok.i, obj_end, f"{obj} very much",
                                        "'Very much' is placed after the object, not between the verb and its object.",
                                        "WO-VERYMUCH", 0.85))
    # 3) embedded question with inversion: "I don't know where is the station"
    for tok in toks[:-2]:
        if tok.lower_ in WH_WORDS and tok.i > 0:
            head_verbs = [t for t in doc[:tok.i] if t.lemma_.lower() in EMBED_VERBS]
            nxt = doc[tok.i + 1]
            if head_verbs and nxt.lower_ in ("is", "are", "was", "were") and tok.i + 2 < len(doc):
                end = tok.i + 2
                while end < len(doc) and not doc[end].is_punct:
                    end += 1
                np = doc[tok.i + 2:end].text
                if np and not doc[-1].text == "?":
                    issues.append(RuleIssue(WO, tok.i + 1, end, f"{np} {nxt.text}",
                                            "In an embedded (indirect) question the subject comes before the verb: no subject-verb inversion.",
                                            "WO-EMBEDQ", 0.85))
    return issues


ALL_RULES = [rule_subject_verb, rule_tense, rule_articles, rule_noun_number,
             rule_prepositions, rule_pronouns, rule_word_order]


def detect(doc) -> List[RuleIssue]:
    """Run every rule on a parsed sentence and return non-overlapping issues."""
    issues: List[RuleIssue] = []
    for rule in ALL_RULES:
        try:
            issues.extend(rule(doc))
        except Exception:   # a rule must never crash the service
            continue
    # resolve overlaps: keep the highest-confidence issue per token span
    issues.sort(key=lambda r: (-r.confidence, r.start))
    kept, used = [], set()
    for iss in issues:
        span = set(range(iss.start, max(iss.end, iss.start + 1)))
        if span & used:
            continue
        kept.append(iss)
        used |= span
    kept.sort(key=lambda r: r.start)
    return kept


def apply_issues(doc, issues: List[RuleIssue]) -> str:
    """Apply rule replacements to a Doc and return the corrected sentence text."""
    out, i = [], 0
    by_start = {iss.start: iss for iss in issues}
    while i < len(doc):
        if i in by_start:
            iss = by_start[i]
            if iss.replacement:
                out.append(iss.replacement + (doc[iss.end - 1].whitespace_ if iss.end > iss.start else " "))
            i = max(iss.end, i + 1) if iss.end > iss.start else i
            if iss.end == iss.start:      # pure insertion
                out.append(doc[i].text_with_ws)
                i += 1
            continue
        out.append(doc[i].text_with_ws)
        i += 1
    text = "".join(out)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text[:1].upper() + text[1:] if text else text
