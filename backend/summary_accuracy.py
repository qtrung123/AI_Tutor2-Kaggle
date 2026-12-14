"""Factual checks of generated study notes against the document's own text (no LLM call).

The document is indexed once (SourceIndex); every sentence, bullet, table row and takeaway is then compared
only with the few source sentences that share its words. A statement is removed only on strong evidence:

- the text denies it, states what it denies, or has the opposite direction ("increases" / "decreases");
- the text gives another number or bound for the same fact, or a number / complexity / formula it uses is
  nowhere in the document in any notation.

Different wording is never a reason: whatever the text neither confirms nor refutes is kept. Only a whole
section that shares none of its words with the document is left out. A cost the text states for one case only
gets that case back ("O(n)" -> "O(n) (worst case)") instead of being removed.
"""
import re
from collections import Counter
from decimal import Decimal

# Generic, read-only comparison helpers shared with the Quiz and Flashcards validators.
from backend.flashcard_accuracy import _CASES, _NUMBER_CLAIM, _complexities, _normal, _states_complexity, sentences
from backend.quiz_units import _LACK_WORDS, _NEGATION, _number_values, _numbers_stated, squash

_WORD = re.compile(r"\w+")
_STOPWORDS = frozenset(
    "a an the of to in on at by for from with and or as is are was were be been being it its this that these those "
    "what which who whom how why when where does do did has have had will would shall should must than then there their "
    "they them into also".split())
_CLAUSE_END = re.compile(
    r"[,:;()]\s*|\s[-–—]\s|\b(?:but|however|although|though|because|since|so|while|whereas|and|or|if|when|unless|until)\b", re.IGNORECASE)
_CONDITION = re.compile(r"\b(?:if|when|whenever|unless|until|once|where|that|which|who|whose|in case|suppose|assume)\b", re.IGNORECASE)
_UNCERTAIN = re.compile(r"\b(?:may|might|could|sometimes|often|usually|typically|generally)\b", re.IGNORECASE)
_NEGATION_WORDS = frozenset({"not", "never", "cannot", "can", "no", "longer", "don", "doesn", "isn", "aren", "won", "t"})
# Only directions: "client" / "server" or "sends" / "receives" are two sides of one fact, not a contradiction.
_DIRECTIONS = (
    ("increase", "decrease"), ("increase", "reduce"), ("maximize", "minimize"), ("improve", "worsen"), ("improve", "degrade"),
    ("higher", "lower"), ("faster", "slower"), ("larger", "smaller"), ("more", "less"), ("more", "fewer"),
)
_AT_LEAST, _AT_MOST = r"(?:at least|no less than|no fewer than)", r"(?:at most|no more than|up to)"
_CASE_NAMES = {"worst": "worst case", "best": "best case", "average": "average case", "amortized": "amortized",
               "amortised": "amortized", "expected": "expected"}
# "e.g. x" and "vs. y" do not end a sentence; a new one starts with a capital, a digit or an opening quote/bracket.
_STATEMENT_END = re.compile(r"(?<=[.!?])(?<!e\.g\.)(?<!i\.e\.)(?<!vs\.)(?<!etc\.)(?<!cf\.)\s+(?=[A-Z0-9\"“(\[])")
# A sentence that only continues the previous one; without it, it would point at the wrong subject.
_CONTINUES = re.compile(
    r"(?:It|They|This|These|That|Those|Such|Therefore|Thus|Hence|So|Consequently|As a result|Because of this|For this reason)\b")
_STEP_NUMBER = re.compile(r"^\s*\d{1,2}[.)]\s+")
_COMPARED_WORD = re.compile(r"[^\W\d_]{4,}")
_NUMBER_LIST_COMMA = re.compile(r"(?<=\d),(?=\d{1,2}(?!\d)|\d{4})")
SMALL_NUMBER = 12            # counts and steps up to this are often the writer's own ("3 advantages")
MIN_UNRELATED_WORDS = 8      # a section with fewer meaningful words is not judged by its words
MIN_DOCUMENT_SUPPORT = 0.5   # notes sharing fewer words overall: another language or unreadable text, not judged by words


def stem(word: str) -> str:
    """A light suffix stripper: reduces/reducing, process/processes, guarantee/guaranteed, maximise/maximize."""
    for _round in range(2):
        shorter = re.sub(r"(?:ing|ed|es|e|s|y)$", "", word)
        if len(shorter) < 3 or shorter == word:
            break
        word = shorter
    word = word.rstrip("s") if len(word) > 4 else word
    return word[:-1] + "z" if word.endswith(("imis", "timis")) else word


def stems(text: str) -> list[str]:
    """Meaningful words in order. Quantifiers ("all", "only", "some") are meaningful: "not all" is not "none"."""
    return [stem(word) for word in _WORD.findall(_normal(text)) if word not in _STOPWORDS]


_DIRECTION_STEMS = frozenset(stem(word) for pair in _DIRECTIONS for word in pair)


def split_statements(text: str) -> list[str]:
    return [part for part in _STATEMENT_END.split(text) if part.strip()]


def _lg(text: str) -> str:
    return re.sub(r"\blg\b", "log", text)


def _complexity_key(inner: str) -> tuple:
    """Terms and factors in any order ("V+E" / "E+V", "mn" / "nm"); anything with a digit or log as written."""
    return tuple(sorted(term if re.search(r"\d|log", term) else "".join(sorted(term)) for term in inner.split("+")))


def _gives_number(claim: str, text: str) -> bool:
    """The number in any notation, also "1000" for an extracted "1 000" and 20 in the list "20,21"."""
    if _numbers_stated(claim, text) or _numbers_stated(claim, _NUMBER_LIST_COMMA.sub(", ", text)):
        return True
    digits = re.sub(r"\D", "", claim)
    return len(digits) >= 4 and re.search(r"(?<!\d)" + r"[\s,.]?".join(digits) + r"(?!\d)", text) is not None


class SourceIndex:
    """The document's sentences, findable by their words, and what it contains (numbers, complexities, words)."""

    def __init__(self, text: str):
        self.text = text
        self.normal = _normal(text)
        self.lines = [(line, frozenset(stems(line))) for line in sentences(text)]
        self.by_stem: dict[str, list[int]] = {}
        for number, (_line, words) in enumerate(self.lines):
            for word in words:
                self.by_stem.setdefault(word, []).append(number)
        self.squashed = squash(text)
        self.complexities = {_complexity_key(inner) for inner in _complexities(_lg(self.normal))}
        self._values: set[Decimal] | None = None
        self._numbers: dict[str, bool] = {}
        self._words: dict[str, bool] = {}

    def related(self, words: set[str], least: int = 2) -> list[tuple[str, frozenset[str]]]:
        """Source sentences sharing at least `least` of these words, in document order."""
        counts = Counter(number for word in words for number in self.by_stem.get(word, ()))
        return [self.lines[number] for number, shared in sorted(counts.items()) if shared >= least]

    def has_word(self, word: str) -> bool:
        """The word or an inflection of it, also inside text whose spaces the extraction lost."""
        key = stem(word.casefold())
        if key not in self._words:
            self._words[key] = key in self.by_stem or (len(key) >= 4 and squash(key) in self.squashed)
        return self._words[key]

    def has_number(self, claim: str) -> bool:
        if claim not in self._numbers:
            self._numbers[claim] = _gives_number(claim, self.text) or self._has_rounded(claim)
        return self._numbers[claim]

    def _has_rounded(self, claim: str) -> bool:
        """"3.14" for 3.14159."""
        decimals = re.search(r"\d\.(\d+)", claim)
        if not decimals:
            return False
        if self._values is None:
            self._values = set().union(*_number_values(self.text))
        places = Decimal(1).scaleb(-len(decimals.group(1)))
        wanted = set().union(*_number_values(claim))
        return any(abs(value) < 10**12 and value.quantize(places) in wanted for value in self._values)


# ---- One statement -------------------------------------------------------------------------------------

def _about(subject: set[str], line: str, line_words: frozenset[str]) -> bool:
    """Is this source sentence about the subject, by name or as "It ..." / "This ..."?"""
    return subject <= line_words or _CONTINUES.match(line) is not None


def _denied(statement: str, answer: list[str], heading: set[str], index: SourceIndex) -> bool:
    """"UDP guarantees delivery" where the text says "UDP does not guarantee delivery of packets". A bullet
    without its own subject ("Guarantees delivery") is compared only with sentences about its heading."""
    words = set(answer)
    if len(words) < 2 or _LACK_WORDS.search(statement) or _UNCERTAIN.search(statement):
        return False
    related = index.related(words)
    for line, _line_words in related:
        for clause in _CLAUSE_END.split(line):
            negation = _NEGATION.search(clause)
            if not negation or _UNCERTAIN.search(clause) or _CONDITION.search(line[:line.find(clause) + negation.start()]):
                continue
            before, after = set(stems(clause[:negation.start()])), stems(clause[negation.end():])
            denied = words & set(after)
            if not after or after[0] not in words or len(denied) < 2 or not words <= before | set(after):
                continue
            subject = words & before
            if not subject and not (heading and heading <= before):
                continue
            # Another sentence about the same subject states it: the text itself draws a distinction.
            if not any(denied <= other_words and _about(subject or heading, other, other_words) and not _LACK_WORDS.search(other)
                       for other, other_words in related):
                return True
    return False


def _denies_a_fact(statement: str, answer: list[str], index: SourceIndex) -> bool:
    """"TCP does not guarantee reliable delivery" where the text says it does."""
    if not _NEGATION.search(statement) or _UNCERTAIN.search(statement) or _CONDITION.search(statement):
        return False
    stated = set(answer) - _NEGATION_WORDS
    related = index.related(stated) if len(stated) >= 3 else []
    subject = {answer[0]} & stated
    if any(_LACK_WORDS.search(line) and len(stated & words) * 2 > len(stated) and _about(subject, line, words) for line, words in related):
        return False
    return any(stated <= set(stems(clause)) and not _UNCERTAIN.search(clause)
               and not _CONDITION.search(line[:line.find(clause) + len(clause)])
               for line, words in related if stated <= words and not _LACK_WORDS.search(line) for clause in _CLAUSE_END.split(line))


def _reversed_direction(statement: str, answer: list[str], heading: set[str], index: SourceIndex) -> bool:
    """"Paging decreases memory utilization" where the text says it increases it."""
    words = set(answer)
    if not words & _DIRECTION_STEMS or _LACK_WORDS.search(statement) or re.search(r"\bthan\b", statement, re.IGNORECASE):
        return False
    turned = heading & _DIRECTION_STEMS   # under "Smaller quantum" the opposite of the text's sentence is right
    for pair in _DIRECTIONS:
        for used, opposite in (pair, pair[::-1]):
            own, other = stem(used), stem(opposite)
            rest = words - {own}
            if own not in words or other in words or len(rest) < 2:
                continue
            related = index.related(rest)
            subject = heading if answer[0] == own else {answer[0]}
            # The text also uses this direction for the same subject and words: not a clear contradiction.
            if any(own in line_words and len(rest & line_words) * 2 >= len(rest) and _about(subject, line, line_words)
                   for line, line_words in related):
                continue
            for line, line_words in related:
                if not rest | {other} | turned <= line_words or re.search(r"\bthan\b", line, re.IGNORECASE):
                    continue
                # "Increases throughput" is about its heading's subject, not about whatever this sentence names.
                if answer[0] == own and not (heading and heading <= line_words):
                    continue
                if any(rest | {other} <= set(stems(clause)) and not _LACK_WORDS.search(clause) and not _UNCERTAIN.search(clause)
                       for clause in _CLAUSE_END.split(line)):
                    return True
    return False


def _reversed_bound(statement: str, words: set[str], index: SourceIndex) -> bool:
    """"at most 4 segments" where the text only says "at least 4 segments"."""
    for own, other in ((_AT_LEAST, _AT_MOST), (_AT_MOST, _AT_LEAST)):
        for number in re.findall(rf"\b{own}\s+(\d+(?:[.,]\d+)*)", statement, re.IGNORECASE):
            def says(bound: str, line: str) -> bool:
                return re.search(rf"\b{bound}\s+{re.escape(number)}(?![.,]?\d)", line, re.IGNORECASE) is not None

            context = words - {number, stem("least"), stem("most"), "up", "no", "more", stem("more"), stem("less"), stem("fewer")}
            related = index.related(context | {number}, 1)
            if (any(says(other, line) and context & line_words for line, line_words in related)
                    and not any(says(own, line) for line, _words in related)):
                return True
    return False


def _number_claims(statement: str) -> list[str]:
    return list(dict.fromkeys(match.group() for match in _NUMBER_CLAIM.finditer(_STEP_NUMBER.sub("", statement))))


def _is_small_count(claim: str) -> bool:
    return claim.strip().isdigit() and int(claim) <= SMALL_NUMBER


def _number_problem(statement: str, answer: list[str], index: SourceIndex) -> str:
    """A number the document never gives, or another number than the sentence stating the same fact."""
    claims = _number_claims(statement)
    missing = [claim for claim in claims if not index.has_number(claim)]
    if any(not _is_small_count(claim) for claim in missing):
        return "unsupported_number"
    facts = {word for word in answer if not any(char.isdigit() for char in word)}
    if len(claims) != 1 or len(facts) < 3:
        return ""
    related = index.related(facts)
    if any(len(facts & words) * 2 >= len(facts) and _gives_number(claims[0], line) for line, words in related):
        return ""
    needed = max(3, (0.75 if missing else 1.0) * len(facts))
    conflict = any(len(facts & words) >= needed and re.search(r"(?<![\w.])\d", line) for line, words in related)
    return "contradicted" if conflict else ""


_OPERAND = r"(?:[a-z]\w{0,3}|\d+(?:\.\d+)?)"
_EQUATION = re.compile(rf"(?<!\w){_OPERAND}(?:\s*[-+/*^=·×|]\s*{_OPERAND}(?!\w))+")


def _altered_equation(statement: str, index: SourceIndex) -> bool:
    """An equation the text gives with the same symbols and as many operators, but other ones. Text that lost
    an operator in the extraction proves nothing."""
    def bare(value: str) -> str:
        return re.sub(r"[()\[\]]", "", value)

    def operators(value: str) -> str:
        return re.sub(r"[^-+/=|]", "", value)

    for match in _EQUATION.finditer(bare(_normal(statement))):
        if "=" not in match.group():
            continue
        symbols = re.findall(r"[a-z0-9.]", match.group())
        source = r"(?<!\w)" + r"\s*[-+/*^=·×|]?\s*".join(map(re.escape, symbols)) + r"(?!\w)"
        written = [operators(found) for found in re.findall(source, bare(index.normal))]
        wanted = operators(match.group())
        if written and wanted not in written and all(len(found) == len(wanted) for found in written):
            return True
    return False


def _has_wrong_formula(statement: str, index: SourceIndex) -> bool:
    if "(" in statement and index.complexities:   # a document without any readable O(...) proves nothing
        for inner in _complexities(_lg(_normal(statement))):
            if _complexity_key(inner) not in index.complexities and not _states_complexity(inner, index.normal):
                return True
    return "=" in statement and _altered_equation(statement, index)


def problem(statement: str, index: SourceIndex, heading: str = "") -> str:
    """Why a statement must not be shown ("" = keep it)."""
    answer, subject = stems(_STEP_NUMBER.sub("", statement)), set(stems(heading))
    if not answer:
        return ""
    if _has_wrong_formula(statement, index):
        return "unsupported_formula"
    found = _number_problem(statement, answer, index)
    if found:
        return found
    if (_denied(statement, answer, subject, index) or _denies_a_fact(statement, answer, index)
            or _reversed_direction(statement, answer, subject, index) or _reversed_bound(statement, set(answer), index)):
        return "contradicted"
    return ""


def missing_case(statement: str, context: str, index: SourceIndex) -> str:
    """The case ("worst case") for which alone the text states this statement's cost, when neither the
    statement nor its context names one; "" otherwise."""
    costs = set(_complexities(_normal(statement))) if "(" in statement else set()
    if len(costs) != 1 or _CASES.search(f"{context} {statement}"):
        return ""
    [cost] = costs
    words = set(stems(statement)) - {"o", "θ", "log", "n"}
    about = [line for line, _line_words in index.related(words) if cost in _complexities(_normal(line))]
    named = [{match.group().casefold() for match in _CASES.finditer(line)} for line in about]
    names = set().union(*named)
    return _CASE_NAMES.get(next(iter(names)), "") if len(names) == 1 and all(named) else ""


# ---- Whole notes ---------------------------------------------------------------------------------------

class NotesChecker:
    """Checks the sections, overview and takeaways of one summary and counts what it did."""

    def __init__(self, text: str):
        self.index = SourceIndex(text)
        self.judge_words = True
        self.counts = {"statements_checked": 0, "statements_removed": 0, "conditions_restored": 0, "sections_removed": 0}
        self.reasons: dict[str, int] = {}

    def judge_language(self, notes_text: str) -> None:
        """Words are evidence only when the notes and the document share them at all."""
        words = {word.casefold() for word in _COMPARED_WORD.findall(notes_text)}
        self.judge_words = bool(words) and sum(map(self.index.has_word, words)) >= MIN_DOCUMENT_SUPPORT * len(words)

    def _is_unrelated(self, heading: str, groups: list) -> bool:
        """A whole section, heading included, that shares no meaningful word with the document."""
        texts = [heading] + [name for name, _blocks in groups]
        for _name, blocks in groups:
            for block in blocks:
                texts += [block["text"]] if block["type"] == "paragraph" else block["items"] if block["type"] == "bullets" \
                    else [cell for row in [block["headers"], *block["rows"]] for cell in row]
        words = {word.casefold() for word in _COMPARED_WORD.findall(" ".join(texts))} - _STOPWORDS
        return self.judge_words and len(words) >= MIN_UNRELATED_WORDS and not any(map(self.index.has_word, words))

    def _removed(self, reason: str) -> None:
        self.counts["statements_removed"] += 1
        self.reasons[reason] = self.reasons.get(reason, 0) + 1

    def text(self, text: str, heading: str = "", context: str = "") -> str:
        """The text without its wrong sentences (and sentences that only continue one); "" when none is left."""
        kept, after_removed = [], False
        for statement in split_statements(text):
            self.counts["statements_checked"] += 1
            reason = ("depends_on_removed" if after_removed and _CONTINUES.match(statement)
                      else problem(statement, self.index, heading))
            after_removed = bool(reason)
            if reason:
                self._removed(reason)
                continue
            case = missing_case(statement, f"{heading} {context} {' '.join(kept)}", self.index)
            if case:
                self.counts["conditions_restored"] += 1
                end = re.search(r"[.!?]*$", statement).start()
                statement = f"{statement[:end]} ({case}){statement[end:]}"
            kept.append(statement)
        remaining = " ".join(kept)
        return "" if _STEP_NUMBER.fullmatch(f"{remaining} ") else remaining

    def _row_is_wrong(self, row: list[str]) -> bool:
        """Table cells are fragments: only their numbers and formulas are checked."""
        self.counts["statements_checked"] += 1
        reason = ""
        if any(not _is_small_count(claim) and not self.index.has_number(claim) for cell in row for claim in _number_claims(cell)):
            reason = "unsupported_number"
        elif any(_has_wrong_formula(cell, self.index) for cell in row):
            reason = "unsupported_formula"
        if reason:
            self._removed(reason)
        return bool(reason)

    def _block(self, block: dict, heading: str, context: str) -> dict | None:
        if block["type"] == "paragraph":
            text = self.text(block["text"], heading, context)
            return {**block, "text": text} if text else None
        if block["type"] == "bullets":
            items = [item for item in (self.text(item, heading, context) for item in block["items"]) if item]
            return {**block, "items": items} if items else None
        rows = [row for row in block["rows"] if not self._row_is_wrong(row)]
        return {**block, "rows": rows} if rows else None

    def sections(self, sections: list[dict]) -> list[dict]:
        """The sections without wrong statements; a block, group or section with nothing left is left out."""
        result = []
        for section in sections:
            groups = []
            for name, blocks in section["groups"]:
                kept, lead = [], ""
                for block in blocks:
                    checked = self._block(block, section["heading"], f"{name} {lead}")
                    if checked:
                        kept.append(checked)
                        lead = checked.get("text", lead)
                if kept:
                    groups.append((name, kept))
            if groups and not self._is_unrelated(section["heading"], groups):
                result.append({**section, "groups": groups})
            else:
                self.counts["sections_removed"] += 1
        return result

    def metrics(self) -> dict:
        return {**self.counts, "removed_reasons": dict(self.reasons)}


# ---- Coverage ------------------------------------------------------------------------------------------

PASSAGE_CHARS = 2000


def uncovered_passages(text: str, notes_text: str) -> tuple[int, int]:
    """(passages of the document whose own vocabulary the notes hardly mention, all judged passages). A passage
    is judged by the words it repeats and few other passages use. A measurement only: it changes nothing."""
    passages = [text[start:start + PASSAGE_CHARS] for start in range(0, len(text), PASSAGE_CHARS)]
    counts = [Counter(stem(word.casefold()) for word in _COMPARED_WORD.findall(passage) if word.casefold() not in _STOPWORDS)
              for passage in passages]
    spread = Counter(word for passage in counts for word in passage)
    noted = {stem(word.casefold()) for word in _COMPARED_WORD.findall(notes_text)}
    judged = uncovered = 0
    for passage in counts:
        own = [word for word, count in passage.most_common() if count >= 2 and spread[word] <= max(1, len(passages) // 4)][:8]
        if len(own) >= 2:
            judged += 1
            uncovered += sum(word in noted for word in own) * 4 < len(own)
    return uncovered, judged
