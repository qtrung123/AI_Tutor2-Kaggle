"""Factual checks of one generated flashcard against the text the model read (no LLM call).

Every check is deliberately narrow: it rejects a card only when the text itself shows the problem (a fact
the text denies or reverses, a number or formula it does not contain, an answer cut off in the middle), so
a paraphrase the text neither confirms nor refutes is left alone. Used by backend/flashcard_service.py.
"""

import re
import unicodedata

# Generic number / formula comparison shared with the Quiz validator (read-only use).
from backend.quiz_units import _LACK_WORDS, _NEGATION, _OPPOSITE_WORDS, _numbers_stated, _symbols, squash

_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+|\s*[○●•▪◦■□◆◇▶►➢✓✔]\s*|\n\s*\n")
_CLAUSE_END = re.compile(
    r"[,:]\s|\s[-–—]\s|\b(?:but|however|although|because|since|so|while|whereas|and|or|if|when|unless|"
    r"nhưng|vì|và|hoặc|nếu|khi|trong khi)\b", re.IGNORECASE)


def sentences(text: str) -> list[str]:
    """Sentences / bullets of extracted text, with its line wraps joined."""
    return [" ".join(part.split()) for part in _SENTENCE_END.split(str(text or "")) if part and part.strip()]


def _normal(text: str) -> str:
    return re.sub(r"[−–—]", "-", unicodedata.normalize("NFKC", str(text or "")).casefold())


# ---- Completeness and clarity ----------------------------------------------------------------------

_CUT_OFF = re.compile(r"\s.*(?:[:,;(\[{]|\.\.\.|…)$|\s.*\s(?:and|or|the|an|because|và|hoặc|của)$")
_BARE_VERDICT = re.compile(r"(?:yes|no|true|false|có|không|đúng|sai)\W*", re.IGNORECASE)
_VERDICT_QUESTION = re.compile(
    r"\s*(?:is|are|was|were|do|does|did|can|could|will|would|should|has|have|must)\b|.*\bkhông\W*$", re.IGNORECASE)
_NO_ANSWER = re.compile(
    r"\b(?:text|document|passage|excerpt|material|lecture)s?\s+(?:does|do|did)(?:\s+not|n['’]t)\s+(?:\w+\s+){0,2}"
    r"(?:specify|state|mention|say|explain|define|provide)\b"
    r"|\bnot\s+(?:\w+\s+)?(?:specified|mentioned|stated|provided|explained|defined)\s+in\s+(?:the|this)\s+"
    r"(?:text|document|passage|excerpt|material|lecture)\b"
    r"|\b(?:tài liệu|văn bản)\s+không\s+(?:nêu|đề cập|nói|giải thích|cung cấp)", re.IGNORECASE)
_POINTS_ELSEWHERE = re.compile(
    r"^(?:see|refer to)\b.*\b(?:above|below|figure|table|slide|page|section|example)\b"
    r"|\b(?:figure|table|slide|example|diagram|list)\s+(?:above|below)\b|\b(?:shown|listed|described)\s+(?:above|below)\b"
    r"|\bthe\s+(?:above|below)\s+(?:figure|table|slide|example|diagram|list)\b", re.IGNORECASE)


def is_incomplete(front: str, back: str) -> bool:
    """An answer that is cut off, only a bare yes/no, a refusal, or a pointer to something not on the card."""
    if _CUT_OFF.search(back.strip()):
        return True
    if sum(back.count(char) for char in "([{") > sum(back.count(char) for char in ")]}"):
        return True
    if _BARE_VERDICT.fullmatch(back.strip()) and _VERDICT_QUESTION.match(front):
        return True
    return bool(_NO_ANSWER.search(back) or _POINTS_ELSEWHERE.search(back))


# Question words two wordings of one question may differ in: "What is a mutex?" / "Explain the purpose of a mutex."
REWORDING = frozenset("define explain describe purpose role goal meaning mean definition used use".split())
# Words of a question that name no subject.
_NO_SUBJECT = frozenset(
    "define explain describe give briefly main primary purpose role goal meaning mean means definition "
    "used use uses work works happen happens many much long often difference advantage advantages disadvantage "
    "disadvantages benefit benefits important what which who whom how why when where is are was were do does did can could "
    "should would will the a an of to in on for with by from and or if after before during".split())
# Lowercase on purpose: "IT" is a subject.
_ANAPHOR = re.compile(
    r"\b(?:(?:this|these)\s+(?:\w+\s+)?(?:algorithm|method|approach|technique|process|function|program|formula|equation|property|concept|"
    r"term|structure|operation|system|protocol|model|step|statement|problem|snippet)s?|(?:this|that|these|those)\s+(?:mean|do|work)|"
    r"it|its|they|them|their)\b")
_EXPLETIVE_IT = re.compile(r"\s.*\b(?:to|that|for|when|if|whether)\s+\w")
_VIETNAMESE_ANAPHOR = re.compile(
    r"\b(?:thuật toán|phương pháp|hàm|ví dụ|hình|bảng|khái niệm|cấu trúc|đoạn mã|đoạn văn|tài liệu|giao thức|công thức|chương trình)"
    r"\s+(?:này|đó)\b", re.IGNORECASE)


def lacks_subject(front: str) -> bool:
    """"How does it work?", "Why is this algorithm faster?": the question points at something before it has
    named any subject. "Why is it important to balance a tree?" and "How does a heap keep its order?" are fine."""
    match = _ANAPHOR.search(front)
    if match and match.group() == "it" and _EXPLETIVE_IT.match(front, match.end()):
        match = None
    match = match or _VIETNAMESE_ANAPHOR.search(front)
    if not match:
        return False
    before = front[:match.start()]
    if _VIETNAMESE_ANAPHOR.match(front, match.start()):
        return not before.strip()
    return all(word.casefold() in _NO_SUBJECT for word in re.findall(r"\w+", before))


# ---- Numbers and formulas --------------------------------------------------------------------------

_NUMBER_CLAIM = re.compile(
    r"(?:(?<!\w)\w+\^)?\d+(?:[.,]\d+)*(?:\s*(?:%|percent\b|phần trăm|thousand\b|million\b|billion\b|nghìn\b|ngàn\b|triệu\b|tỷ\b))?",
    re.IGNORECASE)


def unsupported_number(card: str, text: str) -> bool:
    """A number the text does not contain as a whole number ("80" is not in "8080") in any notation."""
    return any(not _numbers_stated(claim, text) for claim in set(_NUMBER_CLAIM.findall(card)))


_COMPLEXITY_WORDS = {"1": "constant", "n": "linear", "logn": "logarithmic", "n2": "quadratic"}


def _complexities(text: str) -> list[str]:
    """The argument of every O(...), Θ(...), Ω(...): letters, digits and + - / only ("n^2" is "n2")."""
    found = []
    for match in re.finditer(r"(?<!\w)[oοθω]\s*\(", text):
        depth, end = 1, match.end()
        while end < len(text) and depth:
            depth += {"(": 1, ")": -1}.get(text[end], 0)
            end += 1
        if not depth:
            inner = re.sub(r"log_?2(?!\d)", "log", re.sub(r"[^\w+/-]", "", text[match.end():end - 1]))
            if inner:
                found.append(inner)
    return found


def _states_complexity(inner: str, text: str) -> bool:
    if inner in _complexities(text):
        return True
    word = _COMPLEXITY_WORDS.get(inner)
    if word and re.search(rf"\b{word}\b", text):
        return True
    # Written without the O: "n log n comparisons" (but "log n" is not found inside "n log n").
    spaced = r"[\s^*·×()]*".join(map(re.escape, inner))
    return len(inner) >= 2 and re.search(rf"(?<!\w)(?<!\b\w\s){spaced}(?!\w)", text) is not None


_EQUATION = re.compile(r"(?:[a-z]\w{0,3}|\d+(?:\.\d+)?)(?:\s*[-+/*^=·×|]\s*(?:[a-z]\w{0,3}|\d+(?:\.\d+)?)(?!\w))+")


def _altered_equation(card: str, text: str) -> bool:
    """An equation whose symbols are in the text in the same order but joined by other operators
    ("E = m + v" for "E = m * v"). A formula the text writes another way is not judged."""
    def bare(value: str) -> str:
        return re.sub(r"[()\[\]]", "", value)

    card, text = bare(card), bare(text)
    for match in _EQUATION.finditer(card):
        if "=" not in match.group() or re.search(r"\w$", card[:match.start()]):
            continue
        pieces = re.findall(r"[a-z0-9.]+|[-+/=|]", re.sub(r"\s+", "", match.group()))
        operands = [char for piece in pieces if piece not in "-+/=|" for char in piece]
        wanted = re.sub(r"[\s*^·×]+", "", match.group())
        source = r"(?<!\w)" + r"\s*([-+/*^=·×|]?)\s*".join(map(re.escape, operands)) + r"(?!\w)"
        written = [re.sub(r"[\s*^·×]+", "", found.group()) for found in re.finditer(source, text)]
        wanted_count = sum(piece in "-+/=|" for piece in pieces)
        # Extraction that lost the operators proves nothing: compare only with equally complete formulas.
        complete = [item for item in written if sum(char in "-+/=|" for char in item) or not wanted_count]
        if complete and wanted not in complete and all("=" in item for item in complete):
            return True
    return False


def unsupported_formula(card: str, text: str) -> bool:
    card, text = _normal(card), _normal(text)
    return any(not _states_complexity(inner, text) for inner in _complexities(card)) or _altered_equation(card, text)


_CASES = re.compile(
    r"\b(?:worst|best|average|amorti[sz]ed|expected|typical\w*|usually|trung bình|xấu nhất|tệ nhất|tốt nhất|khấu hao)\b", re.IGNORECASE)


def drops_the_case(front: str, back: str, text: str, stems) -> bool:
    """"A single append costs O(n)" where the text says so only for the worst case."""
    card = f"{front} {back}"
    if _CASES.search(card):
        return False
    words = stems(card)
    for inner in _complexities(_normal(back)):
        about = [item for item in sentences(text) if inner in _complexities(_normal(item)) and len(words & (stems(item) - {"o", "log", "n"})) >= 2]
        if about and all(_CASES.search(item) for item in about):
            return True
    return False


# ---- Facts the text denies or reverses -------------------------------------------------------------

_LEAST, _MOST = r"(?:at least|no less than|no fewer than|ít nhất)", r"(?:at most|no more than|up to|nhiều nhất|tối đa)"


def _reversed_bound(card: str, text: str) -> bool:
    """"at most 4" where the text only says "at least 4" (or the other way round)."""
    for own, other in ((_LEAST, _MOST), (_MOST, _LEAST)):
        for number in re.findall(rf"\b{own}\s+(\d+(?:[.,]\d+)*)", card, re.IGNORECASE):
            def says(bound):
                return re.search(rf"\b{bound}\s+{re.escape(number)}(?![.,]?\d)", text, re.IGNORECASE)
            if says(other) and not says(own):
                return True
    return False


_OPPOSITES = _OPPOSITE_WORDS + (
    ("increase", "reduce"), ("increases", "reduces"), ("maximize", "minimize"), ("maximizes", "minimizes"),
    ("maximise", "minimise"), ("maximises", "minimises"), ("improves", "worsens"), ("improve", "worsen"),
)
# A question about the other direction ("a smaller quantum") rightly has the opposite answer.
_DIRECTIONS = " ".join(word for pair in _OPPOSITES for word in pair) + " increasing decreasing reducing small large fewer shorter longer without"
_NEGATION_TOKENS = frozenset({"not", "never", "canno", "don", "doesn", "isn", "aren", "won", "can", "không", "longe"})


def contradicts(front: str, back: str, text: str, stems) -> bool:
    """The text says the opposite: it denies what the answer states, states what the answer denies, or has the
    opposite word ("increases" / "decreases") or bound. Judged only when one sentence holds the answer's words
    and no other sentence supports the card as written."""
    if _reversed_bound(f"{front} {back}", text):
        return True
    lines = [(line, stems(line)) for line in sentences(text)]
    answer, asked = stems(back), stems(front)

    if not _LACK_WORDS.search(f"{front} {back}"):
        for line, _words in lines:
            for clause in _CLAUSE_END.split(line):
                negation = _NEGATION.search(clause)
                if not negation:
                    continue
                following = re.findall(r"\w+", clause[negation.end():])
                first = next((stems(word) for word in following if stems(word)), set())
                denied = stems(clause[negation.end():]) & answer
                if (first and first <= answer and len(denied) >= 2 and answer <= stems(clause) | asked
                        and not any(denied <= stems(part) and not _NEGATION.search(part)
                                    for other, _w in lines for part in _CLAUSE_END.split(other))):
                    return True
    elif _NEGATION.search(back) and not _LACK_WORDS.search(front):
        stated = answer - _NEGATION_TOKENS
        if (len(stated) >= 3
                and any(stated <= stems(part) and not _LACK_WORDS.search(part) for line, _w in lines for part in _CLAUSE_END.split(line))
                and not any(_LACK_WORDS.search(line) and len(stated & words) * 2 > len(stated) for line, words in lines)):
            return True

    turned = asked & stems(_DIRECTIONS)
    for pair in _OPPOSITES:
        for used, opposite in (pair, pair[::-1]):
            own, other = stems(used), stems(opposite)
            if not re.search(rf"(?<![\w-]){re.escape(used)}(?![\w-])", back, re.IGNORECASE) or other & answer or not own <= answer or own & other:
                continue
            rest = answer - own
            if (len(rest) >= 2
                    and any(turned <= words and not own & words
                            and any(rest | other <= stems(part) and not _LACK_WORDS.search(part) for part in (line, *_CLAUSE_END.split(line)))
                            for line, words in lines)
                    and not any(own <= words and len(rest & words) * 2 >= len(rest) for _line, words in lines)):
                return True
    return False


# ---- Grounding helpers and card identity -----------------------------------------------------------

def spells_out(word: str, squashed_text: str) -> bool:
    """A word stem inside text whose spaces the PDF extraction lost ("tightlycoupledtotheirenvironment")."""
    key = squash(word)
    return len(key) >= 5 and key in squashed_text


def names_nothing_in(back: str, text_stems: set[str], squashed_text: str, stems) -> bool:
    """A term or acronym answer ("SCTP") none of whose words is in the text (numbers are judged on their own)."""
    words = {word for word in stems(back) if not word[0].isdigit()}
    return bool(words) and not _BARE_VERDICT.fullmatch(back.strip()) and not any(
        word in text_stems or (len(squash(word)) >= 4 and squash(word) in squashed_text) for word in words)


def same_symbols(first: str, second: str) -> bool:
    """False for two texts that differ only in what a bag of words cannot see: C / C++ / C#, x + 1 / x - 1, 2^n / n^2."""
    def marks(text):
        return sorted(re.findall(r"(?<!\w)\w(?:\+\+|#)", text.casefold()))
    return marks(first) == marks(second) and _symbols(first) == _symbols(second)


_DIRECTION = re.compile(r"\b(?:to|from|into|before|after|than|over|sang|thành|từ|trước|sau|hơn)\b", re.IGNORECASE)


def opposite_direction(first: str, second: str, tokens) -> bool:
    """"text to binary" / "binary to text": the same words, another question."""
    def order(text):
        return [token for word in re.findall(r"\w+", text) for token in tokens(word)]
    return bool(_DIRECTION.search(first) and _DIRECTION.search(second)) and order(first) != order(second)
