"""Turning a chapter's words into model inputs and labels, according to the project's marks."""
from .usfm import words_of_chapter

NAMES = ["none", ",", "sentence", "?"]      # sentence-model classes; 1 = comma
QUOTES = "\"“”"


class Marks:
    def __init__(self, cfg):
        m = cfg["marks"]
        self.sentence, self.question, self.comma, self.other = m["sentence"], m["question"], m["comma"], m["other"]
        self.all = self.sentence + self.question + self.comma
        self.punct = cfg["word_punctuation"]
        self.ignore = cfg["ignore_chars"]
        self.insert = {1: cfg["insert"]["comma"], 2: cfg["insert"]["sentence"], 3: cfg["insert"]["question"], 0: ""}
        self.end = set(self.sentence + self.question)

    def bare(self, s):
        return "".join(c for c in s if c not in self.ignore)

    def label4(self, trail):
        """0 none, 1 comma, 2 sentence end, 3 question, -100 = other / quotes only (not learned)."""
        t = "".join(trail.split())
        if any(c in t for c in self.question):
            return 3
        if any(c in t for c in self.sentence):
            return 2
        if any(c in t for c in self.comma):
            return 1
        if any(c in t for c in self.other) or any(c in t for c in QUOTES):
            return -100
        return 0

    def label_comma(self, trail):
        """comma model: 1 comma, 0 nothing, -100 other punctuation (not learned)."""
        t = "".join(trail.split()).replace("'", "")
        if any(c in t for c in self.comma):
            return 1
        return 0 if t == "" else -100

    def name(self, c):
        return NAMES[c] if c != 2 else self.insert[2]

    def no_commas(self, s):
        return "".join(c for c in s if c not in self.comma and not c.isspace())


def chapter_items(text, span, marks, book, ch):
    """-> list of dicts, one per word: key, word, bare (sentence-model input), lead, trail (masked),
    label4, labelc, vend, plus offsets (ts, cs, ce, te) in text."""
    mk, verses = words_of_chapter(text, span[0], span[1], marks.punct)
    off = span[0]
    out = []
    for v in verses:
        for i, w in enumerate(v.words):
            core = mk.text[w.cs - off:w.ce - off]
            lead = mk.text[w.ts - off:w.cs - off]
            trail = mk.text[w.ce - off:w.te - off]
            out.append(dict(key=(book, ch, v.label, i), word=text[w.cs:w.ce], bare=marks.bare(core), lead=lead,
                            trail=trail, label4=marks.label4(trail), labelc=marks.label_comma(trail),
                            vend=int(i == len(v.words) - 1), ts=w.ts, cs=w.cs, ce=w.ce, te=w.te))
    return out


def comma_input(it, marks, trail=None):
    """The comma model sees the word with its other punctuation (opening quotes, sentence marks), commas removed."""
    t = it["trail"] if trail is None else trail
    return marks.no_commas(it["lead"]) + it["bare"] + marks.no_commas(t).replace("'", "")
