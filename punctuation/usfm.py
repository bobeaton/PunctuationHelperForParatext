"""Reading a Paratext project and finding the words of each verse with their offsets in the raw USFM.

Everything (training, suggestions, writing changes back, the helper pages) goes through words_of_chapter,
so the n-th word of a verse is the same word everywhere.

Text that is not verse text is masked (replaced by spaces of the same length) before words are split:
footnotes and cross references, heading/title/introduction lines, milestones (\\qt-s |Speaker\\*),
marker names and character-marker attributes. A word's "trail" is what follows it up to the next space
in the masked text, including punctuation that stands alone after a space ("word ।").
"""
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

BS = "\\"
NOTE = re.compile(r"\\(f|fe|ef|x|ex|fig)\s.*?\\\1\*", re.S)
NO_TEXT_LINE = re.compile(
    r"(?m)^[ \t]*\\(id|usfm|ide|h\d?|toc\d|toca\d|mt\d?|mte\d?|ms\d?|mr|s\d?|sr|sp|r|d|rem|sts|c|cl|cp|ca|"
    r"imt\d?|imte\d?|is\d?|ip|ipi|im|imi|ipq|imq|ipr|iq\d?|ib|ili\d?|iot|io\d?|ior|iqt|iex|ie|lit|restore)"
    r"(?=[\s\\]|$)[^\n]*")
MILESTONE = re.compile(r"\\[a-z]+\d*-[se]\b[^\\\n]*\\\*")
ATTRS = re.compile(r"\|[^\\\n]*(?=\\)")
VERSE = re.compile(r"\\v\s+(\S+)[ \t]?")
MARKER = re.compile(r"\\\+?[a-z][a-z0-9-]*\*?")
CHAPTER = re.compile(r"(?m)^[ \t]*\\c\s+(\d+)")


def _blank(m):
    return re.sub(r"[^\n]", " ", m.group(0))


@dataclass
class Word:
    ts: int   # token start (opening quotes etc.)
    cs: int   # word start
    ce: int   # word end = start of the trail
    te: int   # trail end


@dataclass
class Verse:
    label: str     # "3", "3-4"
    words: list


class Masked:
    """A stretch of USFM and its masked copy (same length)."""

    def __init__(self, raw):
        self.raw = raw
        m = NOTE.sub(_blank, raw)
        m = NO_TEXT_LINE.sub(_blank, m)
        m = MILESTONE.sub(_blank, m)
        m = ATTRS.sub(_blank, m)
        self.verses = [(vm.group(1), vm.start(), vm.end()) for vm in VERSE.finditer(m)]
        m = VERSE.sub(_blank, m)
        self.text = MARKER.sub(_blank, m)


def split_words(masked, start, end, punct):
    out = []
    for m in re.finditer(r"\S+", masked[start:end]):
        tok = m.group(0)
        a = len(tok) - len(tok.lstrip(punct))
        b = len(tok.rstrip(punct))
        s = start + m.start()
        if b <= a:                      # punctuation alone: belongs to the previous word's trail
            if out:
                out[-1].te = s + len(tok)
            continue
        out.append(Word(s, s + a, s + b, s + len(tok)))
    return out


def words_of_chapter(text, start, end, punct):
    """-> (Masked, [Verse]) for text[start:end]; Word offsets are absolute (in text)."""
    mk = Masked(text[start:end])
    verses = []
    for i, (label, vs, ve) in enumerate(mk.verses):
        stop = mk.verses[i + 1][1] if i + 1 < len(mk.verses) else len(mk.text)
        ws = split_words(mk.text, ve, stop, punct)
        for w in ws:
            w.ts += start; w.cs += start; w.ce += start; w.te += start
        verses.append(Verse(label, ws))
    return mk, verses


def chapter_spans(text):
    """-> {chapter: (start, end)}: from the \\c line to the next \\c line (or the end)."""
    ms = list(CHAPTER.finditer(text))
    return {int(m.group(1)): (m.start(), ms[i + 1].start() if i + 1 < len(ms) else len(text)) for i, m in enumerate(ms)}


class Project:
    """A Paratext project folder: finds book files by the naming in Settings.xml and their \\id lines."""

    def __init__(self, folder):
        self.folder = Path(folder)
        if not self.folder.is_dir():
            raise SystemExit(f"Paratext project folder not found: {self.folder}")
        pre, post = "", ".SFM"
        st = self.folder / "Settings.xml"
        if st.exists():
            s = st.read_text(encoding="utf-8-sig", errors="replace")
            m = re.search(r"<Naming\b[^>]*>", s)
            if m:
                pre = (re.search(r'PrePart="([^"]*)"', m.group(0)) or [None, ""])[1]
                post = (re.search(r'PostPart="([^"]*)"', m.group(0)) or [None, ".SFM"])[1]
        self.pre, self.post = pre, post
        self._books = None

    @property
    def name(self):
        return self.folder.name

    def books(self):
        """-> {book code: file path}"""
        if self._books is None:
            self._books = {}
            for f in sorted(self.folder.iterdir()):
                n = f.name
                if not (f.is_file() and n.lower().startswith(self.pre.lower()) and n.lower().endswith(self.post.lower())):
                    continue
                with open(f, "rb") as fh:
                    head = fh.read(400).decode("utf-8-sig", errors="replace")
                m = re.match(r"\s*\\id\s+([A-Z0-9]{3})", head)
                if m:
                    self._books[m.group(1)] = f
        return self._books

    def path(self, book):
        try:
            return self.books()[book]
        except KeyError:
            raise SystemExit(f"Book {book} not found in {self.folder} (files {self.pre}*{self.post})")

    def read(self, book):
        """-> (text, has_bom). Line endings are kept as they are."""
        raw = self.path(book).read_bytes()
        return raw.decode("utf-8-sig"), raw.startswith(b"\xef\xbb\xbf")


def paratext_running():
    if sys.platform != "win32":
        return False
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq Paratext.exe", "/NH"], capture_output=True, text=True).stdout
    return "paratext.exe" in out.lower()
