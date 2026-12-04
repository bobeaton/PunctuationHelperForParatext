using System.Collections.Generic;
using System.Linq;

namespace PunctuationCore
{
    /// <summary>One word of a chapter, as in punctuation/text.py chapter_items()</summary>
    public class Item
    {
        public string Verse;        // verse label
        public int Idx;             // index of the word in its verse
        public string Word;         // the word as written
        public string Bare;         // the word without ignored characters (sentence-model input)
        public string Lead;         // opening quotes etc. (masked text)
        public string Trail;        // punctuation after the word (masked text)
        public int Label4;          // 0 none, 1 comma, 2 sentence end, 3 question, -100 other / quotes only
        public int LabelC;          // 1 comma, 0 nothing, -100 other
        public int VEnd;            // 1 for the last word of the verse
        public int Ts, Cs, Ce, Te;  // offsets in the chapter text

        public override string ToString() => $"{Verse}:{Idx} {Word}{Trail}";
    }

    /// <summary>The project's punctuation classes (the same as punctuation/text.py Marks)</summary>
    public class Marks
    {
        public static readonly string[] Names = { "none", ",", "sentence", "?" };
        private const string Quotes = "\"“”";

        public string Sentence, Question, Comma, Other, All, Punct, Ignore;
        public Dictionary<int, string> Insert;
        public HashSet<char> End;

        public Marks(Settings s)
        {
            Sentence = s.marks.sentence;
            Question = s.marks.question;
            Comma = s.marks.comma;
            Other = s.marks.other;
            All = Sentence + Question + Comma;
            Punct = s.word_punctuation;
            Ignore = s.ignore_chars ?? "";
            Insert = new Dictionary<int, string> { { 0, "" }, { 1, s.insert.comma }, { 2, s.insert.sentence }, { 3, s.insert.question } };
            End = new HashSet<char>(Sentence + Question);
        }

        public string Bare(string s) => new string(s.Where(c => Ignore.IndexOf(c) < 0).ToArray());

        private static string NoSpace(string s) => new string(s.Where(c => !char.IsWhiteSpace(c)).ToArray());

        private static bool AnyOf(string t, string chars) => t.Any(c => chars.IndexOf(c) >= 0);

        public int Label4(string trail)
        {
            var t = NoSpace(trail);
            if (AnyOf(t, Question))
                return 3;
            if (AnyOf(t, Sentence))
                return 2;
            if (AnyOf(t, Comma))
                return 1;
            if (AnyOf(t, Other) || AnyOf(t, Quotes))
                return -100;
            return 0;
        }

        public int LabelComma(string trail)
        {
            var t = NoSpace(trail).Replace("'", "");
            if (AnyOf(t, Comma))
                return 1;
            return t.Length == 0 ? 0 : -100;
        }

        public string Name(int c) => c == 2 ? Insert[2] : Names[c];

        public string NoCommas(string s) => new string(s.Where(c => Comma.IndexOf(c) < 0 && !char.IsWhiteSpace(c)).ToArray());

        /// <summary>The trail without its marks (quotes, markers stay); a space that only separated a standalone
        /// mark goes (as keptOf() in helper/app.js and punctuation/apply.py)</summary>
        public string Kept(string trail) => new string(trail.Where(c => All.IndexOf(c) < 0).ToArray()).TrimStart();
    }

    public static class Text
    {
        /// <summary>The words of one chapter: text is the chapter's USFM (or a book's, with start/end the chapter's span)</summary>
        public static List<Item> ChapterItems(string text, int start, int end, Marks marks)
        {
            var (mk, verses) = Usfm.WordsOfChapter(text, start, end, marks.Punct);
            var output = new List<Item>();
            foreach (var v in verses)
                for (var i = 0; i < v.Words.Count; i++)
                {
                    var w = v.Words[i];
                    var core = mk.Text.Substring(w.Cs - start, w.Ce - w.Cs);
                    var trail = mk.Text.Substring(w.Ce - start, w.Te - w.Ce);
                    output.Add(new Item
                    {
                        Verse = v.Label, Idx = i, Word = text.Substring(w.Cs, w.Ce - w.Cs), Bare = marks.Bare(core),
                        Lead = mk.Text.Substring(w.Ts - start, w.Cs - w.Ts), Trail = trail,
                        Label4 = marks.Label4(trail), LabelC = marks.LabelComma(trail), VEnd = i == v.Words.Count - 1 ? 1 : 0,
                        Ts = w.Ts, Cs = w.Cs, Ce = w.Ce, Te = w.Te,
                    });
                }
            return output;
        }

        public static List<Item> ChapterItems(string chapterText, Marks marks) => ChapterItems(chapterText, 0, chapterText.Length, marks);

        /// <summary>The comma model sees the word with its other punctuation (opening quotes, sentence marks), commas removed</summary>
        public static string CommaInput(Item it, Marks marks, string trail = null)
        {
            return marks.NoCommas(it.Lead) + it.Bare + marks.NoCommas(trail ?? it.Trail).Replace("'", "");
        }
    }
}
