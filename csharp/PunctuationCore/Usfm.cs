using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.RegularExpressions;

namespace PunctuationCore
{
    /// <summary>A word in the USFM: offsets of the token start (opening quotes etc.), the word itself, and the end
    /// of its trail (the punctuation after it, up to the next space in the masked text).</summary>
    public class Word
    {
        public int Ts, Cs, Ce, Te;
    }

    public class Verse
    {
        public string Label;            // "3", "3-4"
        public List<Word> Words;
    }

    /// <summary>
    /// The same as punctuation/usfm.py: text that is not verse text is masked (replaced by spaces of the same
    /// length) before words are split: footnotes and cross references, heading/title/introduction lines,
    /// milestones, marker names and character-marker attributes.
    /// </summary>
    public class Masked
    {
        private static readonly Regex Note = new Regex(@"\\(f|fe|ef|x|ex|fig)\s.*?\\\1\*", RegexOptions.Singleline);
        private static readonly Regex NoTextLine = new Regex(
            @"^[ \t]*\\(id|usfm|ide|h\d?|toc\d|toca\d|mt\d?|mte\d?|ms\d?|mr|s\d?|sr|sp|r|d|rem|sts|c|cl|cp|ca|" +
            @"imt\d?|imte\d?|is\d?|ip|ipi|im|imi|ipq|imq|ipr|iq\d?|ib|ili\d?|iot|io\d?|ior|iqt|iex|ie|lit|restore)" +
            @"(?=[\s\\]|$)[^\n]*", RegexOptions.Multiline);
        private static readonly Regex Milestone = new Regex(@"\\[a-z]+\d*-[se]\b[^\\\n]*\\\*");
        private static readonly Regex Attrs = new Regex(@"\|[^\\\n]*(?=\\)");
        private static readonly Regex VerseRe = new Regex(@"\\v\s+(\S+)[ \t]?");
        private static readonly Regex Marker = new Regex(@"\\\+?[a-z][a-z0-9-]*\*?");

        public string Raw { get; }
        public string Text { get; }
        public List<(string label, int start, int end)> Verses { get; }

        private static string Blank(Match m) => Regex.Replace(m.Value, "[^\n]", " ");

        public Masked(string raw)
        {
            Raw = raw;
            var m = Note.Replace(raw, Blank);
            m = NoTextLine.Replace(m, Blank);
            m = Milestone.Replace(m, Blank);
            m = Attrs.Replace(m, Blank);
            Verses = VerseRe.Matches(m).Cast<Match>().Select(v => (v.Groups[1].Value, v.Index, v.Index + v.Length)).ToList();
            m = VerseRe.Replace(m, Blank);
            Text = Marker.Replace(m, Blank);
        }
    }

    public static class Usfm
    {
        private static readonly Regex NonSpace = new Regex(@"\S+");
        private static readonly Regex Chapter = new Regex(@"^[ \t]*\\c\s+(\d+)", RegexOptions.Multiline);

        public static List<Word> SplitWords(string masked, int start, int end, string punct)
        {
            var output = new List<Word>();
            foreach (Match m in NonSpace.Matches(masked.Substring(start, end - start)))
            {
                var tok = m.Value;
                var a = tok.Length - tok.TrimStart(punct.ToCharArray()).Length;
                var b = tok.TrimEnd(punct.ToCharArray()).Length;
                var s = start + m.Index;
                if (b <= a)     // punctuation alone: belongs to the previous word's trail
                {
                    if (output.Count > 0)
                        output[output.Count - 1].Te = s + tok.Length;
                    continue;
                }
                output.Add(new Word { Ts = s, Cs = s + a, Ce = s + b, Te = s + tok.Length });
            }
            return output;
        }

        /// <summary>(Masked, verses) for text[start..end]; Word offsets are absolute (in text)</summary>
        public static (Masked masked, List<Verse> verses) WordsOfChapter(string text, int start, int end, string punct)
        {
            var mk = new Masked(text.Substring(start, end - start));
            var verses = new List<Verse>();
            for (var i = 0; i < mk.Verses.Count; i++)
            {
                var (label, _, ve) = mk.Verses[i];
                var stop = i + 1 < mk.Verses.Count ? mk.Verses[i + 1].start : mk.Text.Length;
                var ws = SplitWords(mk.Text, ve, stop, punct);
                foreach (var w in ws)
                {
                    w.Ts += start;
                    w.Cs += start;
                    w.Ce += start;
                    w.Te += start;
                }
                verses.Add(new Verse { Label = label, Words = ws });
            }
            return (mk, verses);
        }

        /// <summary>chapter -> (start, end): from the \c line to the next \c line (or the end)</summary>
        public static SortedDictionary<int, (int start, int end)> ChapterSpans(string text)
        {
            var ms = Chapter.Matches(text).Cast<Match>().ToList();
            var output = new SortedDictionary<int, (int, int)>();
            for (var i = 0; i < ms.Count; i++)
            {
                var n = int.Parse(ms[i].Groups[1].Value, CultureInfo.InvariantCulture);
                output[n] = (ms[i].Index, i + 1 < ms.Count ? ms[i + 1].Index : text.Length);
            }
            return output;
        }

        /// <summary>The leading number of a verse label ("3-4" -> 3), or 0</summary>
        public static int VerseNumber(string label)
        {
            var digits = new string((label ?? "").TakeWhile(char.IsDigit).ToArray());
            return int.TryParse(digits, NumberStyles.None, CultureInfo.InvariantCulture, out var n) ? n : 0;
        }
    }
}
