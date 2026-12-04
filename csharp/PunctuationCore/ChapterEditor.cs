using System;
using System.Collections.Generic;
using System.Linq;

namespace PunctuationCore
{
    /// <summary>
    /// Makes one suggested change in a chapter's USFM, as punctuation/apply.py does: only the punctuation after
    /// the word changes (the mark is replaced; anything else in the trail, e.g. quotes or markers, is kept after
    /// the new mark). The word is found again by its verse and position, so the chapter may have changed
    /// elsewhere (e.g. by earlier suggestions) since the suggestions were made.
    /// </summary>
    public static class ChapterEditor
    {
        public static int ClassOf(string name, Marks marks)
        {
            switch (name)
            {
                case "none": return 0;
                case ",": return 1;
                case "?": return 3;
                case "sentence": return 2;
            }
            if (name == marks.Insert[1]) return 1;
            if (name == marks.Insert[2]) return 2;
            return -1;
        }

        /// <summary>
        /// The chapter with the suggestion made, or null and why not (the word or its punctuation isn't what it
        /// was when the suggestion was made).
        /// </summary>
        public static string Apply(string chapterText, Suggestion s, Marks marks, out string problem)
        {
            problem = null;
            var (start, end) = Suggester.ChapterSpan(chapterText);
            var before = Text.ChapterItems(chapterText, start, end, marks);
            var k = before.FindIndex(it => it.Verse == s.Item.Verse && it.Idx == s.Item.Idx);
            if (k < 0 || before[k].Word != s.Item.Word || before[k].Label4 != s.Current)
            {
                problem = $"verse {s.Item.Verse} has changed (the word '{s.Item.Word}' or the punctuation after it isn't the same any more)";
                return null;
            }

            var it0 = before[k];
            var old = chapterText.Substring(it0.Ce, it0.Te - it0.Ce);
            var replacement = marks.Insert[s.Suggested] + marks.Kept(old);
            var text = chapterText.Substring(0, it0.Ce) + replacement + chapterText.Substring(it0.Te);

            // the same words, and only the intended punctuation changed
            var (s2, e2) = Suggester.ChapterSpan(text);
            var after = Text.ChapterItems(text, s2, e2, marks);
            var ok = after.Count == before.Count;
            for (var i = 0; ok && i < before.Count; i++)
            {
                var b = before[i];
                var a = after[i];
                var want = i == k ? s.Suggested : b.Label4;
                ok = a.Verse == b.Verse && a.Idx == b.Idx && a.Word == b.Word &&
                     (a.Label4 == want || (want == 0 && a.Label4 == -100));    // a mark removed, a quote stays
            }
            if (!ok)
            {
                problem = $"changing the punctuation after '{s.Item.Word}' in verse {s.Item.Verse} would have changed more than that";
                return null;
            }
            return text;
        }

        /// <summary>The verse's words with the changed word marked, for showing to the user: (text before, the word
        /// and its current trail, text after) in the verse, all without USFM markers</summary>
        public static (string before, string word, string oldTrail, string newTrail, string after) Context(
            List<Item> items, Suggestion s, Marks marks)
        {
            var verse = items.Where(it => it.Verse == s.Item.Verse).ToList();
            string Show(Item it) => it.Lead + it.Word + it.Trail;
            var k = verse.FindIndex(it => it.Idx == s.Item.Idx);
            var target = verse[k];
            var newTrail = marks.Insert[s.Suggested] + marks.Kept(target.Trail);
            return (string.Join(" ", verse.Take(k).Select(Show)) + (k > 0 ? " " : ""),
                    target.Lead + target.Word, target.Trail, newTrail,
                    (k + 1 < verse.Count ? " " : "") + string.Join(" ", verse.Skip(k + 1).Select(Show)));
        }
    }
}
