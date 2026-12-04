using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;

namespace PunctuationCore
{
    public class Suggestion
    {
        public Item Item;           // the word (offsets in the chapter text the suggestions were made for)
        public int Current;         // its current class (Marks.Names), -100 = other punctuation / quotes only
        public int Suggested;       // the class suggested
        public double Prob;
        public bool Certain;        // else "review" (less certain)
        public string Source;       // "rule" or "model"
        public string Reason;

        public string Level => Certain ? "certain" : "review";
        public override string ToString() => $"{Item.Verse}:{Item.Idx} {Item.Word} {Current}->{Suggested} {Level} {Prob:0.00} {Reason}";
    }

    /// <summary>
    /// A project's models and settings (the folder written by "python -m punctuation export") and the
    /// suggestions for a chapter, computed as in punctuation/suggest.py:
    ///   1. the project's rules, which win at their words;
    ///   2. the sentence model (bare words): a sentence end or ? where there is none or a comma, a different end
    ///      mark, or none where there is a sentence end;
    ///   3. the comma model, run on the text with the certain sentence-model changes made: add a comma, or
    ///      remove an existing one.
    /// </summary>
    public sealed class Suggester : IDisposable
    {
        public Settings Settings { get; }
        public Marks Marks { get; }
        private readonly PunctuationModel _sentence;
        private readonly PunctuationModel _comma;

        public Suggester(string folder, int threads = 0)
        {
            Settings = Settings.Load(Path.Combine(folder, "punctuation.json"));
            Marks = new Marks(Settings);
            _sentence = new PunctuationModel(Path.Combine(folder, "sentence"), threads: threads);
            _comma = new PunctuationModel(Path.Combine(folder, "comma"), threads: threads);
        }

        /// <summary>The span of the chapter in text (from its \c line on), or all of it if there's no \c line</summary>
        public static (int start, int end) ChapterSpan(string text)
        {
            var spans = Usfm.ChapterSpans(text);
            return spans.Count == 1 ? spans.Values.First() : (0, text.Length);
        }

        public List<Item> Items(string chapterText)
        {
            var (s, e) = ChapterSpan(chapterText);
            return Text.ChapterItems(chapterText, s, e, Marks);
        }

        private double[] SentenceProbs(float[] logits, int vend)
        {
            var c = Settings.calibration.sentence;
            var x = logits.Select(v => (double)v).Concat(new double[] { vend }).ToArray();
            var z = Enumerable.Range(0, 4).Select(k => c.coef[k].Zip(x, (a, b) => a * b).Sum() + c.intercept[k]).ToArray();
            var max = z.Max();
            var p = z.Select(v => Math.Exp(v - max)).ToArray();
            var sum = p.Sum();
            return p.Select(v => v / sum).ToArray();
        }

        private double CommaProb(float logit, int vend)
        {
            var c = Settings.calibration.comma;
            var z = c.coef[0] * logit + c.coef[1] * vend + c.intercept;
            return 1 / (1 + Math.Exp(-z));
        }

        /// <summary>index -> (class, reason) where a rule applies, and the indexes where model commas aren't suggested</summary>
        private (Dictionary<int, (int cls, string why)> rules, HashSet<int> noComma) Rules(List<Item> items)
        {
            var output = new Dictionary<int, (int, string)>();
            var noComma = new HashSet<int>();
            var bare = items.Select(it => it.Bare).ToList();
            foreach (var rule in Settings.rules)
            {
                var words = new HashSet<string>(rule.words.Select(Marks.Bare));
                var unlessNext = new HashSet<string>(rule.unless_next.Select(Marks.Bare));
                var unlessAfter = new HashSet<string>(rule.unless_after.Select(Marks.Bare));
                for (var i = 0; i < items.Count; i++)
                {
                    var next = i + 1 < items.Count && items[i + 1].Verse == items[i].Verse ? bare[i + 1] : null;
                    var cur = items[i].Label4;
                    if (rule.type == "comma_after" && words.Contains(bare[i]) && cur == 0 && next != null && !unlessNext.Contains(next))
                        output[i] = (1, rule.reason ?? $"comma after {bare[i]}");
                    else if (rule.type == "no_comma_before" && next != null && words.Contains(next) && !unlessAfter.Contains(bare[i]))
                    {
                        noComma.Add(i);
                        if (cur == 1)
                            output[i] = (0, rule.reason ?? $"no comma before {next}");
                    }
                }
            }
            return (output, noComma);
        }

        private static string Percent(double p) => (p * 100).ToString("0", CultureInfo.InvariantCulture) + "%";

        /// <summary>The suggestions for one chapter's USFM (in text order); progress gets "sentence" / "comma"</summary>
        public List<Suggestion> Suggest(string chapterText, Action<string> progress = null)
        {
            var items = Items(chapterText);
            var sug = new Dictionary<int, Suggestion>();
            if (items.Count == 0)
                return new List<Suggestion>();

            progress?.Invoke("sentence");
            var lg1 = _sentence.Predict(items.Select(it => it.Bare).ToList());
            var (rules, noComma) = Rules(items);
            var stage1 = new Dictionary<int, int>();     // index -> class (certain sentence-model changes), fed to the comma model
            for (var i = 0; i < items.Count; i++)
            {
                var it = items[i];
                var cur = it.Label4;
                if (rules.TryGetValue(i, out var r))
                {
                    sug[i] = new Suggestion { Item = it, Current = cur, Suggested = r.cls, Prob = 1.0, Certain = true, Source = "rule", Reason = r.why };
                    continue;
                }
                if (cur < 0 || lg1[i] == null)
                    continue;
                var p = SentenceProbs(lg1[i], it.VEnd);
                var c = Array.IndexOf(p, p.Max());
                if (c == 1 || c == cur || (c == 0 && cur != 2))
                    continue;
                if (!Settings.calibration.sentence.thr.TryGetValue($"{c}_{it.VEnd}", out var t))
                    continue;
                if (p[c] >= t.review)
                {
                    var certain = p[c] >= t.certain;
                    sug[i] = new Suggestion
                    {
                        Item = it, Current = cur, Suggested = c, Prob = p[c], Certain = certain, Source = "model",
                        Reason = $"sentence model: {(c != 0 ? Marks.Name(c) : "no mark")} ({Percent(p[c])})",
                    };
                    if (certain)
                        stage1[i] = c;
                }
            }

            // the comma model on the text with the certain stage-1 changes made
            progress?.Invoke("comma");
            var words = items.Select((it, i) => Text.CommaInput(it, Marks, stage1.TryGetValue(i, out var c) ? Marks.Insert[c] : null)).ToList();
            var lg2 = _comma.Predict(words);
            var cc = Settings.calibration.comma;
            for (var i = 0; i < items.Count; i++)
            {
                if (sug.ContainsKey(i) || lg2[i] == null)
                    continue;
                var it = items[i];
                var cur = stage1.TryGetValue(i, out var s1) ? s1 : it.Label4;
                var q = CommaProb(lg2[i][0], it.VEnd);
                if (cur == 0 && q >= cc.review && !noComma.Contains(i))
                    sug[i] = new Suggestion { Item = it, Current = it.Label4, Suggested = 1, Prob = q, Certain = q >= cc.certain, Source = "model",
                                              Reason = $"comma model: pause likely ({Percent(q)})" };
                else if (cur == 1 && q < cc.remove_review)
                    sug[i] = new Suggestion { Item = it, Current = it.Label4, Suggested = 0, Prob = 1 - q, Certain = q < cc.remove_certain, Source = "model",
                                              Reason = $"comma model: comma unlikely here ({Percent(q)})" };
            }
            return sug.OrderBy(kv => kv.Key).Select(kv => kv.Value).ToList();
        }

        public void Dispose()
        {
            _sentence.Dispose();
            _comma.Dispose();
        }
    }
}
