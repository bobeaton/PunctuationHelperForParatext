using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using PunctuationCore;

namespace CoreCheck
{
    /// <summary>
    /// Checks that the C# code gives the same results as Python.
    ///   CoreCheck &lt;work/onnx folder&gt; [--threads N]
    ///       on the chapters in test_case.json (written by python -m punctuation export): the words, both
    ///       models' outputs, the suggestions, and making every suggestion in the chapter
    ///   CoreCheck --words &lt;tests/fixture/csharp_words.json&gt;
    ///       the words of the made-up test project (written by the Python tests)
    /// </summary>
    internal static class Program
    {
        private static int _failures;

        private static void Fail(string message)
        {
            _failures++;
            if (_failures <= 20)
                Console.WriteLine("  FAIL " + message);
        }

        private static int Main(string[] args)
        {
            if (args.Length < 1)
            {
                Console.WriteLine("CoreCheck <work/onnx folder> [--threads N]  |  CoreCheck --words <csharp_words.json>");
                return 2;
            }
            if (args[0] == "--words")
                CheckWordsFixture(args[1]);
            else
            {
                var t = Array.IndexOf(args, "--threads");
                CheckExport(args[0], t >= 0 ? int.Parse(args[t + 1]) : 0);
            }
            Console.WriteLine(_failures == 0 ? "OK" : $"FAILED ({_failures})");
            return _failures == 0 ? 0 : 1;
        }

        private static List<JsonElement> ArrayOf(JsonElement e, string name) => e.GetProperty(name).EnumerateArray().ToList();

        private static void CompareItems(string name, List<Item> got, List<JsonElement> want)
        {
            if (got.Count != want.Count)
            {
                Fail($"{name}: {got.Count} words, Python has {want.Count}");
                return;
            }
            for (var i = 0; i < got.Count; i++)
            {
                var g = got[i];
                var w = want[i];
                var expected = $"{w.GetProperty("verse").GetString()}|{w.GetProperty("idx").GetInt32()}|{w.GetProperty("word").GetString()}|" +
                               $"{w.GetProperty("bare").GetString()}|{w.GetProperty("lead").GetString()}|{w.GetProperty("trail").GetString()}|" +
                               $"{w.GetProperty("label4").GetInt32()}|{w.GetProperty("labelc").GetInt32()}|{w.GetProperty("vend").GetInt32()}|" +
                               $"{w.GetProperty("ts").GetInt32()}|{w.GetProperty("cs").GetInt32()}|{w.GetProperty("ce").GetInt32()}|{w.GetProperty("te").GetInt32()}";
                var actual = $"{g.Verse}|{g.Idx}|{g.Word}|{g.Bare}|{g.Lead}|{g.Trail}|{g.Label4}|{g.LabelC}|{g.VEnd}|{g.Ts}|{g.Cs}|{g.Ce}|{g.Te}";
                if (expected != actual)
                    Fail($"{name} word {i}: C# {actual}  Python {expected}");
            }
        }

        private static void CheckWordsFixture(string path)
        {
            var doc = JsonDocument.Parse(File.ReadAllText(path, Encoding.UTF8)).RootElement;
            var settings = JsonSerializer.Deserialize<Settings>(doc.GetProperty("settings").GetRawText());
            var marks = new Marks(settings);
            foreach (var ch in doc.GetProperty("chapters").EnumerateArray())
            {
                var raw = ch.GetProperty("raw").GetString();
                var items = Text.ChapterItems(raw, marks);
                var name = ch.GetProperty("name").GetString();
                CompareItems(name, items, ArrayOf(ch, "items"));
                Console.WriteLine($"  {name}: {items.Count} words");
            }
        }

        private static string Key(string verse, int idx) => verse + ":" + idx;

        private static void CheckExport(string folder, int threads)
        {
            var test = JsonDocument.Parse(File.ReadAllText(Path.Combine(folder, "test_case.json"), Encoding.UTF8)).RootElement;
            var sw = Stopwatch.StartNew();
            using (var suggester = new Suggester(folder, threads))
            {
                Console.WriteLine($"models loaded in {sw.Elapsed.TotalSeconds:F1} s, threads {(threads > 0 ? threads.ToString() : "default")}, " +
                                  $"process memory {Process.GetCurrentProcess().PrivateMemorySize64 >> 20} MB");
                var marks = suggester.Marks;
                foreach (var ch in test.GetProperty("chapters").EnumerateArray())
                {
                    var name = ch.GetProperty("name").GetString();
                    var raw = ch.GetProperty("raw").GetString();

                    // words
                    var items = suggester.Items(raw);
                    CompareItems(name, items, ArrayOf(ch, "items"));

                    // suggestions (from both models and the rules)
                    sw.Restart();
                    var got = suggester.Suggest(raw);
                    var secs = sw.Elapsed.TotalSeconds;
                    var want = ArrayOf(ch, "suggestions");
                    var gotBy = got.ToDictionary(s => Key(s.Item.Verse, s.Item.Idx));
                    var same = 0;
                    double maxProbDiff = 0;
                    foreach (var w in want)
                    {
                        var k = Key(w.GetProperty("verse").GetString(), w.GetProperty("idx").GetInt32());
                        var ws = $"{k} {w.GetProperty("word").GetString()} {w.GetProperty("current").GetString()}->" +
                                 $"{w.GetProperty("suggested").GetString()} {w.GetProperty("level").GetString()} {w.GetProperty("source").GetString()}";
                        if (!gotBy.TryGetValue(k, out var g))
                        {
                            Fail($"{name}: Python suggests {ws}, C# doesn't");
                            continue;
                        }
                        gotBy.Remove(k);
                        var gs = $"{k} {g.Item.Bare} {(g.Current >= 0 ? marks.Name(g.Current) : "other")}->{marks.Name(g.Suggested)} {g.Level} {g.Source}";
                        if (gs != ws)
                            Fail($"{name}: C# {gs}, Python {ws}");
                        else
                            same++;
                        maxProbDiff = Math.Max(maxProbDiff, Math.Abs(g.Prob - w.GetProperty("prob").GetDouble()));
                    }
                    foreach (var g in gotBy.Values)
                        Fail($"{name}: C# suggests {g}, Python doesn't");
                    if (maxProbDiff > 0.01)
                        Fail($"{name}: probabilities differ by up to {maxProbDiff:F3}");

                    // make every suggestion, one after the other, each in the text with the earlier ones made
                    var text = raw;
                    foreach (var s in got)
                    {
                        var next = ChapterEditor.Apply(text, s, marks, out var problem);
                        if (next == null)
                            Fail($"{name}: applying {s}: {problem}");
                        else
                            text = next;
                    }
                    var after = suggester.Items(text);
                    var changed = after.Zip(items, (a, b) => a.Label4 != b.Label4).Count(x => x);
                    Console.WriteLine($"  {name,-8} {items.Count,5} words {secs,5:F2} s   {same} of {want.Count} suggestions the same " +
                                      $"(max prob diff {maxProbDiff:F4}); {changed} marks changed when all are made");
                }
            }
        }
    }
}
