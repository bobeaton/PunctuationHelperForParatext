using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using PunctuationModels;

namespace OnnxCheck
{
    /// <summary>
    /// OnnxCheck &lt;work/onnx folder&gt; [--file model.onnx] [--threads N]
    /// Runs both models on the chapters in test_case.json and compares with Python's results.
    /// </summary>
    internal static class Program
    {
        private static int Main(string[] args)
        {
            if (args.Length < 1)
            {
                Console.WriteLine("OnnxCheck <work/onnx folder> [--file model.onnx] [--threads N]");
                return 2;
            }
            var folder = args[0];
            var f = Array.IndexOf(args, "--file");
            var file = f >= 0 ? args[f + 1] : "model.onnx";
            var exact = file == "model.onnx";
            var t = Array.IndexOf(args, "--threads");
            var threads = t >= 0 ? int.Parse(args[t + 1]) : 0;
            var test = JsonDocument.Parse(File.ReadAllText(Path.Combine(folder, "test_case.json"), Encoding.UTF8));
            var failed = false;
            Console.WriteLine($"{file}, threads {(threads > 0 ? threads.ToString() : "default")}, {Environment.ProcessorCount} logical processors");
            foreach (var task in new[] { "sentence", "comma" })
            {
                var sw = Stopwatch.StartNew();
                using (var model = new PunctuationModel(Path.Combine(folder, task), file, threads))
                {
                    Console.WriteLine($"{task}: loaded in {sw.Elapsed.TotalSeconds:F1} s, process memory {Process.GetCurrentProcess().PrivateMemorySize64 / (1 << 20)} MB");
                    foreach (var ch in test.RootElement.GetProperty("chapters").EnumerateArray())
                    {
                        var words = ch.GetProperty(task + "_words").EnumerateArray().Select(e => e.GetString()).ToList();
                        var reference = ch.GetProperty(task + "_logits").EnumerateArray().ToList();
                        sw.Restart();
                        var got = model.Predict(words);
                        var secs = sw.Elapsed.TotalSeconds;
                        double maxDiff = 0, sumDiff = 0;
                        int n = 0, flips = 0, missing = 0;
                        for (var i = 0; i < words.Count; i++)
                        {
                            if (reference[i].ValueKind == JsonValueKind.Null || got[i] == null)
                            {
                                if ((reference[i].ValueKind == JsonValueKind.Null) != (got[i] == null))
                                    missing++;
                                continue;
                            }
                            var r = reference[i].ValueKind == JsonValueKind.Array
                                ? reference[i].EnumerateArray().Select(e => e.GetDouble()).ToArray()
                                : new[] { reference[i].GetDouble() };
                            var d = r.Select((v, j) => Math.Abs(v - got[i][j])).Max();
                            maxDiff = Math.Max(maxDiff, d);
                            sumDiff += d;
                            n++;
                            if (task == "comma" ? (r[0] > 0) != (got[i][0] > 0) : ArgMax(r) != ArgMax(got[i].Select(x => (double)x).ToArray()))
                                flips++;
                        }
                        Console.WriteLine($"  {ch.GetProperty("name").GetString(),-8} {words.Count,5} words {secs,5:F2} s   max diff {maxDiff:F4} mean {sumDiff / Math.Max(n, 1):F4}   decisions changed {flips}   missing {missing}");
                        if (missing > 0 || (exact && maxDiff > 0.05))
                            failed = true;
                    }
                }
            }
            Console.WriteLine(failed ? "FAILED" : "OK");
            return failed ? 1 : 0;
        }

        private static int ArgMax(IReadOnlyList<double> v)
        {
            var best = 0;
            for (var i = 1; i < v.Count; i++)
                if (v[i] > v[best])
                    best = i;
            return best;
        }
    }
}
