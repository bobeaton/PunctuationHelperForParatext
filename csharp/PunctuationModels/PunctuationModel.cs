using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace PunctuationModels
{
    /// <summary>
    /// One exported model (a folder written by "python -m punctuation export": model.onnx,
    /// vocab.txt, model.json). Predict() gives one result per word of a chapter, computed
    /// the same way as punctuation/model.py predict():
    ///   sentence: overlapping windows of 64 words (stride 32); each word's 4 logits (none / comma /
    ///             sentence end / question) come from the window where it sits most centrally;
    ///   comma:    whole sentences packed into windows of up to 60 words; each word's
    ///             logit(comma) - logit(none).
    /// </summary>
    public sealed class PunctuationModel : IDisposable
    {
        private readonly InferenceSession _session;
        private readonly HashSet<char> _ends;
        private const int BatchSize = 32;

        public ModelInfo Info { get; }
        public WordPieceTokenizer Tokenizer { get; }

        public PunctuationModel(string folder, string modelFile = "model.onnx", int threads = 0)
        {
            Info = JsonSerializer.Deserialize<ModelInfo>(File.ReadAllText(Path.Combine(folder, "model.json"), Encoding.UTF8));
            Tokenizer = new WordPieceTokenizer(Path.Combine(folder, "vocab.txt"), Info.tokenizer);
            _ends = new HashSet<char>(Info.ends);
            var options = new SessionOptions { GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL };
            if (threads > 0)
                options.IntraOpNumThreads = threads;
            var file = Path.Combine(folder, modelFile);
            _session = new InferenceSession(file, options);
        }

        private class Window
        {
            public int[] Words;       // indexes into the chapter's words
            public int[] Centrality;  // larger = further from the window's edges
        }

        private List<Window> OverlapWindows(int n)
        {
            int win = Info.window.words, stride = Info.window.stride;
            var output = new List<Window>();
            if (n == 0)
                return output;
            var starts = new List<int>();
            for (var s = 0; s <= Math.Max(n - win, 0); s += stride)
                starts.Add(s);
            if (starts[starts.Count - 1] + win < n)
                starts.Add(n - win);
            foreach (var s in starts)
            {
                var idx = Enumerable.Range(s, Math.Min(s + win, n) - s).ToArray();
                output.Add(new Window { Words = idx, Centrality = idx.Select(i => Math.Min(i - s, s + win - 1 - i)).ToArray() });
            }
            return output;
        }

        private List<Window> SentenceWindows(IList<string> words)
        {
            int max = Info.window.max_words;
            var sentences = new List<List<int>>();
            var cur = new List<int>();
            for (var i = 0; i < words.Count; i++)
            {
                cur.Add(i);
                var w = words[i];
                var endsSentence = w.Skip(Math.Max(0, w.Length - 2)).Any(_ends.Contains);
                if (endsSentence || cur.Count >= max)
                {
                    sentences.Add(cur);
                    cur = new List<int>();
                }
            }
            if (cur.Count > 0)
                sentences.Add(cur);
            var output = new List<Window>();
            var win = new List<int>();
            foreach (var s in sentences)
            {
                if (win.Count > 0 && win.Count + s.Count > max)
                {
                    output.Add(new Window { Words = win.ToArray(), Centrality = new int[win.Count] });
                    win = new List<int>();
                }
                win.AddRange(s);
            }
            if (win.Count > 0)
                output.Add(new Window { Words = win.ToArray(), Centrality = new int[win.Count] });
            return output;
        }

        /// <summary>
        /// The words of one chapter (as the model was trained on them) -> for each word its logits
        /// (sentence: 4 values; comma: 1 value), or null if the word got no prediction (no characters, or
        /// beyond the model's input length).
        /// </summary>
        public float[][] Predict(IList<string> words)
        {
            var windows = Info.task == "sentence" ? OverlapWindows(words.Count) : SentenceWindows(words);
            var wordTokens = words.Select(w => Tokenizer.Encode(w)).ToArray();
            var best = new float[words.Count][];
            var bestCentrality = new int[words.Count];
            for (var b = 0; b < windows.Count; b += BatchSize)
                RunBatch(windows.Skip(b).Take(BatchSize).ToList(), wordTokens, best, bestCentrality);
            return best;
        }

        private void RunBatch(List<Window> batch, List<int>[] wordTokens, float[][] best, int[] bestCentrality)
        {
            // [CLS] tokens of each word ... [SEP], cut to max_len like the Hugging Face tokenizer; right padding
            var rows = new List<List<int>>();
            var firsts = new List<List<(int pos, int word, int centrality)>>();
            foreach (var w in batch)
            {
                var ids = new List<int> { Tokenizer.Cls };
                var first = new List<(int, int, int)>();
                for (var k = 0; k < w.Words.Length; k++)
                {
                    var toks = wordTokens[w.Words[k]];
                    if (toks.Count == 0)
                        continue;
                    var room = Info.max_len - 1 - ids.Count;
                    if (room <= 0)
                        break;
                    first.Add((ids.Count, w.Words[k], w.Centrality[k]));
                    ids.AddRange(toks.Take(room));
                }
                ids.Add(Tokenizer.Sep);
                rows.Add(ids);
                firsts.Add(first);
            }
            var len = rows.Max(r => r.Count);
            var inputIds = new DenseTensor<long>(new[] { rows.Count, len });
            var mask = new DenseTensor<long>(new[] { rows.Count, len });
            for (var r = 0; r < rows.Count; r++)
                for (var p = 0; p < len; p++)
                {
                    inputIds[r, p] = p < rows[r].Count ? rows[r][p] : Tokenizer.Pad;
                    mask[r, p] = p < rows[r].Count ? 1 : 0;
                }
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("input_ids", inputIds),
                NamedOnnxValue.CreateFromTensor("attention_mask", mask),
            };
            using (var results = _session.Run(inputs))
            {
                var logits = results.First().AsTensor<float>();
                var nl = Info.num_labels;
                for (var r = 0; r < rows.Count; r++)
                    foreach (var (pos, word, c) in firsts[r])
                    {
                        if (best[word] != null && c <= bestCentrality[word])
                            continue;
                        bestCentrality[word] = c;
                        best[word] = Info.task == "comma"
                            ? new[] { logits[r, pos, 1] - logits[r, pos, 0] }
                            : Enumerable.Range(0, nl).Select(j => logits[r, pos, j]).ToArray();
                    }
            }
        }

        public void Dispose() => _session.Dispose();
    }
}
