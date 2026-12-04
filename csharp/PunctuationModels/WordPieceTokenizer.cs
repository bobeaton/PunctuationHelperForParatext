using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Text.RegularExpressions;

namespace PunctuationModels
{
    /// <summary>
    /// BERT WordPiece tokenizer as used by IndicBERTv2 (no normalization; Hugging Face "Whitespace"
    /// pre-tokenizer, i.e. runs of word characters or runs of other non-space characters; then greedy
    /// longest-match-first sub-words with "##" continuation). Gives the same ids as the Hugging Face
    /// tokenizer, checked on every word of a Dogri project.
    /// </summary>
    public class WordPieceTokenizer
    {
        // Rust regex \w (used by the Hugging Face tokenizers) = Alphabetic + marks + digits + connectors +
        // join controls. .NET's \w lacks spacing marks (Mc, e.g. Devanagari vowel signs), so spell it out.
        private const string W = @"\p{L}\p{Nl}\p{M}\p{Nd}\p{Pc}‌‍";
        private static readonly Regex PreTokenizer = new Regex("[" + W + "]+|[^" + W + @"\s]+", RegexOptions.Compiled);

        private readonly Dictionary<string, int> _ids = new Dictionary<string, int>();
        private readonly string _prefix;
        private readonly int _maxChars;

        public int Unk { get; }
        public int Cls { get; }
        public int Sep { get; }
        public int Pad { get; }

        public WordPieceTokenizer(string vocabPath, ModelInfo.TokenizerInfo info)
        {
            var lines = File.ReadAllLines(vocabPath, Encoding.UTF8);
            for (var i = 0; i < lines.Length; i++)
                _ids[lines[i]] = i;
            _prefix = info.continuing_subword_prefix;
            _maxChars = info.max_input_chars_per_word;
            Unk = info.unk;
            Cls = info.cls;
            Sep = info.sep;
            Pad = info.pad;
        }

        /// <summary>The token ids of one word (no [CLS]/[SEP]); empty if the word has no characters.</summary>
        public List<int> Encode(string word)
        {
            var output = new List<int>();
            foreach (Match m in PreTokenizer.Matches(word))
            {
                var piece = m.Value;
                if (piece.Length > _maxChars)
                {
                    output.Add(Unk);
                    continue;
                }
                var sub = new List<int>();
                var start = 0;
                var bad = false;
                while (start < piece.Length)
                {
                    var end = piece.Length;
                    var cur = -1;
                    while (start < end)
                    {
                        var s = piece.Substring(start, end - start);
                        if (start > 0)
                            s = _prefix + s;
                        if (_ids.TryGetValue(s, out var id))
                        {
                            cur = id;
                            break;
                        }
                        end--;
                    }
                    if (cur < 0)
                    {
                        bad = true;
                        break;
                    }
                    sub.Add(cur);
                    start = end;
                }
                if (bad)
                    output.Add(Unk);
                else
                    output.AddRange(sub);
            }
            return output;
        }
    }
}
