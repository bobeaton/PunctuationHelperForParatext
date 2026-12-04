// ReSharper disable InconsistentNaming (names match model.json, written by python -m punctuation export)
namespace PunctuationModels
{
    /// <summary>model.json: what is needed to give the model its input the way training did.</summary>
    public class ModelInfo
    {
        public string task { get; set; }
        public int num_labels { get; set; }
        public int max_len { get; set; }
        public TokenizerInfo tokenizer { get; set; }
        public WindowInfo window { get; set; }
        public string ends { get; set; }

        public class TokenizerInfo
        {
            public int unk { get; set; }
            public int cls { get; set; }
            public int sep { get; set; }
            public int pad { get; set; }
            public string continuing_subword_prefix { get; set; }
            public int max_input_chars_per_word { get; set; }
        }

        public class WindowInfo
        {
            public int words { get; set; }
            public int stride { get; set; }
            public int max_words { get; set; }
        }
    }
}
