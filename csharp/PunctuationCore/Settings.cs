// ReSharper disable InconsistentNaming (names match punctuation.json, written by python -m punctuation export)
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Text.Json;

namespace PunctuationCore
{
    /// <summary>punctuation.json: the project's marks, rules and calibration</summary>
    public class Settings
    {
        public string project { get; set; }
        public string base_model { get; set; }
        public MarkSettings marks { get; set; }
        public InsertSettings insert { get; set; }
        public string word_punctuation { get; set; }
        public string ignore_chars { get; set; }
        public List<Rule> rules { get; set; } = new List<Rule>();
        public Calibration calibration { get; set; }

        public static Settings Load(string path) =>
            JsonSerializer.Deserialize<Settings>(File.ReadAllText(path, Encoding.UTF8));

        public class MarkSettings
        {
            public string sentence { get; set; }
            public string question { get; set; }
            public string comma { get; set; }
            public string other { get; set; }
        }

        public class InsertSettings
        {
            public string sentence { get; set; }
            public string question { get; set; }
            public string comma { get; set; }
        }

        public class Rule
        {
            public string type { get; set; }                // comma_after / no_comma_before
            public List<string> words { get; set; } = new List<string>();
            public List<string> unless_next { get; set; } = new List<string>();
            public List<string> unless_after { get; set; } = new List<string>();
            public string reason { get; set; }
        }

        public class Calibration
        {
            public SentenceCalibration sentence { get; set; }
            public CommaCalibration comma { get; set; }
        }

        public class SentenceCalibration
        {
            public double[][] coef { get; set; }            // 4 classes x (4 logits + verse end)
            public double[] intercept { get; set; }
            public Dictionary<string, Threshold> thr { get; set; }   // "class_verseEnd"
        }

        public class Threshold
        {
            public double certain { get; set; }
            public double review { get; set; }
        }

        public class CommaCalibration
        {
            public double[] coef { get; set; }              // logit, verse end
            public double intercept { get; set; }
            public double certain { get; set; }
            public double review { get; set; }
            public double remove_review { get; set; }
            public double remove_certain { get; set; }
        }
    }
}
