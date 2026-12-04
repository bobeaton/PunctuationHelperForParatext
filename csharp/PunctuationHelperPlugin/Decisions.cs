using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using Paratext.PluginInterfaces;
using PunctuationCore;

namespace PunctuationHelperPlugin
{
    /// <summary>One answer to a suggestion (kept with the project, so it goes with Send/Receive)</summary>
    public class Decision
    {
        public string when { get; set; }
        public string user { get; set; }
        public string book { get; set; }
        public int chapter { get; set; }
        public string verse { get; set; }
        public int idx { get; set; }
        public string word { get; set; }
        public string current { get; set; }
        public string suggested { get; set; }
        public string level { get; set; }
        public double prob { get; set; }
        public string source { get; set; }
        public string answer { get; set; }      // yes / no

        public string Key => $"{book} {chapter}:{verse}:{idx} {word} {current}>{suggested}";
    }

    /// <summary>
    /// The answers given in this project (plugin data "decisions.json"). A suggestion answered No isn't asked
    /// again (as long as the word and its punctuation are still the same). The answers are also what the
    /// models can learn from next time.
    /// </summary>
    internal class DecisionStore
    {
        private const string DataId = "decisions.json";
        private readonly IProject _project;
        private readonly IPluginObject _plugin;
        private readonly List<Decision> _all = new List<Decision>();
        private readonly List<Decision> _unsaved = new List<Decision>();
        private HashSet<string> _rejected;

        public DecisionStore(IProject project, IPluginObject plugin)
        {
            _project = project;
            _plugin = plugin;
            Load();
        }

        private void Load()
        {
            _all.Clear();
            using (var reader = _project.GetPluginData(_plugin, DataId))
            {
                var json = reader?.ReadToEnd();
                _all.AddRange(Parse(json));
            }
            _rejected = new HashSet<string>(_all.Where(d => d.answer == "no").Select(d => d.Key));
        }

        internal const string Id = DataId;

        internal static List<Decision> Parse(string json) =>
            string.IsNullOrWhiteSpace(json) ? new List<Decision>() : JsonSerializer.Deserialize<List<Decision>>(json) ?? new List<Decision>();

        internal static string Serialize(List<Decision> all) =>
            JsonSerializer.Serialize(all, new JsonSerializerOptions { WriteIndented = true,
                Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping });

        public static Decision Make(string book, int chapter, Suggestion s, Marks marks, string answer, string user) => new Decision
        {
            when = DateTime.Now.ToString("s"), user = user, book = book, chapter = chapter, verse = s.Item.Verse, idx = s.Item.Idx,
            word = s.Item.Word, current = s.Current >= 0 ? marks.Name(s.Current) : "other", suggested = marks.Name(s.Suggested),
            level = s.Level, prob = Math.Round(s.Prob, 3), source = s.Source, answer = answer,
        };

        public bool WasRejected(Decision d) => _rejected.Contains(d.Key);

        public void Add(Decision d)
        {
            _unsaved.Add(d);
            if (d.answer == "no")
                _rejected.Add(d.Key);
        }

        /// <summary>Writes the new answers (with the ones already saved, e.g. by someone else and received since)</summary>
        public void Save(Action<string> log)
        {
            if (_unsaved.Count == 0)
                return;
            IWriteLock writeLock = null;
            try
            {
                writeLock = _project.RequestWriteLock(_plugin, l => l.Dispose(), DataId);
                if (writeLock == null)
                {
                    log("Unable to save the answers (no write lock for the project's plugin data)");
                    return;
                }
                var unsaved = _unsaved.ToList();
                Load();
                _all.AddRange(unsaved);
                var json = Serialize(_all);
                _project.PutPluginData(writeLock, _plugin, DataId, writer => writer.Write(json));
                _unsaved.Clear();
                _rejected.UnionWith(unsaved.Where(d => d.answer == "no").Select(d => d.Key));
            }
            catch (Exception ex)
            {
                log("Unable to save the answers: " + ex.Message);
            }
            finally
            {
                writeLock?.Dispose();
            }
        }
    }

    /// <summary>
    /// Send/Receive: decisions.json is only ever added to, so the merge is everyone's answers (once each, in time order).
    /// </summary>
    internal class DecisionsMerger : IDataFileMerger
    {
        public string Merge(string theirs, string mine, string parent)
        {
            if (theirs == null && mine == null)
                return null;
            var seen = new HashSet<string>();
            var all = DecisionStore.Parse(mine).Concat(DecisionStore.Parse(theirs))
                .Where(d => seen.Add(d.when + "|" + d.user + "|" + d.Key + "|" + d.answer))
                .OrderBy(d => d.when, StringComparer.Ordinal)
                .ToList();
            return DecisionStore.Serialize(all);
        }
    }
}
