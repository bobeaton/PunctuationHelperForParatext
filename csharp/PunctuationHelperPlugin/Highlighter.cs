using System;
using System.Collections.Generic;
using System.Drawing;
using System.Linq;
using System.Text.RegularExpressions;
using Paratext.PluginInterfaces;

namespace PunctuationHelperPlugin
{
    /// <summary>
    /// The place the check is asking about, which HighlightPlugin highlights in the project's text windows:
    /// the word (the n-th time it occurs in the verse) and, if the mark after it would go or change, that mark.
    /// </summary>
    internal static class Highlighter
    {
        public static string ProjectShortName { get; private set; }
        public static int BBBCCCVVV { get; private set; }
        public static string Word { get; private set; }
        public static int Occurrence { get; private set; }
        public static string Trail { get; private set; }
        public static bool StrikeTrail { get; private set; }

        public static event Action<string> Changed;

        public static void Set(string project, int bbbcccvvv, string word, int occurrence, string trail, bool strikeTrail)
        {
            var old = ProjectShortName;
            ProjectShortName = project;
            BBBCCCVVV = bbbcccvvv;
            Word = word;
            Occurrence = occurrence;
            Trail = trail;
            StrikeTrail = strikeTrail;
            if (old != null && old != project)
                Changed?.Invoke(old);
            Changed?.Invoke(project);
        }

        public static void Clear()
        {
            var old = ProjectShortName;
            if (old == null)
                return;
            ProjectShortName = null;
            Word = null;
            Changed?.Invoke(old);
        }

        /// <summary>Whole-word occurrences of word in text (not part of a longer word)</summary>
        public static List<Match> Occurrences(string text, string word) =>
            new Regex($@"(?<![\p{{L}}\p{{M}}\p{{N}}‌‍]){Regex.Escape(word)}(?![\p{{L}}\p{{M}}\p{{N}}‌‍])")
                .Matches(text).Cast<Match>().ToList();
    }

    /// <summary>
    /// Adds "Highlight what Punctuation Helper is asking about" to the View menu of Scripture text windows.
    /// Once it is turned on (Paratext remembers that), the word being asked about is highlighted.
    /// </summary>
    public class HighlightPlugin : IParatextScrTextAnnotationPlugin
    {
        public string Name => $"{Plugin.PluginName} highlighter";
        public string GetDescription(string locale) => $"Highlights the place {Plugin.PluginName} is asking about.";
        public Version Version => new Version(0, 1);
        public string VersionString => Version.ToString();
        public string Publisher => "SIL";

        public IEnumerable<PluginAnnotationMenuEntry> PluginAnnotationMenuEntries
        {
            get
            {
                yield return new PluginAnnotationMenuEntry($"Highlight what {Plugin.PluginName} is asking about",
                                                           project => new AnnotationSource(project?.ShortName));
            }
        }

        // The highlighter keeps no data, but Paratext can ask any plugin in this assembly for the merger of the
        // assembly's data (decisions.json): throwing here showed "A plugin failed to handle a problem that it caused".
        public IDataFileMerger GetMerger(IPluginHost host, string dataIdentifier) => new DecisionsMerger();

        private sealed class AnnotationSource : IPluginAnnotationSource
        {
            private const string WordStyle = "punctuation-helper-word";
            private const string RemoveStyle = "punctuation-helper-remove";
            private readonly string _project;

            public AnnotationSource(string project)
            {
                _project = project;
                Highlighter.Changed += changed =>
                {
                    if (changed == _project)
                        AnnotationsChanged?.Invoke(this, EventArgs.Empty);
                };
            }

            public event EventHandler AnnotationsChanged;
            public bool MaintainSelectionsOnWordBoundaries => false;

            public IReadOnlyList<AnnotationStyle> GetStyleInfo(double zoom) => new[]
            {
                new AnnotationStyle(WordStyle, "background-color: #fff2a8; border-bottom: 2px solid #b8860b;"),
                new AnnotationStyle(RemoveStyle, "background-color: #ffd6d6; color: #c00000; text-decoration: line-through;"),
            };

            public IReadOnlyList<IPluginAnnotation> GetAnnotations(IVerseRef verseRef, string verseUsfm)
            {
                var none = new IPluginAnnotation[0];
                var word = Highlighter.Word;
                if (string.IsNullOrEmpty(word) || verseRef == null || verseUsfm == null || _project != Highlighter.ProjectShortName ||
                    verseRef.BBBCCCVVV != Highlighter.BBBCCCVVV)
                    return none;

                var matches = Highlighter.Occurrences(verseUsfm, word);
                if (Highlighter.Occurrence >= matches.Count)
                    return none;
                var m = matches[Highlighter.Occurrence];
                var output = new List<IPluginAnnotation> { Make(verseUsfm, verseRef, m.Index, m.Length, WordStyle) };
                var trail = Highlighter.Trail;
                var end = m.Index + m.Length;
                if (Highlighter.StrikeTrail && !string.IsNullOrEmpty(trail) &&
                    string.CompareOrdinal(verseUsfm, end, trail, 0, trail.Length) == 0)
                    output.Add(Make(verseUsfm, verseRef, end, trail.Length, RemoveStyle));
                return output;
            }

            private static IPluginAnnotation Make(string usfm, IVerseRef verseRef, int index, int length, string style) =>
                new Annotation(new TextSelection(usfm.Substring(index, length), usfm.Substring(0, index),
                                                 usfm.Substring(index + length), verseRef, index), style);

            private sealed class Annotation : IPluginAnnotation
            {
                public Annotation(IScriptureTextSelection selection, string style)
                {
                    ScriptureSelection = selection;
                    StyleName = style;
                }

                public IScriptureTextSelection ScriptureSelection { get; }
                public string StyleName { get; }
                public string Icon => null;
                public string IconToolTipText => null;
                public bool Click(MouseButton button, bool onIcon, Point location) => false;
            }

            private sealed class TextSelection : IScriptureTextSelection
            {
                public TextSelection(string selectedText, string before, string after, IVerseRef verseRef, int offset)
                {
                    SelectedText = selectedText;
                    BeforeContext = before;
                    AfterContext = after;
                    VerseRefStart = VerseRefEnd = verseRef;
                    Offset = offset;
                }

                public IVerseRef VerseRefStart { get; }
                public IVerseRef VerseRefEnd { get; }
                public string SelectedText { get; }
                public int Offset { get; }
                public string BeforeContext { get; }
                public string AfterContext { get; }

                public bool Equals(ISelection other) =>
                    other is IScriptureTextSelection s && s.VerseRefStart?.BBBCCCVVV == VerseRefStart?.BBBCCCVVV &&
                    s.Offset == Offset && s.SelectedText == SelectedText;
            }
        }
    }
}
