using System;
using System.Collections.Generic;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using System.Threading.Tasks;
using System.Windows.Forms;
using Paratext.PluginInterfaces;
using PunctuationCore;

namespace PunctuationHelperPlugin
{
    /// <summary>
    /// The tool window: the project's model folder, "Check Current Chapter for Punctuation", "Check from Current
    /// Verse" (which goes on to the next chapters if wanted) and whether to include the less certain suggestions.
    /// </summary>
    internal class MainForm : Form
    {
        private readonly IPluginHost _host;
        private readonly IPluginObject _plugin;
        private readonly IProject _project;
        private readonly Action<IVerseRef> _setSyncReference;
        private IVerseRef _verseRef;
        private Suggester _suggester;
        private DecisionStore _decisions;
        private bool _busy;
        private Font _projectFont;

        private readonly Label _modelLabel;
        private readonly Label _verseLabel;
        private readonly CheckBox _includeReview;
        private readonly Button _checkChapter, _checkFromVerse;
        private readonly TextBox _status;

        public string ProjectShortName => _project.ShortName;

        public MainForm(IPluginHost host, IPluginObject plugin, IProject project, string modelFolder, IVerseRef verseRef, Action<IVerseRef> setSyncReference)
        {
            _host = host;
            _plugin = plugin;
            _project = project;
            _setSyncReference = setSyncReference;
            _modelFolder = modelFolder;

            Text = $"{Plugin.PluginName} — {project.ShortName}";
            ClientSize = new Size(460, 330);
            MinimumSize = new Size(380, 300);
            StartPosition = FormStartPosition.CenterScreen;
            Font = SystemFonts.MessageBoxFont;

            var layout = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 2, Padding = new Padding(10) };
            layout.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
            layout.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
            Controls.Add(layout);

            _modelLabel = new Label { AutoSize = true, Anchor = AnchorStyles.Left, UseMnemonic = false, MaximumSize = new Size(430, 0) };
            layout.Controls.Add(_modelLabel, 0, 0);
            layout.SetColumnSpan(_modelLabel, 2);

            _includeReview = new CheckBox { Text = "&Include less certain suggestions", AutoSize = true, Checked = false };
            layout.Controls.Add(_includeReview, 0, 1);
            layout.SetColumnSpan(_includeReview, 2);

            _checkChapter = new Button { Text = "Check Current &Chapter for Punctuation", Dock = DockStyle.Fill, Height = 34 };
            _checkChapter.Click += async (s, e) => await RunCheck(fromCurrentVerse: false);
            layout.Controls.Add(_checkChapter, 0, 2);
            layout.SetColumnSpan(_checkChapter, 2);

            _checkFromVerse = new Button { Text = "Check from Current &Verse", Dock = DockStyle.Fill, Height = 34 };
            _checkFromVerse.Click += async (s, e) => await RunCheck(fromCurrentVerse: true);
            layout.Controls.Add(_checkFromVerse, 0, 3);
            layout.SetColumnSpan(_checkFromVerse, 2);

            _verseLabel = new Label { AutoSize = true, Margin = new Padding(3, 6, 3, 6) };
            layout.Controls.Add(_verseLabel, 0, 4);
            layout.SetColumnSpan(_verseLabel, 2);

            _status = new TextBox { Multiline = true, ReadOnly = true, Dock = DockStyle.Fill, ScrollBars = ScrollBars.Vertical, TabStop = false };
            layout.Controls.Add(_status, 0, 5);
            layout.SetColumnSpan(_status, 2);
            layout.RowStyles.Add(new RowStyle(SizeType.AutoSize));
            layout.RowStyles.Add(new RowStyle(SizeType.AutoSize));
            layout.RowStyles.Add(new RowStyle(SizeType.AutoSize));
            layout.RowStyles.Add(new RowStyle(SizeType.AutoSize));
            layout.RowStyles.Add(new RowStyle(SizeType.AutoSize));
            layout.RowStyles.Add(new RowStyle(SizeType.Percent, 100));

            SetVerseRef(verseRef);
            _host.VerseRefChanged += Host_VerseRefChanged;
            FormClosing += MainForm_FormClosing;
            ShowModelFolder();
            UpdateButtons();
        }

        /// <summary>the project's models: always (project folder)\local\PunctuationHelper, see <see cref="ModelLocation"/></summary>
        private readonly string _modelFolder;

        private void ShowModelFolder()
        {
            var problem = ModelLocation.Problem(_modelFolder);
            _modelLabel.Text = "Models: " + (problem ?? _modelFolder);
            _modelLabel.ForeColor = problem == null ? SystemColors.ControlText : Color.FromArgb(0xC0, 0, 0);
        }

        private void Host_VerseRefChanged(IPluginHost sender, IVerseRef newReference, SyncReferenceGroup group)
        {
            if (!_busy)     // while checking, it's us moving Paratext around
                SetVerseRef(newReference);
        }

        private void SetVerseRef(IVerseRef verseRef)
        {
            _verseRef = verseRef?.RepresentsMultipleVerses == true ? verseRef.AllVerses.First() : verseRef;
            _verseLabel.Text = _verseRef == null ? "" : $"Current verse: {_verseRef}";
        }

        private void UpdateButtons()
        {
            var ready = ModelLocation.Problem(_modelFolder) == null;
            _checkChapter.Enabled = _checkFromVerse.Enabled = ready && !_busy && _verseRef != null;
            _includeReview.Enabled = !_busy;
        }

        private void Status(string s)
        {
            _status.AppendText((_status.TextLength > 0 ? Environment.NewLine : "") + s);
            _status.Refresh();
        }

        public bool TryClose()
        {
            if (_busy)
                return false;
            Close();
            return true;
        }

        private void MainForm_FormClosing(object sender, FormClosingEventArgs e)
        {
            if (_busy)
            {
                e.Cancel = true;    // Cancel the check first (in the question window)
                return;
            }
            _host.VerseRefChanged -= Host_VerseRefChanged;
            Highlighter.Clear();
            _suggester?.Dispose();
            _suggester = null;
        }

        private Font ProjectFont()
        {
            try
            {
                var font = _project.Language?.Font;
                if (font != null)
                    return new Font(font.FontFamily, Math.Max(14f, font.Size));
            }
            catch (Exception ex)
            {
                _host.Log(_plugin, "Unable to use the project font: " + ex.Message);
            }
            return null;
        }

        private enum Outcome { Done, Cancelled, Stopped }

        private async Task RunCheck(bool fromCurrentVerse)
        {
            if (_busy || _verseRef == null)
                return;
            _busy = true;
            UpdateButtons();
            _status.Clear();
            try
            {
                if (_suggester == null)
                {
                    Status("Loading the punctuation models (the first time only)...");
                    var folder = _modelFolder;
                    _suggester = await Task.Run(() =>
                    {
                        DependencyLoader.LoadNative();
                        return new Suggester(folder);
                    });
                }
                _decisions = _decisions ?? new DecisionStore(_project, _plugin);
                _projectFont = _projectFont ?? ProjectFont();

                var reference = _verseRef;
                var minVerse = fromCurrentVerse ? reference.VerseNum : 0;
                while (true)
                {
                    var outcome = await CheckChapter(reference, minVerse);
                    _decisions.Save(Status);
                    if (outcome != Outcome.Done || !fromCurrentVerse)
                        break;
                    var next = reference.GetNextChapter(_project);
                    if (next == null || next.BookNum != reference.BookNum)
                    {
                        Status($"That was the last chapter of {reference.BookCode}.");
                        break;
                    }
                    if (MessageBox.Show(this, $"Go on to {next.BookCode} {next.ChapterNum}?", Plugin.PluginName,
                                        MessageBoxButtons.YesNo, MessageBoxIcon.Question) != DialogResult.Yes)
                        break;
                    reference = next;
                    minVerse = 0;
                    _setSyncReference(next);
                }
            }
            catch (Exception ex)
            {
                _host.Log(_plugin, "Punctuation Helper: " + ex);
                Status("Stopped because of an error: " + ex.Message);
                MessageBox.Show(this, "Checking stopped because of an error:" + Environment.NewLine + ex.Message, Plugin.PluginName);
            }
            finally
            {
                Highlighter.Clear();
                _busy = false;
                UpdateButtons();
            }
        }

        /// <summary>Verse number -> a reference to it (from Paratext's tokens of the chapter)</summary>
        private Dictionary<int, IVerseRef> VerseRefs(int book, int chapter)
        {
            var output = new Dictionary<int, IVerseRef>();
            foreach (var t in _project.GetUSFMTokens(book, chapter) ?? Enumerable.Empty<IUSFMToken>())
            {
                var v = t.VerseRef;
                if (v != null && v.ChapterNum == chapter && !output.ContainsKey(v.VerseNum))
                    output[v.VerseNum] = v;
            }
            return output;
        }

        private static int Occurrence(string chapterText, Item it)
        {
            var marker = new Regex($@"\\v\s+{Regex.Escape(it.Verse)}(?=\s)").Match(chapterText);
            var start = marker.Success && marker.Index < it.Cs ? marker.Index : 0;
            return Highlighter.Occurrences(chapterText.Substring(start, it.Cs - start), it.Word).Count;
        }

        private async Task<Outcome> CheckChapter(IVerseRef reference, int minVerse)
        {
            int book = reference.BookNum, chapter = reference.ChapterNum;
            var name = $"{reference.BookCode} {chapter}";
            var text = _project.GetUSFM(book, chapter);
            if (string.IsNullOrWhiteSpace(text))
            {
                Status($"{name} has no text.");
                return Outcome.Done;
            }

            Status($"Looking at {name}" + (minVerse > 1 ? $" from verse {minVerse}" : "") + "...");
            var suggester = _suggester;
            var all = await Task.Run(() => suggester.Suggest(text));
            var marks = suggester.Marks;
            var include = _includeReview.Checked;
            var todo = all.Where(s => (s.Certain || include) && Usfm.VerseNumber(s.Item.Verse) >= minVerse).ToList();
            var user = _host.UserInfo?.Name;
            var skippedNo = todo.Count(s => _decisions.WasRejected(DecisionStore.Make(reference.BookCode, chapter, s, marks, "no", user)));
            todo = todo.Where(s => !_decisions.WasRejected(DecisionStore.Make(reference.BookCode, chapter, s, marks, "no", user))).ToList();
            var hidden = all.Count(s => !s.Certain && !include && Usfm.VerseNumber(s.Item.Verse) >= minVerse);
            Status($"{todo.Count} suggestion(s)" + (hidden > 0 ? $" (and {hidden} less certain ones, not included)" : "") +
                   (skippedNo > 0 ? $"; {skippedNo} answered No before, not asked again" : "") + ".");

            var refs = VerseRefs(book, chapter);
            int asked = 0, changed = 0, notThere = 0;
            foreach (var s in todo)
            {
                // the chapter as it is now (with the earlier changes)
                var now = _project.GetUSFM(book, chapter);
                var items = suggester.Items(now);
                var it = items.FirstOrDefault(x => x.Verse == s.Item.Verse && x.Idx == s.Item.Idx);
                if (it == null || it.Word != s.Item.Word || it.Label4 != s.Current)
                {
                    notThere++;
                    continue;
                }

                var verseNum = Usfm.VerseNumber(s.Item.Verse);
                if (refs.TryGetValue(verseNum, out var vref))
                {
                    _setSyncReference(vref);
                    var rawTrail = now.Substring(it.Ce, it.Te - it.Ce);
                    var lastMark = rawTrail.LastIndexOfAny(marks.All.ToCharArray());
                    Highlighter.Set(_project.ShortName, vref.BBBCCCVVV, it.Word, Occurrence(now, it),
                                    lastMark >= 0 ? rawTrail.Substring(0, lastMark + 1) : "", s.Current > 0);
                }

                var (before, word, oldTrail, newTrail, after) = ChapterEditor.Context(items, s, marks);
                var oldMarks = new string(oldTrail.Where(c => marks.All.IndexOf(c) >= 0).ToArray());
                var newMark = marks.Insert[s.Suggested];
                var question = s.Suggested == 0 ? $"Remove “{oldMarks}” after “{it.Word}”?"
                             : oldMarks.Length == 0 ? $"Add “{newMark}” after “{it.Word}”?"
                             : $"Change “{oldMarks}” to “{newMark}” after “{it.Word}”?";
                asked++;
                DialogResult answer;
                using (var dialog = new SuggestionDialog($"{Plugin.PluginName} — {name}:{s.Item.Verse}", question, before, word, oldTrail,
                                                         newTrail, after, oldMarks.Length > 0, s.Certain, s.Reason, _projectFont,
                                                         _project.Language?.IsRtoL ?? false))
                    answer = dialog.ShowDialog(this);

                if (answer == DialogResult.Cancel)
                {
                    Status($"Stopped at {name}:{s.Item.Verse}: {changed} change(s) made.");
                    SetVerseRef(vref ?? reference);
                    return Outcome.Cancelled;
                }
                if (answer == DialogResult.No)
                {
                    _decisions.Add(DecisionStore.Make(reference.BookCode, chapter, s, marks, "no", user));
                    continue;
                }

                var problem = Write(book, chapter, s, marks);
                if (problem == "stop")
                    return Outcome.Stopped;
                if (problem != null)
                {
                    MessageBox.Show(this, $"{name}:{s.Item.Verse} wasn't changed: {problem}.", Plugin.PluginName);
                    continue;
                }
                changed++;
                _decisions.Add(DecisionStore.Make(reference.BookCode, chapter, s, marks, "yes", user));
            }
            Status($"Finished {name}: {asked} asked, {changed} changed" +
                   (notThere > 0 ? $" ({notThere} skipped because the text there had changed)" : "") + ".");
            return Outcome.Done;
        }

        /// <summary>Makes the change in Paratext: null if it worked, "stop" if no more changes can be made, or why not</summary>
        private string Write(int book, int chapter, Suggestion s, Marks marks)
        {
            IWriteLock writeLock = null;
            try
            {
                writeLock = _project.RequestWriteLock(_plugin, l => l.Dispose(), book, chapter);
                if (writeLock == null)
                {
                    MessageBox.Show(this, $"You can't edit chapter {chapter} of this book in {_project.ShortName}, so nothing can be changed.",
                                    Plugin.PluginName);
                    return "stop";
                }
                // getting the lock may have saved the user's own changes, so start from the text as it is now
                var text = _project.GetUSFM(book, chapter);
                var updated = ChapterEditor.Apply(text, s, marks, out var problem);
                if (updated == null)
                    return problem;
                _project.PutUSFM(writeLock, updated, book);
                return null;
            }
            catch (Exception ex)
            {
                _host.Log(_plugin, "Punctuation Helper: writing: " + ex);
                return ex.Message;
            }
            finally
            {
                writeLock?.Dispose();
            }
        }
    }
}
