using System;
using System.Drawing;
using System.Windows.Forms;

namespace PunctuationHelperPlugin
{
    /// <summary>
    /// Asks about one suggestion: the verse, with the word highlighted, the mark that would go struck out in
    /// red and the new mark in green; Yes / No / Cancel.
    /// </summary>
    internal class SuggestionDialog : Form
    {
        private static readonly Color Purple = Color.FromArgb(0x70, 0x30, 0xA0);
        private static Point? _lastLocation;

        public SuggestionDialog(string title, string question, string before, string word, string oldTrail, string newTrail,
                                string after, bool removesOldMark, bool certain, string reason, Font font, bool rightToLeft)
        {
            Text = title;
            FormBorderStyle = FormBorderStyle.Sizable;
            MinimizeBox = MaximizeBox = false;
            ShowInTaskbar = false;
            StartPosition = _lastLocation.HasValue ? FormStartPosition.Manual : FormStartPosition.CenterParent;
            if (_lastLocation.HasValue)
                Location = _lastLocation.Value;
            ClientSize = new Size(640, 300);
            MinimumSize = new Size(420, 240);
            KeyPreview = true;

            var layout = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 1, RowCount = 4, Padding = new Padding(10) };
            layout.RowStyles.Add(new RowStyle(SizeType.AutoSize));
            layout.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
            layout.RowStyles.Add(new RowStyle(SizeType.AutoSize));
            layout.RowStyles.Add(new RowStyle(SizeType.AutoSize));
            Controls.Add(layout);

            var questionLabel = new Label
            {
                Text = question, AutoSize = true, Font = new Font(SystemFonts.MessageBoxFont.FontFamily, 11f, FontStyle.Bold),
                Margin = new Padding(0, 0, 0, 8), UseMnemonic = false,
            };
            layout.Controls.Add(questionLabel);

            var box = new RichTextBox
            {
                Dock = DockStyle.Fill, ReadOnly = true, BackColor = SystemColors.Window, BorderStyle = BorderStyle.FixedSingle,
                Font = font ?? new Font(SystemFonts.MessageBoxFont.FontFamily, 14f), DetectUrls = false, TabStop = false,
                RightToLeft = rightToLeft ? RightToLeft.Yes : RightToLeft.No,
            };
            layout.Controls.Add(box);
            var baseFont = box.Font;
            void Add(string s, Color color, FontStyle style = FontStyle.Regular, Color? back = null)
            {
                if (string.IsNullOrEmpty(s))
                    return;
                box.SelectionStart = box.TextLength;
                box.SelectionLength = 0;
                box.SelectionColor = color;
                box.SelectionBackColor = back ?? box.BackColor;
                box.SelectionFont = new Font(baseFont, style);
                box.AppendText(s);
            }
            Add(before, Color.DimGray);
            Add(word, Color.Black, FontStyle.Bold, Color.FromArgb(0xFF, 0xF2, 0xA8));
            if (removesOldMark)
                Add(oldTrail.Trim(), Color.FromArgb(0xC0, 0, 0), FontStyle.Strikeout | FontStyle.Bold, Color.FromArgb(0xFF, 0xD6, 0xD6));
            if (!string.IsNullOrEmpty(newTrail.Trim()) && newTrail.Trim() != oldTrail.Trim())
                Add(newTrail, Color.FromArgb(0, 0x80, 0), FontStyle.Bold | FontStyle.Underline, Color.FromArgb(0xD8, 0xF5, 0xD8));
            else if (!removesOldMark)
                Add(oldTrail, Color.Black);
            Add(after, Color.DimGray);

            var reasonLabel = new Label
            {
                Text = (certain ? "" : "Less certain: ") + reason, AutoSize = true, ForeColor = certain ? SystemColors.ControlText : Purple,
                Margin = new Padding(0, 8, 0, 8), UseMnemonic = false,
            };
            layout.Controls.Add(reasonLabel);

            var buttons = new FlowLayoutPanel { FlowDirection = FlowDirection.RightToLeft, Dock = DockStyle.Fill, AutoSize = true };
            Button Make(string text, DialogResult result)
            {
                var b = new Button { Text = text, DialogResult = result, AutoSize = true, MinimumSize = new Size(90, 30) };
                buttons.Controls.Add(b);
                return b;
            }
            var cancel = Make("&Cancel", DialogResult.Cancel);
            Make("&No", DialogResult.No);
            var yes = Make("&Yes", DialogResult.Yes);
            layout.Controls.Add(buttons);
            AcceptButton = yes;
            CancelButton = cancel;
            ActiveControl = yes;

            // Y / N work without Alt too
            KeyDown += (s, e) =>
            {
                if (e.KeyCode == Keys.Y) { DialogResult = DialogResult.Yes; e.Handled = true; }
                else if (e.KeyCode == Keys.N) { DialogResult = DialogResult.No; e.Handled = true; }
            };
            FormClosing += (s, e) => _lastLocation = Location;
        }
    }
}
