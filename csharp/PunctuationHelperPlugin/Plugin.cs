using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Windows.Forms;
using Microsoft.Win32;
using Paratext.PluginInterfaces;

namespace PunctuationHelperPlugin
{
    /// <summary>
    /// Tools > Punctuation Helper...: checks a chapter's punctuation against the project's punctuation models
    /// (trained and exported with python -m punctuation), one suggestion at a time.
    /// </summary>
    public class Plugin : IParatextStandalonePlugin
    {
        public const string PluginName = "Punctuation Helper";
        public const string HelpUrl = "https://github.com/bobeaton/PunctuationHelperForParatext#readme";
        public string Name => PluginName;
        public Version Version => new Version(0, 1);
        public string VersionString => Version.ToString();
        public string Publisher => "SIL";

        private static MainForm _mainWindow;

        public Plugin()
        {
            DependencyLoader.Register();
        }

        public IEnumerable<PluginMenuEntry> PluginMenuEntries
        {
            get { yield return new PluginMenuEntry($"&{PluginName}...", Run, PluginMenuLocation.ScrTextTools); }
        }

        public IDataFileMerger GetMerger(IPluginHost host, string dataIdentifier) => new DecisionsMerger();   // decisions.json is the only project data

        public string GetDescription(string locale) =>
            "Suggests punctuation (commas, sentence ends, question marks) for a chapter, one place at a time, " +
            "using punctuation models trained on the project's own books.";

        private void Run(IPluginHost host, IParatextChildState state)
        {
            Application.EnableVisualStyles();
            var shortName = state.Project?.ShortName ?? host.ActiveWindowState?.Project?.ShortName;
            var project = host.GetAllProjects().FirstOrDefault(p => p.ShortName == shortName);
            if (project == null)
            {
                MessageBox.Show("Open a Paratext project window and then choose this command from its Tools menu.", PluginName);
                return;
            }

            if (_mainWindow != null && !_mainWindow.IsDisposed)
            {
                if (_mainWindow.ProjectShortName == project.ShortName)
                {
                    _mainWindow.Activate();
                    return;
                }
                if (!_mainWindow.TryClose())
                    return;
            }

            // Paratext shows the menu in every project; only a project with models can use it
            var modelFolder = ModelLocation.For(project.ShortName);
            var problem = ModelLocation.Problem(modelFolder);
            if (problem != null)
            {
                var nl = Environment.NewLine;
                var answer = MessageBox.Show(Form.ActiveForm,
                    $"{project.ShortName} doesn't have punctuation models yet ({problem})." + nl + nl +
                    "The Punctuation Helper uses models trained on the project's own punctuated books, kept in " +
                    modelFolder + nl + nl +
                    "Would you like to read how to make them for this project (on GitHub)?",
                    PluginName, MessageBoxButtons.YesNo, MessageBoxIcon.Information);
                if (answer == DialogResult.Yes)
                {
                    try
                    {
                        System.Diagnostics.Process.Start(HelpUrl);
                    }
                    catch (Exception ex)
                    {
                        MessageBox.Show(Form.ActiveForm, $"Unable to open {HelpUrl}: {ex.Message}", PluginName);
                    }
                }
                return;
            }

            host.Log(this, "Starting " + PluginName + " with " + modelFolder);
            _mainWindow = new MainForm(host, this, project, modelFolder, state.VerseRef,
                                       verseRef => host.SetReferenceForSyncGroup(verseRef, state.SyncReferenceGroup));
            // owned by Paratext's main window: not modal, but always in front of Paratext (and never lost behind it)
            var owner = Form.ActiveForm ?? Application.OpenForms.Cast<Form>().FirstOrDefault(f => f.Visible);
            while (owner?.Owner != null)
                owner = owner.Owner;
            _mainWindow.ShowInTaskbar = owner == null;
            if (owner != null)
                _mainWindow.Show(owner);
            else
                _mainWindow.Show();
        }
    }

    /// <summary>
    /// Where a project's punctuation models are: (project folder)\local\PunctuationHelper. Paratext doesn't send/receive
    /// the "local" folder, and the models only fit the project whose books they were trained on, so that's the only place
    /// looked.
    /// </summary>
    internal static class ModelLocation
    {
        public static string ProjectsFolder
        {
            get
            {
                foreach (var view in new[] { RegistryView.Registry32, RegistryView.Registry64 })
                {
                    try
                    {
                        using (var hklm = RegistryKey.OpenBaseKey(RegistryHive.LocalMachine, view))
                        using (var key = hklm.OpenSubKey(@"SOFTWARE\Paratext\8"))
                        {
                            if (key?.GetValue("Settings_Directory") is string dir && Directory.Exists(dir))
                                return dir;
                        }
                    }
                    catch (Exception)
                    {
                        // try the next place
                    }
                }
                return @"C:\My Paratext 9 Projects";
            }
        }

        public static string ProjectFolder(string shortName)
        {
            var root = ProjectsFolder;
            var folder = Path.Combine(root, shortName);
            if (Directory.Exists(folder))
                return folder;
            // a project whose folder isn't named after it: look for <Name>shortName</Name> in its Settings.xml
            try
            {
                foreach (var dir in Directory.EnumerateDirectories(root))
                {
                    var settings = Path.Combine(dir, "Settings.xml");
                    if (File.Exists(settings) && File.ReadAllText(settings).Contains("<Name>" + shortName + "</Name>"))
                        return dir;
                }
            }
            catch (Exception)
            {
                // fall through
            }
            return folder;
        }

        public static string For(string shortName) => Path.Combine(ProjectFolder(shortName), "local", "PunctuationHelper");

        /// <summary>null if the folder has the models, otherwise what's wrong</summary>
        public static string Problem(string folder)
        {
            if (string.IsNullOrEmpty(folder) || !Directory.Exists(folder))
                return "there is no folder " + folder;
            foreach (var f in new[] { "punctuation.json", @"sentence\model.onnx", @"comma\model.onnx" })
                if (!File.Exists(Path.Combine(folder, f)))
                    return $"{f} is missing";
            return null;
        }
    }

    /// <summary>
    /// Paratext loads the plugin from its own folder, but doesn't look there for what the plugin needs:
    /// the managed assemblies are found here, and ONNX Runtime's native onnxruntime.dll is loaded from there
    /// before it is first used (so that its [DllImport]s find it).
    /// </summary>
    internal static class DependencyLoader
    {
        private static bool _registered;

        [DllImport("kernel32", CharSet = CharSet.Unicode, SetLastError = true)]
        private static extern IntPtr LoadLibrary(string path);

        public static string PluginFolder
        {
            get
            {
                var location = Assembly.GetExecutingAssembly().Location;
                return !string.IsNullOrEmpty(location)
                    ? Path.GetDirectoryName(location)
                    : Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "plugins", "PunctuationHelperForParatext");
            }
        }

        public static void Register()
        {
            if (_registered)
                return;
            _registered = true;
            AppDomain.CurrentDomain.AssemblyResolve += (sender, args) =>
            {
                var file = Path.Combine(PluginFolder, new AssemblyName(args.Name).Name + ".dll");
                return File.Exists(file) ? Assembly.LoadFrom(file) : null;
            };
        }

        private static bool _nativeLoaded;

        public static void LoadNative()
        {
            if (_nativeLoaded)
                return;
            var path = Path.Combine(PluginFolder, "onnxruntime.dll");
            if (LoadLibrary(path) == IntPtr.Zero)
                throw new DllNotFoundException($"Unable to load {path} (error {Marshal.GetLastWin32Error()})");
            _nativeLoaded = true;
        }
    }
}
