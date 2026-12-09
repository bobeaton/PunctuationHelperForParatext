# Punctuation Helper for Paratext

Learns how a Paratext project punctuates, from books you choose, and then suggests punctuation where it
is missing or inconsistent: commas, sentence ends and question marks. It was built for a Dogri project whose
draft text came from speech recognition and so had almost no punctuation, but it works on any Paratext
project whose language the base model knows.

What you get:

- **A Paratext plugin** (Tools > Punctuation Helper) that goes through a chapter's suggestions one at a
  time inside Paratext: you answer Yes / No / Cancel, and Paratext makes the change like any other edit.
  It runs the models itself, on an ordinary computer, so translators need no Python. See
  [step 4](#4-the-paratext-plugin).
- **Suggestions** for any book or chapters, each marked *certain* or *review* (less certain), with the
  reason ("sentence model: । (84%)", "comma after a vocative"), as a spreadsheet.
- Optionally, **automatic writing** of the certain suggestions into a book, and **helper pages** (offline web
  pages for reviewing a whole chapter at once); see [step 5](#5-other-ways-to-use-the-suggestions-optional).

> **Languages.** The default base model, [IndicBERTv2](https://huggingface.co/ai4bharat/IndicBERTv2-MLM-only),
> covers 23 Indian languages. Any Hugging Face model that supports token classification can be named in
> the settings instead (for example `xlm-roberta-base` for ~100 languages, or Glot500 for ~500). Only
> IndicBERTv2 has been tested so far.
>
> IndicBERT v3 (`ai4bharat/IndicBERT-v3-270M`) also works: set `"base_model"` to it and
> `"trust_remote_code": true`. In cross-validation on one Dogri project it was no more accurate than v2
> (68% vs 69% of commas found at 85% precision; fewer sentence ends inside verses found), about 1.7x
> slower on a CPU, and nearly filled an 8 GB GPU while training, so v2 stays the default. Unlike v2, v3
> requires a Hugging Face account: sign in on its model page and accept its terms, create an access token
> (Settings > Access Tokens, "Read" is enough), then run `hf auth login` in the terminal and paste the token.

---

## How it works

Two models are fine-tuned on the books you choose:

1. **Sentence model:** from the bare words (all punctuation removed), predicts what follows each word:
   nothing, a comma, a sentence end, or a question mark.
2. **Comma model:** from the text with its sentence punctuation but no commas, predicts a comma after each
   word. It is more accurate for commas because it sees where the sentences end.

Both are tested by **cross-validation**: the models are trained 5 times, each time without a fifth of the
chapters, and predict the chapters they did not see. Those predictions set the thresholds: a suggestion is
*certain* when suggestions that strong were right at least 85% of the time, and *review* at a lower bar.

On the Dogri project (about 330,000 words of training text), with correct sentence punctuation the comma
model found 69% of the translator's commas at 85% precision.

---

## Setup

These steps are for Windows and assume no programming experience. You will type (or paste) a few commands
into a *terminal*, a window where you run commands by typing them. Each command below is in a grey box: copy
it, paste it into the terminal (right-click or Ctrl+V), and press Enter.

### What you need

- A 64-bit Windows 10 or 11 computer with at least 8 GB of memory (16 GB is better) and about 10 GB of free
  disk space, and an internet connection for the first setup and the first training.
- **A GPU is optional.** Training is much faster with an NVIDIA graphics card (GPU; 8 GB of GPU memory was
  enough), but it also works on an ordinary computer, just slowly. Training time grows with the number of
  words of training text. Rough times for everything (`cv` runs for both models, then the final models):

  | training text | laptop NVIDIA GPU | no GPU |
  |---|---|---|
  | one Gospel (about 15,000 words) | under 10 minutes | about 1 hour |
  | 330,000 words (the Dogri project) | about 1 hour | about 18 hours (leave it running overnight) |

  The times without a GPU are estimates from measured training steps, not full runs. Making suggestions, and
  the Paratext plugin, need no GPU (a few seconds per chapter).
- **Enough punctuated text.** The models learn from the project's own punctuated books, so there needs to be
  enough carefully punctuated text. 330,000 words gave the accuracy above; less text gives fewer and weaker
  suggestions. The `cv` step measures how well it works on your own text, so a small project can simply try
  it and look at that number before relying on the suggestions.

### Step A. Install the programs (once per computer)

1. **Visual Studio Code** (a free editor with a built-in terminal, which makes the rest easier): from
   [code.visualstudio.com](https://code.visualstudio.com/), accept the defaults. Start it, click the
   Extensions icon on the left (four small squares, or Ctrl+Shift+X), search for **Python** and install the
   one from Microsoft.
2. **Git and Python.** In Visual Studio Code, open a terminal (menu **Terminal > New Terminal**; a panel
   opens at the bottom) and run:

   ```
   winget install Git.Git Python.Python.3.12
   ```

   If that works, go on to step 3. If `winget` isn't recognized or fails, install them from their websites
   instead:
   - **Git**: from [git-scm.com/download/win](https://git-scm.com/download/win), run the installer and
     accept all the defaults.
   - **Python 3.12**: from [python.org/downloads/windows](https://www.python.org/downloads/windows/), take
     the latest 3.12 "Windows installer (64-bit)". On the installer's first screen, **tick "Add python.exe
     to PATH"** at the bottom, then click "Install Now".
3. **Close Visual Studio Code and start it again**, so that it finds Git and Python.

### Step B. Get this repository (once)

In Visual Studio Code:

1. Press Ctrl+Shift+P, type `Git: Clone` and press Enter. (If there's no such command, Visual Studio Code
   hasn't found Git yet: close it and start it again.)
2. Paste `https://github.com/bobeaton/PunctuationHelperForParatext.git` into the box at the top and press
   Enter. (Don't choose "Clone from GitHub" in the list below it unless you have a GitHub account to log in
   with.)
3. Choose a folder to put it in (for example `C:\vscode`). It is copied into a new
   `PunctuationHelperForParatext` folder there.
4. Click **Open** when asked, and **Yes, I trust the authors** if asked.

To get later updates: the Source Control icon on the left (or Ctrl+Shift+G), then the **...** menu > **Pull**.

### Step C. Make a Python environment for this repository (once)

An *environment* keeps what this repository installs separate from the rest of the computer. With the
`PunctuationHelperForParatext` folder open in Visual Studio Code, open a terminal (**Terminal > New
Terminal**). Its line ends in `PunctuationHelperForParatext>`. Check which Python it finds:

```
python --version
```

**If it says `Python 3.12...`** (or 3.11 or newer), make the environment with:

```
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Then press Ctrl+Shift+P, type `Python: Select Interpreter`, and choose the one with `.venv` in it.

**If it says Python can't be found, or shows an older version** than the one you installed in step A
(for example 3.9), let Visual Studio Code make the environment with the right Python:

1. Press Ctrl+Shift+P, type `Python: Create Environment...` and press Enter.
2. Choose **Venv** ("Creates a '.venv' virtual environment in the current workspace").
3. Choose the Python you installed in step A (e.g. Python 3.12.10).
4. If it asks you to "Select dependencies to install", just click **OK** without ticking
   `requirements.txt`: PyTorch has to be installed first (step D).
5. When it's done, open a new terminal (**Terminal > New Terminal**). It should look like:

   ```
   PS C:\vscode\PunctuationHelperForParatext> & c:/vscode/PunctuationHelperForParatext/.venv/Scripts/Activate.ps1
   (.venv) PS C:\vscode\PunctuationHelperForParatext>
   ```

Either way, the terminal's line now starts with `(.venv)`, and from now on Visual Studio Code starts each
new terminal that way. If instead you get a red message that "running scripts is disabled on this system",
run this once, then open a new terminal:

```
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### Step D. Install PyTorch and the rest (once)

First, to find out if the computer has an NVIDIA GPU, execute this command in the Terminal:

```
nvidia-smi
```

- **If it prints a table** (with the card's name, and "CUDA Version" at the top right), you have one.
  Install the GPU version of PyTorch (about 3 GB to download):

  ```
  pip install torch --index-url https://download.pytorch.org/whl/cu128
  ```

  `cu128` means CUDA 12.8. Use it whenever the "CUDA Version" shown is 12.8 **or higher**, e.g. 13.0 or
  13.3. That number is the newest CUDA the NVIDIA driver can run, and newer drivers run older CUDA too.
  PyTorch is only published for some CUDA versions, so a command with your own number (such as `cu133`)
  fails with "No matching distribution found". (`cu128` is what the Dogri project's models were trained
  with.) If yours shows a number lower than 12.8, update the NVIDIA driver (from nvidia.com, or the NVIDIA
  app), or choose an older CUDA version on [pytorch.org](https://pytorch.org/get-started/locally/) and use
  the command it shows.
- **If it says `nvidia-smi` is not recognized**, there is no NVIDIA GPU. Install the CPU version (about
  200 MB):

  ```
  pip install torch --index-url https://download.pytorch.org/whl/cpu
  ```

Then install everything else:

```
pip install -r requirements.txt
```

To check that it all works, execute the commands:

```
python -c "import torch; print('GPU' if torch.cuda.is_available() else 'no GPU (CPU only)')"
python -m pytest -q
```

The first line says whether PyTorch will use the GPU (if you have one and it says "no GPU", the CPU version
of PyTorch got installed: run the `cu128` command again with `--force-reinstall` added). The second runs
the repository's tests; it should end with something like `9 passed, 1 skipped` (the skipped test needs
Node.js, which only developers of the helper pages need; you can ignore it).

The base model (IndicBERTv2, about 1 GB) is downloaded automatically from Hugging Face the first time you
train. No Hugging Face account is needed for it. Training prints some messages you can ignore: a warning
about "unauthenticated requests" (no account), a "LOAD REPORT" table listing keys as UNEXPECTED and MISSING
(normal: the base model's word-prediction layer is replaced by the punctuation layer being trained), and on
Windows a warning about symlinks.

If a cross-validation run (`--mode cv`) stops partway (for example because the internet connection dropped),
run the same command again: it keeps the folds that finished and continues with the next one.

### Each time you come back

Open Visual Studio Code (it reopens the folder), then **Terminal > New Terminal**. Check that the line starts
with `(.venv)`; if not, run `.venv\Scripts\Activate.ps1`. Then carry on with the commands below.

---

## 1. Describe the project

The settings for a project go in a settings file, e.g. `abc.json`, where `abc` might be the Paratext
project's short name, the language name or its ISO code. The easiest way to write it is the setup window:

```
python -m punctuation setup
```

Its tabs, from left to right:

1. **Project**: choose the Paratext project from the list (or Browse to its folder), and check the settings
   name, the work folder and the contact name.
2. **Training books**: select books by clicking them, as in Paratext's own book dialogs (grey books aren't
   in the project). The line below the list shows the selection the way the settings file writes it
   (e.g. `GEN EXO RUT MAT-REV`), and you can edit it to add chapters or repeats (`GEN EXO 1-20 RUT
   MAT-REV XXA 1-12 x3`, see *Choosing books* below). It also shows how many words are selected, and
   **Book statistics** shows the commas and sentence ends per 100 words of each book. Click **Evaluate**
   on the left to choose the `evaluate` chapters the same way.
3. **Punctuation**: the marks (the defaults suit Devanagari scripts with the danda). **Show the punctuation
   in the training books** lists every punctuation character in them with its count.
4. **Rules** and 5. **Advanced**: see below; these rarely need changing.
6. **Train and install**: does sections 2 and 4 for you. It lists four steps, each with ✓ (up to date),
   ● (needs doing, and why) or – (not possible yet):
   - **Train the models**: the cross-validation runs, calibrate and the final models. It works out what's
     needed: e.g. after a change of training books everything (the old results are moved into an `old-<date>`
     folder in the work folder first), if the final models are missing only those, and if the training was
     stopped it carries on where it stopped.
   - **Run calibrate**: after changing the precision, removal or "Comma review from" settings (or acting on a
     `calibrate` SUGGESTION). It takes seconds; no retraining.
   - **Install on this computer** and **Make the zip for other computers**: prepare the models for the plugin
     (`export`; only the settings file when just the rules, marks or thresholds changed) and then `install` or
     `package`.

   The output appears in the window as it runs (and in `run_log.txt` in the work folder); **Stop** stops it.
   Each button saves the settings first.

**Save** writes `abc.json` and `train-abc.ps1` (the training commands of [section 2](#2-train)) into the
`PunctuationHelperForParatext` folder. To change the settings later, run `python -m punctuation setup
--config abc.json` (or use **Open existing settings...** on the first tab) and Save again.

You can also write the file by hand: copy `examples/config.example.json` into the
`PunctuationHelperForParatext` folder with a name of your own and edit it. The settings are:

| Setting | Meaning |
|---|---|
| `project` | the Paratext project folder |
| `training` | the books whose punctuation you want the models to learn (see below) |
| `evaluate` | books/chapters within the `training` set with particularly careful punctuation to measure accuracy on (leave it out, or `null`, to use all the training chapters; see below) |
| `marks` | which characters are sentence ends, question marks, commas, and other marks to leave alone |
| `insert` | the mark written for each kind |
| `word_punctuation` | characters stripped off the edges of words (punctuation, quotes, brackets) |
| `ignore_chars` | characters removed from words before the model sees them (e.g. zero-width joiner) |
| `precision` | how often *certain* and *review* suggestions to add a mark must have been right in cross-validation |
| `removal` | for suggestions to remove a mark: at most what share of the text's existing marks they would have contradicted in cross-validation (default 1% for *certain*, 5% for *review*) |
| `rules` | project conventions that override the models (see below) |
| `work_dir` | where models, results and backups go (relative to the settings file) |
| `contact` | the name shown on the helper pages if something goes wrong |

**Choosing books.** `training` and `evaluate` list books by their Paratext codes, separated by spaces:

- `MAT` is a whole book; `EXO 1-20` is chapters 1 to 20 of the EXO book (`1-3,7` also works);
- `MAT-REV` is every book from Matthew to Revelation that the project has;
- `XXA 1-12 x3` counts those chapters three times, giving higher weights to the punctuation used in those chapters.

For example `"training": "GEN EXO 1-20 RUT MAT-REV"` would make the training corpus the entire New
Testament, plus the books of GEN, RUT and chapters 1-20 of EXO. The example file has `"training": "MAT-REV"`
and `"evaluate": null`, since it's usually best to leave `evaluate` out.

**What `evaluate` is for.** In the `cv` runs, the models predict the `evaluate` chapters without having seen
them, and how often those predictions were right sets how strong a suggestion must be to count as
*certain* or *review*. So `evaluate` should be chapters that are also in `training`, punctuated the way you
want the checked text to be, and enough of them (at least a few thousand words) for the numbers to mean
something. For example, if the chapters most like what you'll be checking are XXA 1-12:

```json
"training": "MAT-REV XXA 1-12 x3",
"evaluate": "XXA 1-12"
```

If some `evaluate` chapters aren't in `training`, `train` prints a warning: the final models would never
learn from them, and the cross-validation would train on the same text five times.

To help choose training books, list the project's books with how much punctuation each has:

```
python -m punctuation books --config abc.json
```

Books with few commas per 100 words are probably not punctuated carefully yet. Leave them out.

**Rules.** Two kinds so far:

```json
{"type": "comma_after", "words": ["brothers"], "unless_next": ["that"], "reason": "comma after a vocative"}
{"type": "no_comma_before", "words": ["that"], "unless_after": ["brothers"], "reason": "no comma before 'that'"}
```

## 2. Train

If you used the setup window, its **Train and install** tab does this (see [section 1](#1-describe-the-project)).
Or run the script it wrote (it runs the five commands below, and stops if one fails):

```
.\train-abc.ps1
```

Otherwise run the commands yourself:

```
python -m punctuation train --config abc.json --task sentence --mode cv
python -m punctuation train --config abc.json --task comma    --mode cv
python -m punctuation calibrate --config abc.json
python -m punctuation train --config abc.json --task sentence --mode final
python -m punctuation train --config abc.json --task comma    --mode final
```

The `cv` runs take longest (5 trainings each; about 20–30 minutes each on a laptop GPU for 300,000 words).
They can be stopped and restarted: finished folds are kept. `calibrate` prints how accurate the models were:
the precision and recall per mark, how many commas the *certain* suggestions would find, and how many of the
existing marks the removal suggestions would contradict. A threshold of 1.01 means "never": that kind of
suggestion isn't made (or never counts as *certain*) because the models weren't accurate enough.
If it prints a **>>> SUGGESTION** for `review_min_prob` (where suggestions to add a comma start: it sets how
many less certain commas are offered for review), change that setting as it says and run `calibrate` again
(only `calibrate`: nothing needs retraining).

## 3. Try the suggestions

```
python -m punctuation suggest --config abc.json --book MAT --chapters 1-5
```

This writes `suggestions_MAT.csv` in the work folder (open it in Excel): one row per suggestion, with the
word, the current and suggested mark, the probability, *certain* or *review*, the reason, and the context.
It's a quick way to see whether the suggestions look sensible before setting up the plugin.

## 4. The Paratext plugin

The plugin is the easiest way for a translator to use the suggestions. Everything happens inside Paratext:
it goes to each place in turn, highlights the word in the project's text window, and asks a question such
as "Change “,” to “।” after this word?". A Yes makes the change through Paratext, like any other edit
(so Undo, the project history and Send/Receive all work as usual); a No is remembered so it isn't asked
again. Nothing outside Paratext edits the project's files. The plugin runs the models itself, so the
computers it runs on need neither Python nor a GPU.

Using it takes two things:

- a) **export the models** in the form the plugin reads, and
- b) **package** them with the plugin into one zip file, which installs both on any computer with Paratext
  (this one included) by double-clicking `Install.cmd`.

Nothing else needs installing for this: the plugin comes ready-built from the project's
[GitHub releases](https://github.com/bobeaton/PunctuationHelperForParatext/releases). (Building the plugin
yourself is only needed to change its code; see [4e](#4e-building-the-plugin-yourself).)

### 4a. Export the models for use in the Paratext plugin

```
python -m punctuation export --config abc.json
```

`export` writes an `onnx` folder in the work folder (about 460 MB):

- `punctuation.json`: the project's marks, rules and calibration;
- `sentence/` and `comma/`: each model (`model.onnx`), its vocabulary (`vocab.txt`) and `model.json`;
- `test_case.json`: three chapters with Python's results, for the check in [4e](#4e-building-the-plugin-yourself).

The plugin looks for the models in the project's own `local\PunctuationHelper` folder, e.g.
`C:\My Paratext 9 Projects\ABC\local\PunctuationHelper`, since they only fit the project they were trained
on. Paratext doesn't send/receive `local`, so each computer that will use the plugin needs its own copy:
that is what the package in [4b](#4b-install-the-plugin-and-the-models) is for. (After retraining, when the
plugin is already installed on this computer, `python -m punctuation install --config abc.json` copies just
the new models there.)

Two things make the models smaller (227 MB each instead of 1,060 MB) without changing any result:

- **A smaller vocabulary.** It keeps only the tokens that can occur in the project's script, e.g. 43,000 of
  IndicBERTv2's 250,000 for Devanagari. A Telugu project would keep the Telugu ones. A word with a character
  the project's text didn't have at export time can't be read; export again if that happens.
- **Weights stored as 16-bit numbers.** The models still compute in 32-bit.

### 4b. Install the plugin and the models

```
python -m punctuation package --config abc.json
```

This makes `PunctuationHelper-ABC.zip` in the work folder (about 425 MB), holding the plugin (downloaded
from the latest GitHub release), the project's models, and `Install.cmd`. To install on any computer with
Paratext 9.4 or later (64-bit), this one included:

1. Extract the zip: right-click it > **Extract All**.
2. In the extracted folder, double-click **Install.cmd** and allow it to make changes (it needs
   administrator rights). If Paratext is open, it asks you to close it.

It puts the plugin in Paratext's `plugins\PunctuationHelperForParatext` folder and the models in the
project's `local\PunctuationHelper` folder.

### 4c. Using it

In Paratext, open the project, then **Tools > Punctuation Helper...**.

![The Punctuation Helper on Paratext's Tools menu, and the highlight on the View menu](docs/images/tools-menu.png)

The menu items appear in every project (Paratext has no way for a plugin to show them only in some); in a
project without models the Punctuation Helper says so and offers to open these instructions.

The Punctuation Helper's window stays in front of Paratext, but you can go on working in Paratext while
it's open:

![The Punctuation Helper window](docs/images/plugin-window.png)

1. **Check Current Chapter for Punctuation**, or **Check from Current Verse** (afterwards it offers to go
   on to the next chapter, so you can stop and continue later).
2. For each suggestion, this window will appear:

   ![A suggestion: change the comma after a word to a sentence end](docs/images/suggestion-window.png)

   The window shows the verse: the word is highlighted, the mark that would go is struck out in red, and
   the new mark is green. Below it is the reason (the model and how sure it is, or the rule). **Yes** (Y)
   makes the change in Paratext, **No** (N) leaves it, **Cancel** stops.
3. **Include less certain suggestions** also asks about the less certain ones.

To see the place in the project text window too, turn on **View > Highlight what Punctuation Helper is
asking about** in the project's text window (once; Paratext remembers it).

The answers are kept with the project (Paratext plugin data `decisions.json`, shared by Send/Receive).
A suggestion answered No isn't asked again while the text there stays the same, and the answers are material
for retraining.

### 4d. Team members' computers

Team members' computers need nothing but Paratext and the project: give them `PunctuationHelper-ABC.zip`
(on a USB stick, or a shared drive or download link; it is too big to send by e-mail), and they install it as
in [4b](#4b-install-the-plugin-and-the-models). After the models are retrained, make and give out a new zip
the same way.

### 4e. Building the plugin yourself

Only needed to change the plugin's code. Install the free **.NET SDK** from
[dotnet.microsoft.com/download](https://dotnet.microsoft.com/download) (or
`winget install Microsoft.DotNet.SDK.8`), close and reopen Visual Studio Code, then:

```
dotnet build csharp/PunctuationHelperPlugin -c Release
```

Once `csharp\PunctuationHelperPlugin\bin\Release\plugin` exists, `package` uses it instead of the GitHub
release (`--plugin <folder or zip>` names another). To install just the plugin on this computer (Paratext
closed; it asks for administrator rights):

```
powershell -ExecutionPolicy Bypass -File csharp\install.ps1
```

To check that the plugin's C# code gives the same results as Python (`csharp/PunctuationCore` is the C#
version of reading the USFM, running the models and rules, and making a change):

```
dotnet build csharp/CoreCheck -c Release
csharp/CoreCheck/bin/Release/net48/CoreCheck.exe work-ABC/onnx --threads 4
```

On the Dogri project the words, all 44 suggestions on the three test chapters and the probabilities (within
0.001) were the same as Python's. With 4 threads a 1,000-word chapter takes about 3.5 s. The two models use
about 1.8 GB of memory while loaded.

To publish a new plugin build as a GitHub release: raise `<Version>` in
`csharp/PunctuationHelperPlugin/PunctuationHelperPlugin.csproj`, commit, then push a tag, e.g.
`git tag v0.1.1` and `git push origin v0.1.1`. A GitHub Actions workflow
(`.github/workflows/release-plugin.yml`) builds it and attaches `PunctuationHelperPlugin.zip` to the release.

## 5. Other ways to use the suggestions (optional)

The plugin is the recommended way. These work outside Paratext, on the project's files, so Paratext must be
closed (or the chapter closed) while they run.

### 5a. Write the certain suggestions automatically

For a book with little punctuation, writing the certain suggestions first saves the translator a lot of
questions. **Close Paratext first.**

```
python -m punctuation apply --config abc.json --book MAT --dry-run    # just count
python -m punctuation apply --config abc.json --book MAT
```

A copy of the book file goes to `backups` in the work folder first.

### 5b. Helper pages

Offline web pages, one per chapter, where the translator sees every change and suggestion in the chapter at
once, clicks to undo or accept, adds punctuation or quotation marks, fixes the text of a verse, and saves
straight back into the Paratext project file.

```
python -m punctuation pages --config abc.json --book MAT --chapters 1-5 \
       [--orig work-ABC/backups/41MATABC.<date>.SFM]
```

The pages go to `<project>/shared/PunctuationHelper/MAT/`, so Send/Receive takes them to the translator.
With `--orig` (the backup made by `apply`), the written changes appear as automatic changes he can undo.
Without it, the current text is the base and every suggestion is something to accept or not.

What the translator does:

1. Send/Receive, then close the chapter in Paratext.
2. Open `index.html` in that folder in **Microsoft Edge** (it needs Edge's or Chrome's file access) and pick
   a chapter. The first time, Edge asks for the project folder and for permission to edit it.
3. Review the marks:

   | The box line shows the action | The colour shows the status |
   |---|---|
   | dashed = add a mark | green / red = done automatically (click to undo) |
   | solid = remove a mark | purple = suggestion (click to do it) |
   | dotted = replace a mark | grey = undone · blue = your own edit |

4. Right-click a word to choose its punctuation, add “ or ”, or **edit the verse's text**. Footnotes and
   markers in the verse must stay as they are; change those in Paratext.
5. **Save**. Only that chapter of the book file is rewritten, after checking that it hasn't changed since the
   page was made. The old chapter goes to `backups/` and his choices to `NN.decisions.json`. These choices
   are the best material for retraining later.

`NN.html#preview` shows a page read-only, without file access.

## 6. Retraining after the translator has reviewed chapters

The training commands don't read the `decisions.json` files, and for the main benefit they don't need to.
Every **Yes** in the plugin and every accepted change in a helper page edits the project's text, and every
**No** leaves the text as it was. So the reviewed chapters already *are* the answers: carefully checked
punctuation. The models learn from them by training on those chapters again. (The `decisions.json` files
also record which places were looked at; using that is on the [roadmap](#roadmap).)

It's worth retraining once a good number of chapters have been reviewed (say a few thousand words more
than the models were trained on), especially chapters of the kind still to be checked.

1. **Send/Receive** on the training computer, so it has the reviewed text (and close Paratext, or at least
   those books).
2. **Make a copy of the settings file** for the new models, e.g. `abc.json` -> `abc2.json`, and in the copy:
   - add the reviewed chapters to `training`, counted extra (e.g. `x2`) if they are the kind of text still
     to be checked: `"training": "MAT-REV XXA 1-12 x3"`;
   - set `evaluate` to the reviewed chapters, since they now have the most trustworthy punctuation (see
     [What `evaluate` is for](#1-describe-the-project));
   - give it a **new `work_dir`**, e.g. `"work_dir": "work-ABC-2"`.

   The new work folder matters: the `cv` runs resume from the results already in the work folder, so in the
   old one they would skip folds and reuse results from the old text. It also keeps the old models for
   comparison.
3. **Train:** the five commands of [section 2](#2-train), with `--config abc2.json`.
4. **Compare** what `calibrate` prints with the old run (for example in `work-ABC/log.txt`, if you saved it):
   more commas found at the *certain* level and higher precision mean the new models are better. If they
   aren't, keep the old ones.
5. **Install the new models:** [4a](#4a-export-the-models-for-use-in-the-paratext-plugin) (`export`) and
   [4b](#4b-install-the-plugin-and-the-models) (`package`) with `--config abc2.json`, then give the new zip
   to the team as in [4d](#4d-team-members-computers). The plugin itself doesn't need rebuilding. On the
   training computer, if the plugin is already installed, `python -m punctuation install --config abc2.json`
   is enough.
6. **Helper pages** (if you use them): make new pages ([5b](#5b-helper-pages)) only for chapters that
   haven't been reviewed yet. A reviewed chapter's text is already checked, and its saved
   `NN.decisions.json` belongs to the page it was made with.

From then on use `abc2.json` (the plugin and the pages don't know which settings file made the models).

---

## Tests

```
python -m pytest tests
```

The tests use a small made-up project (`tests/fixture/TST`): reading books by the project's naming, skipping
footnotes, headings and markers, writing only punctuation, and (with Node.js) the helper-page logic,
including verse editing.

## Roadmap

1. Using the plugin's answers (`decisions.json`) and the helper pages' `NN.decisions.json` when retraining,
   beyond the reviewed text itself (see [section 6](#6-retraining-after-the-translator-has-reviewed-chapters)):
   e.g. weighting the places the translator actually decided, and measuring the old models on those answers.

## License

MIT, see [LICENSE](LICENSE).
