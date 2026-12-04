# Punctuation Helper for Paratext

Learns how a Paratext project punctuates, from books you choose, and then suggests punctuation where it
is missing or inconsistent: commas, sentence ends and question marks. It was built for a Dogri project whose
draft text came from speech recognition and so had almost no punctuation, but it works on any Paratext
project whose language the base model knows.

What you get:

- **Suggestions** for any book or chapters, each marked *certain* or *review* (less certain), with the
  reason ("sentence model: । (84%)", "comma after a vocative").
- **Automatic writing** of the certain suggestions into the book, with checks that no word changes.
- **Helper pages**: offline web pages, one per chapter, where the translator sees every change and
  suggestion in place, clicks to undo or accept, adds punctuation or quotation marks, fixes the text of a
  verse, and saves straight back into the Paratext project.

- **A Paratext plugin** (Tools > Punctuation Helper) goes through a chapter's suggestions one at a time
  (Yes / No / Cancel) inside Paratext; see [step 7](#7-the-paratext-plugin). It runs the models itself, on the
  CPU, so translators need no Python.

> **Languages.** The default base model, [IndicBERTv2](https://huggingface.co/ai4bharat/IndicBERTv2-MLM-only),
> covers 23 Indian languages. Any Hugging Face model that supports token classification can be named in
> the settings instead (for example `xlm-roberta-base` for ~100 languages, or Glot500 for ~500). Only
> IndicBERTv2 has been tested so far.
>
> IndicBERT v3 (`ai4bharat/IndicBERT-v3-270M`) also works: set `"base_model"` to it and
> `"trust_remote_code": true`. In cross-validation on one Dogri project it was no more accurate than v2
> (68% vs 69% of commas found at 85% precision; fewer sentence ends inside verses found), about 1.7x
> slower on a CPU, and nearly filled an 8 GB GPU while training, so v2 stays the default.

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

- Python 3.10 or later, and about 8 GB of memory.
- **A GPU is optional.** Training is much faster with an NVIDIA GPU (8 GB was enough), but it also works on
  an ordinary CPU, just slowly. Training time grows with the number of words of training text. Rough times for
  everything (`cv` runs for both models, then the final models):

  | training text | laptop NVIDIA GPU | CPU only |
  |---|---|---|
  | one Gospel (about 15,000 words) | under 10 minutes | about 1 hour |
  | 330,000 words (the Dogri project) | about 1 hour | about 18 hours (leave it running overnight) |

  The CPU times are estimates from measured training steps, not full runs. Making suggestions, and the
  Paratext plugin, need no GPU (a few seconds per chapter).
- **How much text?** The models learn from the project's own punctuated books, so there needs to be enough
  carefully punctuated text. 330,000 words gave the accuracy below; less text gives fewer and weaker
  suggestions. The `cv` step measures how well it works on your own text, so a small project can simply try
  it and look at that number before relying on the suggestions.
- Install PyTorch for your machine first (see [pytorch.org](https://pytorch.org/get-started/locally/)), then:
  ```
  pip install -r requirements.txt
  ```
- Node.js is only needed to run the helper-page tests.

## 1. Describe the project

Copy `examples/config.example.json`, e.g. to `abc.json`, and edit it:

| Setting | Meaning |
|---|---|
| `project` | the Paratext project folder |
| `training` | the books whose punctuation you want the models to learn, `"all"` or chapter ranges such as `"1-20"`. `{"chapters": "...", "repeat": 3}` counts chapters several times, for text closest to what will be checked |
| `evaluate` | chapters to measure accuracy on (default: all training chapters) |
| `marks` | which characters are sentence ends, question marks, commas, and other marks to leave alone |
| `insert` | the mark written for each kind |
| `word_punctuation` | characters stripped off the edges of words (punctuation, quotes, brackets) |
| `ignore_chars` | characters removed from words before the model sees them (e.g. zero-width joiner) |
| `precision` | how often *certain* and *review* suggestions must have been right in cross-validation |
| `rules` | project conventions that override the models (see below) |
| `work_dir` | where models, results and backups go (relative to the settings file) |
| `contact` | the name shown on the helper pages if something goes wrong |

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

```
python -m punctuation train --config abc.json --task sentence --mode cv
python -m punctuation train --config abc.json --task comma    --mode cv
python -m punctuation calibrate --config abc.json
python -m punctuation train --config abc.json --task sentence --mode final
python -m punctuation train --config abc.json --task comma    --mode final
```

The `cv` runs take longest (5 trainings each; about 20–30 minutes each on a laptop GPU for 300,000 words).
They can be stopped and restarted: finished folds are kept. `calibrate` prints how accurate the models were:
the precision and recall per mark, and how many commas the *certain* suggestions would find.

## 3. Suggest

```
python -m punctuation suggest --config abc.json --book MAT --chapters 1-5
```

This writes `work/suggestions_MAT.csv` (open it in Excel): one row per suggestion, with the word, the
current and suggested mark, the probability, *certain* or *review*, the reason, and the context.

## 4. Write the certain suggestions (optional)

For a book with little punctuation, writing the certain suggestions first saves the translator a lot of
clicking. **Close Paratext first.**

```
python -m punctuation apply --config abc.json --book MAT --dry-run    # just count
python -m punctuation apply --config abc.json --book MAT
```

A copy of the book file goes to `work/backups/` first.

## 5. Let the translator review: the helper pages

```
python -m punctuation pages --config abc.json --book MAT --chapters 1-5 \
       [--orig work/backups/41MATABC.<date>.SFM]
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

## 6. Export the models for the plugin

```
python -m punctuation export --config myproject.json
```

This writes `work/onnx`, the folder the plugin needs (about 460 MB):

- `punctuation.json`: the project's marks, rules and calibration;
- `sentence/` and `comma/`: each model (`model.onnx`), its vocabulary (`vocab.txt`) and `model.json`;
- `test_case.json`: three chapters with Python's results, for the check below.

Two things make the models smaller (227 MB each instead of 1,060 MB) without changing any result:

- **A smaller vocabulary.** It keeps only the tokens that can occur in the project's script, e.g. 43,000 of
  IndicBERTv2's 250,000 for Devanagari. A Telugu project would keep the Telugu ones. A word with a character
  the project's text didn't have at export time can't be read; export again if that happens.
- **Weights stored as 16-bit numbers.** The models still compute in 32-bit.

`csharp/PunctuationCore` is the C# version of reading the USFM, running the models, the rules and the
suggestions, and making a change. `csharp/CoreCheck` checks it against Python:

```
dotnet build csharp/CoreCheck -c Release
csharp/CoreCheck/bin/Release/net48/CoreCheck.exe work/onnx --threads 4
csharp/CoreCheck/bin/Release/net48/CoreCheck.exe --words tests/fixture/csharp_words.json
```

On a Dogri project the words, all 44 suggestions on the three test chapters and the probabilities (within
0.001) were the same as Python's. With 4 threads a 1,000-word chapter takes about 3.5 s. The two models use
about 1.8 GB of memory while loaded.

## 7. The Paratext plugin

Build and install (Paratext 9.4 or later, 64-bit; the install needs administrator rights and Paratext closed):

```
dotnet build csharp/PunctuationHelperPlugin -c Release
powershell -ExecutionPolicy Bypass -File csharp\install.ps1
```

This copies `csharp/PunctuationHelperPlugin/bin/Release/plugin` to
`C:\Program Files\Paratext 9\plugins\PunctuationHelperForParatext`.

The models only fit the project they were trained on, so the plugin looks for them in one place only: the
project's own `local\PunctuationHelper` folder, e.g. `C:\My Paratext 9 Projects\ABC\local\PunctuationHelper`
(Paratext doesn't send/receive `local`, so each computer needs its own copy). Put them there with:

```
python -m punctuation install --config myproject.json
```

On a computer without Python, copy the plugin folder and the `work/onnx` folder there and run
`install.ps1 -Source <plugin folder> -Models <onnx folder> -Project ABC`.

The menu items appear in every project (Paratext has no way for a plugin to show them only in some); in a
project without models the Punctuation Helper just says so.

In Paratext, open the project, then **Tools > Punctuation Helper...**. Its window stays in front of Paratext
but you can go on working in Paratext while it's open:

1. **Check Current Chapter for Punctuation**, or **Check from Current Verse** (afterwards it offers to go
   on to the next chapter, so you can stop and continue later).
2. For each suggestion, a window shows the verse: the mark that would go is struck out in red, the new mark
   is green. **Yes** (Y) makes the change in Paratext, **No** (N) leaves it, **Cancel** stops.
3. **Include less certain suggestions** also asks about the ones the helper pages show in purple.

To see the place in the text window too, turn on **View > Highlight what Punctuation Helper is asking
about** in the project's text window (once; Paratext remembers it).

The answers are kept with the project (Paratext plugin data `decisions.json`, shared by Send/Receive).
A suggestion answered No isn't asked again while the text there stays the same, and the answers are material
for retraining.

---

## Tests

```
python -m pytest tests
```

The tests use a small made-up project (`tests/fixture/TST`): reading books by the project's naming, skipping
footnotes, headings and markers, writing only punctuation, and (with Node.js) the helper-page logic,
including verse editing.

## Roadmap

1. A setup screen for choosing the project and training books, instead of editing JSON.
2. Learning from the plugin's answers (`decisions.json`) and the helper pages' `NN.decisions.json` when
   retraining.

## License

MIT, see [LICENSE](LICENSE).
