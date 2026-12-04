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

A Paratext plugin that goes through the suggestions one at a time (Yes / No / Cancel) is planned; see
[Roadmap](#roadmap).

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

- Python 3.10 or later. Training needs an NVIDIA GPU (8 GB was enough); making suggestions runs fine on a
  CPU (a few seconds per chapter).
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

## 6. Export the models for C# (for the coming Paratext plugin)

```
python -m punctuation export --config myproject.json
```

This writes `work/onnx/sentence` and `work/onnx/comma`. Each folder holds `model.onnx`, `vocab.txt` and
`model.json`, about 230 MB in all. Two things make the models smaller:

- **A smaller vocabulary.** It keeps only the tokens that can occur in the project's script, e.g. 43,000 of
  IndicBERTv2's 250,000 for Devanagari.
- **Weights stored as 16-bit numbers.** The models still compute in 32-bit.

The library in `csharp/PunctuationModels` runs them with ONNX Runtime on the CPU. It targets .NET Standard
2.0, so it works in a Paratext 9 plugin (.NET Framework 4.8).

`csharp/OnnxCheck` checks that the C# results match Python's on a few chapters (`work/onnx/test_case.json`):

```
dotnet build csharp/OnnxCheck -c Release
csharp/OnnxCheck/bin/Release/net48/OnnxCheck.exe work/onnx --threads 4
```

On a Dogri project, the C# logits were within 0.015 of Python's and no decision changed. With 4 threads,
a 1,000-word chapter took about 2 s for the sentence model and 1 s for the comma model. Each loaded model
uses about 0.9 GB of memory.

---

## Tests

```
python -m pytest tests
```

The tests use a small made-up project (`tests/fixture/TST`): reading books by the project's naming, skipping
footnotes, headings and markers, writing only punctuation, and (with Node.js) the helper-page logic,
including verse editing.

## Roadmap

1. **Paratext plugin** (C#, like SIL's SpellFixer plugin): "Check current chapter" / "Check from current
   verse", one suggestion at a time with Yes / No / Cancel, an option to include the less certain
   suggestions, and highlighting in the text. The models run inside Paratext on the CPU (ONNX Runtime,
   see [step 6](#6-export-the-models-for-c-for-the-coming-paratext-plugin)), so translators need no Python.
2. A setup screen for choosing the project and training books, instead of editing JSON.

## License

MIT, see [LICENSE](LICENSE).
