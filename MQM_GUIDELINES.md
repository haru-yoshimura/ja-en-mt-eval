# MQM annotation guidelines (English ⇄ Japanese)

Based on the MQM (Multidimensional Quality Metrics) framework used in WMT human evaluations, simplified for this project.

For each translation, mark every error as `category:severity:span` and separate errors with `;`.
Example: `accuracy/mistranslation:major:「締め切り」; style/register:minor:だよね`

## Categories

| Category | Use when |
|---|---|
| `accuracy/mistranslation` | Meaning differs from the source |
| `accuracy/omission` | Content in the source is missing |
| `accuracy/addition` | Content not in the source was added |
| `accuracy/untranslated` | Left in the source language without reason |
| `fluency/grammar` | Grammar, particles (て・に・を・は), conjugation |
| `fluency/spelling` | Wrong kanji, typos, wrong kana |
| `fluency/punctuation` | 、。 vs , . ; spacing; quotation marks |
| `style/register` | Wrong politeness level (です・ます vs. だ・である), inconsistent register |
| `style/unnatural` | Grammatical but a native speaker would not say it ("translationese") |
| `terminology` | Wrong or inconsistent technical term, proper noun, or name |
| `locale/convention` | Dates, numbers, units, names order, currency not adapted |

## Severity

| Severity | Penalty | Meaning |
|---|---|---|
| `minor` | 1 | Noticeable but meaning and usability are intact |
| `major` | 5 | Meaning is changed or the reader is confused |
| `critical` | 10 | Dangerous or offensive, or the text is unusable |

## Rules

1. Annotate **blind**: do not open `mqm_key_*.csv` until all items are done.
2. Compare with the **source**; the reference is only one possible translation. A translation that differs from the reference can still be perfect.
3. If one problem could be several categories, choose the one closest to its cause and mark it once.
4. Also give an overall `score_0_100` (100 = perfect) and a short comment for anything unusual.
5. For Japanese targets, the source sentence's style (Wikipedia-like) normally calls for である調 or neutral です・ます調; mixing them is `style/register`.
