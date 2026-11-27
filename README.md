# English ⇄ Japanese Machine Translation Evaluation

How good are open translation models between **English and Japanese**, and do automatic metrics agree with a careful human reader? This project translates the FLORES+ benchmark with three open systems, scores them with BLEU, chrF and COMET, and then checks a blind sample by hand using **MQM** error annotation.

> Status: work in progress

## Why this project

Automatic metrics are cheap but can mislead for Japanese: BLEU depends on how text is split into tokens, and a fluent translation with the wrong politeness level or a dropped clause can still score well. Translation and localization quality work is about catching exactly these problems, so this project puts the metrics side by side with human error annotation.

## Systems

| Name | Model | Type |
|---|---|---|
| `nllb-600m` | facebook/nllb-200-distilled-600M | Multilingual MT |
| `m2m-418m` | facebook/m2m100_418M | Multilingual MT (older) |
| `qwen-1.5b` | Qwen/Qwen2.5-1.5B-Instruct | Small general LLM, prompted to translate |

## Data

[FLORES+](https://huggingface.co/datasets/openlanguagedata/flores_plus) `devtest` (1,012 sentences, Wikipedia-style English with professional Japanese translations), CC BY-SA 4.0. Gated: accept the terms on the dataset page and set `HF_TOKEN`. Text is downloaded at run time and not stored here.

## Method

| Step | Script | Output |
|---|---|---|
| 1. Translate (en→ja, ja→en) | `scripts/translate.py` | `results/hyp_<system>_<direction>.jsonl` |
| 2. Automatic metrics | `scripts/score.py --comet` (needs `pip install unbabel-comet`) | `results/scores.csv` |
| 3. Blind human sheet | `scripts/make_mqm_sheet.py` | `results/mqm_sheet_<dir>.csv` (+ hidden key) |
| 4. Human vs. metrics | `scripts/mqm_summary.py` | `results/mqm_summary_<dir>.csv` |

- **BLEU** for Japanese targets uses MeCab tokenization if available, otherwise characters (stated in `scores.csv`).
- **COMET**: Unbabel/wmt22-comet-da (reference-based).
- **MQM**: 30 sentences per direction, all systems shuffled and anonymized per sentence; errors labeled by category and severity following [`MQM_GUIDELINES.md`](MQM_GUIDELINES.md).

## Results

_To be filled in after experiments._

| Direction | System | BLEU | chrF | COMET | MQM penalty / sentence (lower is better) |
|---|---|---|---|---|---|
| en→ja | nllb-600m | | | | |
| en→ja | m2m-418m | | | | |
| en→ja | qwen-1.5b | | | | |
| ja→en | nllb-600m | | | | |
| ja→en | m2m-418m | | | | |
| ja→en | qwen-1.5b | | | | |

**Key findings**

- _TBD: do the metrics rank the systems the same way as the human annotation?_
- _TBD: most frequent error categories in each direction_

**Annotated examples**

- _TBD_

## Reproduce

Open `colab_pipeline.ipynb` in Google Colab (T4 GPU), add `HF_TOKEN` in Colab secrets, and run the cells in order.

## Limitations

- One annotator (me), 30 sentences per direction: the human scores show tendencies, not statistically strong rankings.
- FLORES+ is formal Wikipedia text; conversational or business Japanese (keigo) is not well covered.
- Small models only, chosen to run on a free Colab GPU.

## License

Code: MIT. Data: FLORES+ (CC BY-SA 4.0). Model outputs follow each model's license.
