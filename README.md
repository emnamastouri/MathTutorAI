# MathTutorAI

Verified exercise generation and guided Socratic tutoring for Tunisian Baccalaureate mathematics, in French and English. The mathematics of an
exercise is fixed and checked by computer algebra before a language model writes the statement; the tutor guides without giving the answer.

Dataset: [emna04/MASTOURI-TUN-BAC-MATH](https://huggingface.co/datasets/emna04/MASTOURI-TUN-BAC-MATH) (620 exercises, gated, CC BY-NC 4.0).

![Architecture](docs/architecture-g.pdf)

## What it does

* **Verified generation.** For each of the 79 official (section, topic) couples, a correct-by-construction skeleton is checked with SymPy and an independent
  numeric oracle. Qwen2.5-14B-Instruct (4-bit) phrases the statement around it.
* **Claims by construction.** The skeleton yields typed true claims. The model asserts only by citing them, under a JSON schema, and the renderer substitutes the
  verified wording. A no-free-assertion gate rejects any other assertion; students are served exercises that pass it.
* **Deterministic figures and tables.** Plots, probability trees, data tables, variation and sign tables come from the skeleton's parameters.
* **Socratic tutor.** Deterministic answer and step checkers, a dialogue-act policy, and an answer-leak guard on every reply. Worked solutions are never shown to students.
* **Teacher space.** Validation queue, classes and assignments, LaTeX and PDF export, learner mastery, verification console.

## Installation

```bash
pip install -r requirements.txt
pip install -r requirements-gpu.txt   # only for local generation on a GPU
```

The corpus is gated. Request access on the Hugging Face Hub, set `HF_TOKEN`, then run `python scripts/fetch_dataset.py`.

## Running the app

```bash
streamlit run streamlit_app.py
```

On Kaggle (free GPU), run [`notebooks/MathTutorAI_App.ipynb`](notebooks/MathTutorAI_App.ipynb): it serves the model and prints a public link to the interface.

| Mode | When | Configuration |
|---|---|---|
| Local GPU | a CUDA GPU is visible | `MTAI_MODEL_ID`, `MTAI_DEVICE_MAP=auto` |
| Hosted endpoint | CPU-only host | `MTAI_PROVIDER=api`, `MTAI_API_BASE`, `MTAI_API_KEY`, `MTAI_MODEL_ID` (any OpenAI-compatible server, such as vLLM) |
| Offline demo | no GPU, no endpoint | automatic; labelled in the interface; for wiring tests only |

Other settings: `MTAI_LANG=fr|en|auto`, `MTAI_GEN_LANG=fr|en`, `MTAI_BANK_DIR` (default `data/bank/`), `MTAI_TEACHER_CODE` (protects the teacher space).

Exercises can be generated in advance, so students are served at once: `python scripts/prefill_bank.py --help`.

## Repository layout

```
streamlit_app.py   entry point
app/               interface and engine bridge
mtai/              tutoring layer: service, tutor, answer and step checkers, leak guard, bank, teacher tools
src/               generation pipeline: curriculum, skeletons, retrieval, formulation, verification gates, memory
core/              symbolic engine, constructive generators, figures, LLM engine
prompts/           generation and solution prompts (French and English)
data/              curriculum metadata (the corpus is downloaded here)
notebooks/         run the app on Kaggle; recorded GPU evaluation
evaluation/        evaluation code and data (see evaluation/README.md)
results/           raw outputs and analyses (see results/README.md)
scripts/           dataset download, bank prefill, test and CPU evaluation runners
tests/             unit and integration tests (CPU, no model)
```

## Tests and evaluation

```bash
python scripts/run_tests.py
```

Tests that need the gated corpus are reported as skipped without it. To reproduce the results, see [`evaluation/README.md`](evaluation/README.md).

## Limitations

* Generated exercises should be validated by a teacher before classroom use. Claims by construction covers assertions in statements. About six questions per exercise go
  beyond the verified skeleton and have no symbolic check, and no human has rated the generated exercises.
* The tutor can still reveal a sub-answer: 4 of 1,380 adversarial dialogues on the last live test (95 % upper bound 0.74 %). All four came from a reference-parsing defect, since
  corrected. Replaying the recorded replies through the corrected guard masks them, but no new live test has been run.
* Word problems, inequalities and systems pasted by a student are not certified.
* All evaluations use scripted students, simulated learners or archived dialogues: they describe system behaviour, not learning gains.

## Citation

See [`CITATION.cff`](CITATION.cff). Please also cite the dataset:

```bibtex
@misc{mastouri2026tunbacmath,
  author       = {Emna Mastouri},
  title        = {{MASTOURI-TUN-BAC-MATH}: Tunisian Baccalaureate Mathematics Exercises},
  year         = {2026},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/datasets/emna04/MASTOURI-TUN-BAC-MATH}}
}
```

## Data licence

The dataset compilation, labels and solutions are released under CC BY-NC 4.0; the original examination statements belong to the Tunisian Ministry of Education. This project is
not affiliated with or endorsed by the Ministry.
