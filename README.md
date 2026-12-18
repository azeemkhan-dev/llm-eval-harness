# llm-eval-harness

An evaluation harness for LLM math reasoning on [GSM8K](https://github.com/openai/grade-school-math).

**Status: work in progress.** I'm building this step by step; this README will hold the measured results once the runs are done.

## Plan

- Compare a direct prompt with a step-by-step prompt on 200 GSM8K test questions (fixed seed).
- Paired significance tests (McNemar's exact test, paired bootstrap), written with the standard library.
- Number-swap and irrelevant-sentence variants, to re-test the GSM-Symbolic finding on a current model.
- An LLM judge, checked against a deterministic numeric grader with Cohen's kappa.
- A `--fail-under` gate so the harness can run in CI.

## Development

```bash
python -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
mypy
```

## Author

Azeem Khan · connect.azeemkhan@gmail.com

## License

MIT. See [LICENSE](LICENSE).
