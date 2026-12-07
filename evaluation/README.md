# RAG evaluation

`dataset.json` contains three answerable questions and one unsupported question
against the small, original sample handbook. Run the full local evaluation with:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate
```

The runner indexes the sample document using the configured local embedding model,
then records:

- **Retrieval relevance:** whether a returned source matches the expected file/page.
- **Answer correctness:** set-based token F1 against the reference answer.
- **Context faithfulness:** lexical answer-token overlap with returned excerpts.
- **Unsupported-question handling:** whether the unsupported case abstains.
- **Latency:** mean and median end-to-end question time, including local model calls.

The correctness and faithfulness values are inexpensive lexical proxies, not
human-judged factuality metrics. They should be interpreted alongside the saved
per-question answers and citations.

## Measured results

No model evaluation has been run for this project yet. Model weights are loaded only
on first use and were not downloaded during implementation. Do not treat missing
results as zero or as a passing evaluation. The evaluation command writes measured
results to `results.json` after it completes successfully.
