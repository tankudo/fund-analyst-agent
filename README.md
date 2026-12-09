# Fund Analyst Agent

An AI agent that answers questions about investment funds from their documents and data.
Built to show the full path from raw PDFs to a tested agent service:

1. **Document pipeline (PySpark):** PDF → text → chunks (two strategies) → embeddings, stored as Parquet.
2. **Agent:** defined skills and three tools (document search, fund data lookup, calculator).
3. **Evaluation:** a fixed question set; checks tool choice and numbers in the answer.
4. **Service:** FastAPI endpoint with automated tests and CI.

## Run in GitHub Codespaces
1. Code → Codespaces → Create codespace on main (Java, Spark and dependencies install automatically).
2. Add `OPENAI_API_KEY` as a Codespaces secret (needed from step 2 of the agent).
3. `pytest -q`

## Status
- [x] Step 1: repository, Spark session, tests, CI
- [x] Step 2: PySpark document pipeline and chunking (`python -m fund_agent.pipeline`), tuned on 10 iShares factsheets
- [ ] Step 3: embeddings
- [ ] Step 4: agent, skills and tools
- [ ] Step 5: evaluation
- [ ] Step 6: FastAPI service
