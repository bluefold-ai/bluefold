# Prepare mixed training data

Open **Post-training → New run → Prepare data** for flat text exports with different column names. On native Windows, use **Prepare data → Combine files** for manual mapping. Loopomi reads only the files you list. The originals stay in place. You can complete the entire preparation locally.

For an already divided dataset, use [Dataset folder or separate files](training-sources.md) to keep its split assignments. Use the standard importer for chats and tokenized or nested preference formats that it supports.

## Inspect the sources

Enter a local or mounted training file per line in **Source paths**. For instance, combine a CSV of support cases and a separate JSONL export of human votes. Only include examples eligible for new splits.

```csv
caseText,replyFinal,contact
Where is my order?,Shipping,private
```

```json
{"request_body":"Can I cancel my order?","option_A":"Yes","option_B":"No","reviewer_pick":"A"}
```

Use **Exclude questions** to list optional validation or test files containing canonical `prompt` or `messages` columns. Loopomi compares normalized question keys locally. It omits system messages, ignores case and collapses whitespace. Exclusion files never become training examples or the new practice or test splits. A paraphrase may still need human review.

Select **Inspect files**. Each file receives a source number in input order. Loopomi identifies text columns and counts missing, blank or non-text cells. Review the assignments, especially whether the preferred answer is mapped in the right direction.

| Format | Fields | Output |
| --- | --- | --- |
| SFT · Answer | Prompt, answer | One reference answer |
| DPO · Pair | Prompt, chosen, rejected | One preference pair |
| DPO · A/B votes | Prompt, option A, option B, winner | The winning option as chosen and the other as rejected |

The example rows illustrate column assignments. A usable pool needs at least eight distinct examples for automatic splitting.

## Ask a coding agent

If local matching misses a project-specific field, select **Ask my agent**. Review the exact message including column names before approving it. You can select Codex, Claude Code or another configured agent. Provider fees may apply.

The request contains source numbers, eligible column names, missing counts and source row counts. Common identifying column names are filtered, but names can themselves be sensitive. Review them before sending. The request excludes raw values, file paths and all exclusion files. The agent can suggest assignments for the displayed columns or flag a source for review. It cannot provide executable transformations. You can edit all suggestions before previewing.

## Preview and reuse

**Preview cleanup** evaluates all sources together. Matching uses Loopomi's question keys within each method. For a repeated label or ranking it keeps one example. For conflicting answers or rankings it holds the entire group, including the first row. This conservative rule assumes one target per prompt. For tasks with multiple legitimate answers, review the source group before using the copy.

Blank answers, incomplete pairs, identical options, non-A/B votes and held-out overlaps also go to review. **Review record numbers** shows the first 20 issues by source and one-based record number. The full list accompanies the saved copy. No labels are generated or corrected automatically.

Choose a pool and click **Use prepared data**. Loopomi rechecks the sources, exclusions and assignments. A changed input requires a fresh review. The project receives a private `uploads/source-…/train.jsonl` copy and a sibling `preparation.json` with the mapping, counts and issue locations. The new run splits the selected pool and checks the result. Repeat to prepare another method. No training job starts automatically.

## Scope

- Choose up to eight source files with 20,000 rows combined and up to eight exclusion files with 20,000 rows each. Keep the combined input and decoded data within 128 MiB. Each record can be up to 4 MiB.
- Each training file supports up to 64 named columns. Mapping uses flat, nonempty text fields. Supported inputs include UTF-8 CSV, TSV, JSONL, NDJSON, JSON and self-contained Parquet with the optional PyArrow dependency.
- Named evaluation files and non-training split labels are rejected in the training pool. Explicitly exclude all reserved questions that might appear in the source exports. Matching does not discover unlabeled evaluation data on its own.
- A successful check establishes structural compatibility. It cannot establish label quality or model improvement.

## Design references

[LlamaFactory's dataset configuration](https://llamafactory.readthedocs.io/en/latest/getting_started/data_preparation.html) illustrates mapping custom source fields to training roles. [TRL's preference format](https://huggingface.co/docs/trl/dataset_formats) defines the relationship between prompts, chosen responses and rejected responses. [DataTrove](https://github.com/huggingface/datatrove) provides examples of filtering and deduplication pipelines. Loopomi uses its own local row checks and exact normalized prompt grouping.
