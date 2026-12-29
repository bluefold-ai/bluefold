# Training data sources

For a fair comparison, reuse the previous run or supply the same splits. Use automatic splitting only when every example belongs to one unsplit pool.

| Where the data lives | How to use it |
| --- | --- |
| A previous Loopomi run | Select a run in this project. Loopomi verifies the stored data and restores the method, training examples, practice questions and current test assignment. |
| A local or mounted directory | Point to the directory containing the split files. The machine running Loopomi must be able to read the mount. |
| A single Parquet file | Use the unsplit file for automatic splitting, or assign it to a specific split when the dataset already has one. |
| Different files for each split | Assign one file each to train and practice. The test file can come later. You can also [copy individual files from a saved computer or a public Hugging Face dataset](training-fetch.md). |

## Split directories

A directory exported by another training pipeline might look like this.

```text
/mnt/datasets/support-v3/
  train-00000-of-00002.parquet
  train-00001-of-00002.parquet
  validation.parquet
  test.parquet
```

Loopomi reads each split in shard order. It recognizes `train`, `practice` (also `validation`, `valid`, `val` or `dev`) and `test`. Each split needs one file or one complete set of zero-based shards. Different splits can use different formats. Use a flat directory with unambiguous names. Remove unrelated data files or select the splits individually. Loopomi skips standard dataset metadata files such as `dataset_info.json`.

A directory containing only train data provides one pool for automatic splitting. This needs at least eight distinct usable examples. A directory with train and test also needs a practice split. Loopomi rejects overlapping questions across splits and recognized `split` column labels that disagree with the selected split. Assign Parquet files named for practice or test to those splits explicitly.

## Records and limits

- Use UTF-8 JSONL, NDJSON, JSON, CSV or TSV, or self-contained Parquet. Parquet requires the optional `loopomi[parquet]` dependency in the Loopomi runtime. The adapter reads records locally without executing dataset loading scripts.
- For SFT, use `prompt` and `response`, or a `messages` conversation ending in an assistant answer. For DPO, supply `chosen` and `rejected` for the same question. Nested message lists are supported. A preference pair supplied as test data uses the chosen answer for scoring.
- The adapters accept up to 20,000 examples per split, 4 MiB per normalized example, 128 MiB of input and 128 MiB of normalized output per request. Each Parquet file can be up to 128 MiB uncompressed. Use JSONL for JSON arrays larger than 16 MiB. Folders can contain up to 1,024 entries. Use ordinary files without symbolic links.
- The original files stay in place. The project stores private JSONL copies under `uploads`. Treat the project directory as sensitive. A saved run keeps its example IDs and split membership. Reusing it preserves the project's record of which test questions were already used. A new final comparison needs fresh test questions once the original questions have been released.

## Python API

```python
from loopomi import api

project = "/work/support"
source = {"kind": "folder", "path": "/mnt/datasets/support-v3"}
prepared = api.training_source(project, source)
method = prepared.get("method", "auto")
if "files" in prepared:
    files = prepared["files"]
else:
    split = api.split(project, prepared["file"], method=method)
    files, method = split["files"], split["method"]
report = api.training_data_audit(**files, method=method)
print(report["ready"], report["method"], report["rows"])
```

The [API](api.md) also accepts these source objects.

| Source | Result |
| --- | --- |
| `{"kind":"run","run":"run-0001"}` | `name`, `method`, `files` |
| `{"kind":"folder","path":"/mnt/datasets/support-v3"}` | `name` and either `files` or a single `file` for train-only data |
| `{"kind":"parquet","path":"/mnt/datasets/examples.parquet"}` | `name` and a single `file` for automatic splitting |
| `{"kind":"part","part":"practice","path":"/mnt/datasets/dev.jsonl"}` | `name` and a `files` map with just the requested split |

For individual files, combine the returned `files` maps for `train`, `practice` and optionally `test` before auditing. Pass the resolved training method and the audit stamp to run preparation only after the audit succeeds.
