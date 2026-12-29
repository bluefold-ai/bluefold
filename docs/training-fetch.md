# Import a training file from another computer or Hugging Face

Use a saved SSH computer when the data lives on a training node. For a public dataset, choose a file from the Hugging Face Hub. Each import makes a **local copy** under the open project's `uploads/snapshot-…/` folder. Check that the source may leave its current location before approving. Repeating an import creates a separate snapshot. Changes to the original do not update an existing run.

Choose one nonempty JSONL, NDJSON, JSON, CSV, TSV or Parquet file up to **64 MiB**. Loopomi copies bytes first. The usual training checks still apply, including column and split validation. Parquet parsing needs the optional Parquet reader. Importing a file does not start training or run dataset scripts.

## Saved SSH computer

Save the computer in Loopomi first. Check the saved name and address, then enter an absolute path such as `/mnt/corpus/train.jsonl` or a path under the remote account's home such as `~/data/train.jsonl`. The remote host needs Python 3 and your existing SSH access. Loopomi checks the address against the saved computer and reads one ordinary file without following symbolic links. If the file is still being written, wait for it to finish before retrying.

The following [Python API](api.md) examples assume `project` is an already opened project folder. Set `approved=True` only after reviewing the destination, source and exact file.

```python
from loopomi import api

source = {
    "kind": "ssh",
    "computer": "gpu",
    "host": "engineer@lab",
    "path": "~/data/train.jsonl",
}
snapshot = api.training_fetch(project, source, approved=True)
```

## Public Hugging Face dataset

Use an exact dataset ID, a repository-relative file path and either `main` or a full 40-character commit hash. Listing files sends the dataset ID and revision to Hugging Face. It returns up to 500 supported file paths. When `truncated` is true, you can still specify a known path directly. Loopomi limits the metadata response to 4 MiB.

```python
listing = api.training_hub_files("org/dataset", revision="main", approved=True)
print(listing["revision"], listing["files"])

# After selecting a file, use the commit from the listing.
source = {
    "kind": "hub",
    "repo": "org/dataset",
    "revision": listing["revision"],
    "path": "data/train.jsonl",
}
snapshot = api.training_fetch(project, source, approved=True)
```

Loopomi uses the [Hub API](https://huggingface.co/docs/hub/api) to resolve the [exact revision](https://huggingface.co/docs/huggingface_hub/en/guides/download) before downloading. It checks the file size and verifies the LFS SHA-256 digest when present. Only public, ungated repositories and recognized Hugging Face HTTPS download hosts are supported. Loopomi sends no Hub credentials. Private datasets, arbitrary URLs, repository scripts and automatic shard expansion are outside this import path.

Both calls to `training_fetch` return the original `name`, local `path` and `size` in bytes. Hub imports also return the resolved `revision`. Use the local path as the file for the intended split. To train on an existing multi-file dataset, see [Training data sources](training-sources.md).
