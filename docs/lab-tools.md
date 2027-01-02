# From tool reports to a repeatable experiment

Use **Resources → Tools** in a source build. Search the catalog, use **More tools**, or open a view directly with **Quick open**. Report views clear when you leave. Use trusted local files and programs.

## What needs installation

The [desktop directory](tools.md) is available in the base environment. Install only the features you need. From a checkout with [uv](https://docs.astral.sh/uv/), run the window with the Parquet reader and trial sampler as follows.

```sh
uv run --extra parquet --extra search yoomi open
```

The extras must be available to the Python backend running Yoomi. Selecting a virtual environment for detection does not change that backend. For an external assistant, install the separate MCP extra as described below. GPU tools stay on the computers where you installed them.

## Compare a serving or training change

1. Choose **Serving benchmarks** for [vLLM, SGLang or AIPerf](serving-results.md). For model training, open [MLflow and W&B](training-integrations.md#compare-mlflow-and-wb) and select a metric.
2. Start with a baseline. Repeat with one change. Confirm the model revision, data, hardware and workload separately. Check that steps, windows and timing definitions are comparable.
3. Choose **Export evidence**. Optionally record each commit, the intended change and the settings you held constant. Review the exact JSON before **Download JSON**.
4. Keep the note beside the experiment. The `bluefold.evidence.v1` note contains aggregate serving measurements or the selected training metric’s final reading, coverage and step. Custom reward names are generalized. Filenames, model names, tracker labels and example text stay out of the note. Revisions and measurements can still be sensitive.
5. Verify output quality and repeat under the same workload. The note records `verification: "unverified"`. It cannot change a saved verdict.

## Read a native profile

- **Nsight → Open an original .ncu-rep or .nsys-rep capture** requires a compatible [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html) or [Nsight Systems CLI](https://docs.nvidia.com/nsight-systems/UserGuide/index.html). The fixed conversion feeds the existing [kernel analysis](kernel-profiling.md). For a remote-only installation, export the CSV on the worker.
- **Perfetto** accepts `.pftrace` or `.perfetto-trace` with a local [Trace Processor](https://perfetto.dev/docs/reference/trace-processor-cli) named `trace_processor_shell` or `trace_processor`. The reader aggregates completed slices by name and returns up to 128 by total duration. Times are inclusive. Nested or simultaneous slices can overlap. A long slice alone cannot establish a GPU bottleneck.

Enter an absolute path and choose **Review reader**. Check the file, program and arguments. **Run reader** executes that program on a temporary copy with a 90-second timeout. Allow disk space for the copy and tool outputs. The input limit is 2 GiB and the returned text limit is 16 MiB. Some upstream launchers download a binary on first use. Use a trusted preinstalled executable for offline work. This action reads an existing capture. It never starts a workload.

## Investigate distributed hangs

Use **Flight Recorder** for JSON from a trusted [PyTorch Flight Recorder](https://docs.pytorch.org/tutorials/unstable/flight_recorder_tutorial.html) analysis. Each file covers one rank, up to 8 MiB and 50,000 entries. Raw pickle dumps cannot be opened. For example, load a file with this structure.

```json
{"entries":[{"pg_id":0,"collective_seq_id":42,"profiling_name":"nccl:all_reduce","state":"completed"}]}
```

Select a second rank from the same group and capture interval. Check the process-group IDs on both hosts. Repeated keys are ambiguous. One-sided observations can reflect ring-buffer eviction. Different operations at the same sequence merit a review of collective order. **Review distributed code** prepares counts and checks for Code. No stack frames enter the request.

## Verify a code change

Run the same tests in both checkouts, e.g. [pytest with JUnit XML](https://docs.pytest.org/en/stable/how-to/output.html#creating-junitxml-format-files) using `pytest --junitxml=results.xml` in each. In **Code** after applying a change, expand **Compare test reports**, or use **Tools → JUnit tests**. Supply a baseline and candidate, each up to 8 MiB and 20,000 test cases. The reader matches exact suite, class and test names. Review added, missing, skipped, duplicate and errored entries independently of fixed and regressed cases. Yoomi discards output and failure text. XML with a DTD is rejected.

## Propose one Optuna trial

Use an unflattened single-objective export. For example, in the directory of an existing study, run the following command with the correct storage and study name.

```sh
optuna trials --storage sqlite:///study.db --study-name tuning --format json > trials.json
```

Open **Optuna** and choose a JSON array of up to 2,048 trials and 8 MiB. Each trial must have the same one numeric parameter, a distinct trial number and a standard state. Choose the objective direction. Only complete trials with scores affect the best result.

Add allowed values, including all previous ones. **Suggest next trial** sends settings, states, scores, choices and direction to the local backend. It creates an in-memory [Optuna study](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.study.Study.html) with 2–256 categorical choices. A seeded TPE sampler uses a warmup with fewer than two complete scores. All attempted and scheduled settings remain reserved. After 16 repeated proposals, the UI identifies a fallback to the first untried value. **Plan trial in Code** prepares a draft. Confirm the parameter, run the experiment separately and export the updated study to continue.

## Give an assistant read-only access

[Agent team](connect.md#run-a-team-in-yoomi) runs matched read-only handlers locally when you review a plan. Yoomi chooses the project, role and result fields. Agents receive the approved snapshot and cannot supply tool arguments or connect to a server. Disable **Include project metrics** to skip this step.

For an external assistant, install the source in a separate virtual environment with `python -m pip install '.[mcp]'`. Use **MCP server** to prepare an example configuration for a trusted client. Replace `python` with the absolute path to that environment’s interpreter. Point it at a single existing project. The client launches the [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) server over stdio using the following form.

```sh
python -I -m yoomi.mcp_server --project /absolute/path/to/project
```

- `experiment_summary` counts unarchived records by workspace and lists up to 50 benchmark references and statuses.
- `compare_benchmark` takes one current reference and returns available numeric measurements and paired outcomes for a completed benchmark. Refresh the summary if the reference changes.
- `training_practice` returns numeric practice scores and regressions from a current training review.
- `agent_regressions` returns pass, fix, regression and unverified counts from a current prompt comparison.

No shell, write or job tools are exposed. The MCP client sees the project path in its configuration and may send tool results to its model provider. Keep the configuration private and remove it from the client to stop future launches.
