# Follow a local agent log

Choose a regular UTF-8 file that you control. Use an absolute path or one beginning with `~/`. The reader accepts a Codex JSONL stream, Claude Code stream-json, or a single OTLP trace in JSON. It follows the selected path across file replacements. It does not scan folders, start agents, or forward events to a service.

## Preview in the window

The window can check a file repeatedly with `poll_trace` without a project. A change returns a structural trace and a cursor for the new file contents. An unchanged file, an empty file or a partial first line can return no trace. The reader keeps earlier events when the last JSONL line is still being written. Saving a preview requires a project and the same cursor. Review the new preview if the file changed.

## Collect while the window is closed

Use a Python environment with Loopomi installed. To save new completed runs, start the following command in a terminal and leave it running. Replace the example paths and labels with your own. The project folder must already exist.

```sh
python -m loopomi.trace_watch --project "$HOME/Loopomi/Support" --path "$HOME/logs/refund.jsonl" --name "Refund lookup" --version v2
```

The command skips completed records present at startup. It waits for a missing log to appear, reads every two seconds and stops with Ctrl+C. Use `--interval 1` to check once per second. For a one-time import of completed records already in the file, add `--once`. Repeating a one-time import can create duplicate records.

A Codex turn ends at `turn.completed` or `turn.failed`. Claude Code reports a `result`. The collector saves each finished turn separately, including a turn already in progress when the collector started. For OTLP, replace the file with one complete JSON export per run. A missing status on a span may leave the execution outcome unknown.

The project stores structural evidence and the name and version you supply. Choose a non-sensitive case name. All turns in this stream share that label. Keep one regression check for a given case and version. The collector never labels the task correct, calls a reviewer or selects training data. Keep the original log private on your computer.

Rotate between runs before reaching 2 MiB, 5,000 JSONL lines or 5,000 spans. A job that replaces the file twice between reads can lose the intermediate export. Keep the original files if you need every event. Change detection is in memory and lasts only while the collector runs.
