# Inspect NVIDIA Compute Sanitizer reports

Use **Tools → Compute Sanitizer** in Inference or Post-training to open a single saved UTF-8 `.log` or `.txt` file up to 8 MiB. Loopomi parses the report locally. The import does not launch CUDA, contact a remote GPU or send the log to a provider.

## Capture a small reproducer

On the GPU host, substitute your own program and arguments for `./app`. Choose the tool relevant to the failure. Use a separate file per run and the default output prefix. NVIDIA documents these options in the [Compute Sanitizer manual](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html).

```sh
compute-sanitizer --tool memcheck --leak-check full --log-file memory.log ./app
compute-sanitizer --tool racecheck --log-file races.log ./app
compute-sanitizer --tool initcheck --log-file initialization.log ./app
compute-sanitizer --tool synccheck --log-file barriers.log ./app
```

Copy the resulting text file to the device running Loopomi. Use the text output of `--log-file`. Binary reports from `--save` are unsupported.

## Try a synthetic report

Save these lines as `example.log`.

```text
========= COMPUTE-SANITIZER
========= Invalid __global__ write of size 8 bytes
=========     at tile_copy in demo.cu:37
========= ERROR SUMMARY: 1 error
```

Loopomi displays one reported error and marks the first invalid access on line 2 of the **log**. Open the original report to locate the exact source line. The importer recognizes invalid accesses, uninitialized reads, races, barrier errors, leaks, invalid frees and CUDA API errors. Unknown diagnostics still contribute to the tool’s reported total.

The parser requires a final `ERROR SUMMARY` or `RACECHECK SUMMARY` and also reads `LEAK SUMMARY`. One race report can group many hazards. Message counts, displayed hazards, warnings and error totals have distinct meanings. A zero-error summary covers only the selected tool, workload and suppressions.

## Turn a finding into a code task

On clients with Code support, **Edit CUDA code** starts a task in the selected workspace. The editable instruction includes aggregate counts and predefined checks. No file paths, symbol names, addresses, source text or stack traces are copied from the log. Choose the source files yourself and review the exact request before sharing it with an agent.

After applying a patch, rerun the same sanitizer command and compare outputs to a known reference. Measure performance separately without sanitizer overhead. Use **Clear log** to remove the current report from the viewer.
