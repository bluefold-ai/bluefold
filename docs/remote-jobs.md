# Read Slurm and Ray jobs

Open **Computers → Remote jobs** or **Tools → More tools → Slurm and Ray**. Choose a local file or a saved SSH computer. Each read returns one snapshot. To refresh, request another read. This view cannot submit, cancel or restart jobs.

## Over SSH

Select the saved name and check the host. Select the source before choosing **Read over SSH**. On macOS, Linux or WSL 2, Loopomi connects using your existing SSH settings and sends a fixed helper to Python 3 in isolated mode. It checks the saved destination again before each read. The helper needs a Unix host with Python 3 and access to the selected scheduler.

| Source | Snapshot | Log access |
| --- | --- | --- |
| [Slurm queue](https://slurm.schedmd.com/squeue.html) | Jobs for the SSH user, including individual array tasks. Shows scheduler state, elapsed time, time limit and node count. | Select **Read log** for one job to check the SSH user's home directory. |
| [Slurm accounting](https://slurm.schedmd.com/sacct.html) | Allocations for the SSH user since one day ago. Includes exit code and signal. Requires accounting on the cluster. | Uses the same file convention as the queue. |
| [Ray Jobs](https://docs.ray.io/en/latest/cluster/running-applications/job-submission/api.html) | Jobs visible to the dashboard on the remote host at `127.0.0.1:8265`. This can include other users' jobs. The helper returns only job IDs, status and timestamps. | Select a submission ID to read its job log. Driver-only jobs have no submission log. |

Check that you are allowed to access the selected dashboard and logs. Slurm reads accept a regular file owned by the SSH user at `~/slurm-42.out` or `~/slurm-42_7.out` for an array task. The [Slurm default output name](https://slurm.schedmd.com/sbatch.html) can be in a different working directory. Use the local file option for other locations, custom filenames or linked files. The Ray reader uses only the loopback API on the selected host. Use a local export for another dashboard, authentication or a proxy.

**Read log** is a separate SSH request. Logs can contain private data. The reader analyzes up to the last 64 KiB and shows recognized diagnostics and measurements. Ray's JSON response must fit within 2 MiB before extracting the excerpt. No agent receives log text. Loopomi does not save these snapshots to a project.

## Local exports

Choose **Local export** and the corresponding format, then drop the saved file. Use one UTF-8 export up to 2 MiB with at most 1,000 jobs. These examples write files in the current directory. Pick new filenames to preserve earlier exports.

```sh
squeue --me --array --noheader --format='%i|%T|%M|%l|%D' > queue.txt
sacct --allocations --parsable2 --noheader --user="$(id -u)" --starttime=now-1day --format=JobID,State,Elapsed,Timelimit,NNodes,ExitCode > jobs.txt
curl --fail http://127.0.0.1:8265/api/jobs > ray.json
curl --fail http://127.0.0.1:8265/api/jobs/SUBMISSION_ID/logs > ray-log.json
```

For **Ray log JSON**, substitute a submission ID you control. Treat the saved JSON as private, since it can include runtime details. For **Slurm output**, select a copy of the job's text output. Loading a file never opens an SSH connection. Native Windows supports local exports.

## Interpret progress

Elapsed time and time limit describe scheduler accounting. Their ratio does not measure completed training. Check the latest logged step for each series instead. **Explore metrics** shows [DeepSpeed and Megatron-LM reports](trainer-console.md) and recognized JSON Lines fields such as `step`, `loss`, `grad_norm` and `tokens_per_second`. Diagnostics count lines mentioning memory exhaustion, time limits, NCCL warnings or errors, and Python tracebacks. Missing diagnostics do not establish success. Open the original output for full context. For a growing local training log, choose **Watch**.

The local API is `remote_jobs(source, computer=None, host=None, job=None, text=None, approved=False)`. Sources are `squeue`, `sacct`, `ray`, `slurm-log` and `ray-log`. Supply either the local export as `text` or the saved computer name, matching host and `approved=True`. Remote log reads also require the chosen `job` ID.
