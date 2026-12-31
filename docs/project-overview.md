# Import a project

Open **Home → Import project**. You can also use the project menu or search for **Import project** in Quick Open.

Yoomi analyzes the selected source, opens a separate results folder and saves the overview on this device. Your original checkout stays in place. Choosing **Open a folder** in the project menu still opens an existing results folder.

## Choose a source

| Source | What to provide | How the scan works |
| --- | --- | --- |
| Local folder | Choose a folder in the desktop app, or paste its full path and click **Analyze project**. | Selecting a folder starts the scan immediately. Yoomi reads supported files locally without executing project code or installing dependencies. |
| GitHub repository | Enter a public repository such as `langchain-ai/react-agent` or its GitHub URL. | Review the download first. Yoomi reads the default branch through GitHub’s public archive endpoint. It uses no Git credentials and skips submodules. For private repositories, import a local checkout. |
| Remote folder | Select a [saved SSH computer](remote-gpu.md) and enter an absolute path or `~/project`. | After review, a read-only Python 3 scanner runs on the remote computer. It transfers selected source and configuration files and recognized data and log filenames to temporary local storage. Native Windows users can restart with WSL 2 for SSH. |
| Running service | Select a local port, saved model server or port on a saved SSH computer. | Review the exact endpoints and optional NVIDIA query. Approval takes one sample without prompts or API keys. The sample is saved locally. Use **Live monitor** for repeated measurements. |

For an external source, choose **Review import** and check the destination before **Approve and analyze**. Temporary GitHub and SSH files are removed after the scan. Changing the destination requires a new review.

## Read the map

Select a component to inspect its evidence. Hover over an arrow or cycle through the links below the map to see which file imports, declares, launches or configures a component. Drag the background to pan. Zoom with **+** and **−** or use **Fit to view**.

For example, a serving script with `vllm serve Qwen/Qwen3-8B --tensor-parallel-size 2` provides evidence of a vLLM launch command, a Qwen model reference and a tensor parallel setting of 2. Verify the active configuration on the serving host before drawing conclusions about performance. A GPU visible on that host may belong to a different process.

**What to check next** links the evidence to work you can review.

- Use **Connect an agent** to inspect an entry point and tracing adapter for a local checkout. Capturing a test is a separate action.
- Use **Inspect training** to read a detected local recipe or log. For a remote snapshot, choose a local copy in **Watch**.
- Use **Live monitor** to measure queue depth and GPU activity, then compare the same requests in **Benchmark**.
- **Open in Code** opens a local checkout. When one supported source file backs a component, Yoomi can show that file without attaching it to an agent request.
- **Review summary** shows the exact component summary and relationships before an optional agent request. The summary omits source paths, filenames and raw file contents. Check settings and hardware details before sharing. A configured agent can suggest an observation, a controlled experiment and a verification criterion. You decide whether to run it.

## Reopen and refresh

Choose a project in the project menu and open **Project overview**. The saved report includes its source location, scan time, relative file paths and detected settings. Reopening reads the saved report without contacting the source. **Rescan** or **Sample again** replaces it after a successful read. Reimporting the same source reuses its results folder. Distinct sources with identical names receive separate folders.

The scan targets up to 256 files, 256 KiB per source file and 8 MiB of source text in total. It stops at eight nested directories or 4,096 directory entries. GitHub downloads are limited to 32 MiB. The diagram prioritizes five representative files and twelve detected components. Select a smaller folder if the scan is partial.

The scanner skips hidden files, linked files, common credential filenames, dependencies, test folders and build outputs. It uses only the filenames of recognized datasets and training logs. Source and configuration files can contain sensitive values. Review the scope before transferring files from a remote computer. Dynamic imports, runtime parameters and components outside the scanned files may be absent from the map.
