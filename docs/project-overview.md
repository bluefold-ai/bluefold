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

For an external source, choose **Review import** and check the destination before **Approve and analyze**. Temporary GitHub and SSH files are removed from disk after the scan. Yoomi keeps scanned source in memory for the three most recently used remote snapshots. Changing the destination requires a new review.

## Read the map

**Details** is on by default. Nodes show the functions a file defines, the paths a workflow can take, configuration values or measurements from a service sample. Use the chevron on a node to reveal more evidence. Follow **Workflow**, **Calls** or **Settings** on a node to open its internal map. Select **Expand map** for more room, then press **Esc** to return. Turn off **Details** for a compact view.

Select a component to open **Analysis**. It explains the detected behavior and suggests what to verify. **Links** shows direct incoming and outgoing relationships. **Files** lists the matching files, including files outside the overview diagram. Select a filename to read the code or use its arrow to inspect definitions and calls. You can search longer lists by symbol, setting or path.

The controls above the diagram depend on the available evidence.

| View | What you can inspect |
| --- | --- |
| Overview | Entry points, local imports, dependencies, models and infrastructure |
| Workflow | Declared steps, conditional branches, tools, return paths and exits in supported LangGraph code |
| Calls | Calls from a function or method to another symbol. Select a symbol to see its callers and targets within the file |
| Settings | Values declared in a recipe, constructor or launch command, with per-file explanations and source locations |

For example, import `langchain-ai/react-agent` and select **LangGraph → Workflow**. In the sample revision, **call_model** binds tools and invokes the model. Follow **Has tool calls** to **tools** and back to **call_model**, or **No tool calls** to **END**. Dashed arrows mark possible branches. The scan labels supported Python conditions when both outcomes are clear. For an older report, choose **Rescan** to collect this evidence. Select **Calls** to see the model invocation and tool binding. A runtime trace is needed to establish which branch ran and how often it repeated.

Hover over an arrow or cycle through links below the map. Drag the background to pan. Zoom with **+** and **−** or use **Fit to view**. Select a file node or line number to read the source beside the map.

### Read code in split view

The reader uses the same syntax highlighting, line numbers, **Find in file** and **Wrap lines** controls as **Code**. Citations highlight the referenced line. Open another file from the map or path menu to compare files in tabs. Up to eight tabs retain their reading positions. Use **Outline** to jump to a detected class or function. Drag the divider or use its arrow keys to resize. Double-click it to reset. In a narrow window the reader sits below the map. **Esc** closes search first, then hides the reader. Choose **Source** to bring the tabs back.

Local files are read from disk. If a file has changed, **Rescan** refreshes the analysis and line references. GitHub and SSH imports use the scanned snapshot. After quitting Yoomi or opening enough other projects to evict that snapshot, review the source and choose **Approve and load source** in the reader. Yoomi requests the imported GitHub commit when available and checks the returned revision before displaying files. If the remote source has changed, rescan it. Reading a file does not attach it to an agent request. Datasets and logs remain filename-only.

Python analysis uses syntax trees. JavaScript and TypeScript analysis recognizes common declarations, imports and call patterns. Computed routing, aliases, generated code and calls across module boundaries may remain unresolved. Each detail diagram shows up to 22 nodes and 36 links. The saved report retains up to 64 observations per file and 2,048 overall.

For example, a serving script with `vllm serve Qwen/Qwen3-8B --tensor-parallel-size 2` provides evidence of a vLLM launch command, a Qwen model reference and a tensor parallel setting of 2. Verify the active configuration on the serving host before drawing conclusions about performance. A GPU visible on that host may belong to a different process.

**What to check next** links the evidence to work you can review.

- Use **Connect an agent** to inspect an entry point and tracing adapter for a local checkout. Capturing a test is a separate action.
- Use **Inspect training** to read a detected local recipe or log. For a remote snapshot, choose a local copy in **Watch**.
- Use **Live monitor** to measure queue depth and GPU activity, then compare the same requests in **Benchmark**.
- **Open in Code** opens a local checkout. When one supported source file backs a component, Yoomi can show that file without attaching it to an agent request.
- **Ask agent** focuses the review on the selected component. It includes counts and numbered steps in place of symbol names. **Review summary** shows the project-wide summary and relationships before an optional agent request. The summary omits source paths, filenames and raw file contents. Check settings and hardware details before sharing. A configured agent can suggest an observation, a controlled experiment and a verification criterion. You decide whether to run it.

## Reopen and refresh

Choose a project in the project menu and open **Project overview**. For a report saved before detailed analysis was added, choose **Rescan** once. The saved report includes its source location, scan time, relative file paths and detected settings. Reopening reads the saved report without contacting the source. **Rescan** or **Sample again** replaces it after a successful read. Reimporting the same source reuses its results folder. Distinct sources with identical names receive separate folders.

The scan targets up to 256 files, 256 KiB per source file and 8 MiB of source text in total. It stops at eight nested directories or 4,096 directory entries. GitHub downloads are limited to 32 MiB. The diagram prioritizes five representative files and twelve detected components. Select a smaller folder if the scan is partial.

The scanner skips hidden files, linked files, common credential filenames, dependencies, test folders and build outputs. It uses only the filenames of recognized datasets and training logs. Source and configuration files can contain sensitive values. Review the scope before transferring files from a remote computer. Dynamic imports, runtime parameters and components outside the scanned files may be absent from the map.
