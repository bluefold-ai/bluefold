# Research

Open **Research** in Yoomi. You can discover, save and read papers without a training project, GPU or agent account.

**Inbox** shows new papers and posts. **Library** holds your saved reading. **Questions** groups excerpts, reports and project results around something you want to improve. **Search & compare** finds and compares local passages. **Deep research** helps you search and compare sources. Choose a starting tab under **Settings → General**.

## Follow papers and blogs

In **Inbox**, choose **Load latest** for the popular papers of the last days from [Hugging Face Papers](https://huggingface.co/papers) and recent posts from 23 blogs, including Anthropic, OpenAI, Google DeepMind, Ai2, Hugging Face, PyTorch, vLLM, METR and Lil’Log. Everything is sorted into six topics: agents, pre-training, post-training, evaluation, inference and infrastructure. Switch between **Papers** and **Blogs**, and choose **Refresh** when you want newer entries. The same topics filter your library.

- **For you** lists what is close to the papers and posts in your library, closest first, and names the saved title it resembles. Yoomi compares titles, abstracts and topics on your computer, with the method of [arxiv-sanity-lite](https://github.com/karpathy/arxiv-sanity-lite). It works from the first saved entry and gets better with a few more.
- Select a title to preview its abstract or summary. Use **J** and **K** to move through the list and **S** to save the current item. Choose **Open reader** for the full reading tools. On narrow screens, **List** returns to the results. The external link opens the original in your browser.
- With the list and preview side by side, drag the divider or focus it and use ← and → to resize the list. Double-click the divider to reset it. Choose **Focus on source** to hide the list and press Esc to bring it back.
- In **Library**, choose **With notes** to find annotated items or **Offline** to find saved PDFs, paper text and blog pages available on this computer.
- Choose **Dismiss from inbox** to hide an entry. To undo it, open **Dismissed**, select the entry and choose **Restore to inbox**. You can restore only articles still in the latest feed. This leaves your library, saved excerpts and recommendation scores unchanged.
- Yoomi remembers list filters and selected IDs on this device. It keeps search text out of these settings.
- Plain word rules assign the topics, so an entry can be in several of them or miss one. A paper without a topic only appears under **For you**.
- Use the arrow beside **Refresh** to update a single source. The time beside **All feeds** records the last full refresh. If a source does not answer, Yoomi names it and keeps its earlier entries.
- A search also shows matching posts from the list you loaded.

## Collect evidence for a question

1. Open **Questions → New question**. For example, ask *Can we reduce retries without losing the tasks that only succeed on the last attempt?* You can also create a question while saving the first passage.
2. Choose **Find sources**. Select a passage in a preview, paper, PDF or blog post. Choose **Add as evidence**, pick or create a question and choose **Save evidence**. Each selection can contain up to 4,000 characters. Keep a PDF selection on one page. **Add to notes** still edits the private notes on a saved article.
3. Return to **Questions** or choose **Continue question** in Inbox. **Open passage** highlights the original text when Yoomi can locate it in the available copy. A blog excerpt reopens the cached text without loading pictures. If the source has changed, disappeared or was removed, the snapshot remains with its title, source link, quote and any saved context. **Original** opens the public page in your browser.
4. **Start deep research** prepares the question and up to eight available public summaries for review. Save a post to your library to include its summary. Review the selected versions, add other sources if needed and inspect what the agent would receive. Creating a report can link it back to the question. Clear the link checkbox to keep it separate.
5. **Link report** adds an existing report. Under **Reports and experiments**, inspect the current project's plans, decisions and regressions. Follow a plan to Improve, verify it on the same cases or open a matching regression. Switching projects changes the results shown here. Unlinking a report leaves the report and project history intact.

Questions, excerpts and report links live in the shared local research library. Saving evidence makes no agent request. A reader's selection records what they saw. The report checks quotations separately against the public summaries sent for synthesis. Deleting a question deletes its excerpts and links while keeping articles, reports, plans and decisions.

## Search and compare

Open **Search & compare** to search the material on this computer. Try a metric like *time to first token* or a method like *retry limits*. Results include saved papers, posts and question excerpts. A result labelled **Abstract** or **Blog summary** covers only that summary. Download the text or PDF, or open and save a blog post, to search the article. Private notes are excluded.

- Use **Open passage** to check the text in context. **Compare** keeps a passage selected while you search for more. The version, section or page helps distinguish similar sources. You can compare revisions manually.
- PDF search reads the text layer of downloaded files. Image-only scans need OCR elsewhere. Yoomi searches up to 40 files, 600 pages or 15 seconds per search, starting with papers without a text copy. The results show skipped PDFs. To use a PDF passage in an answer, choose **Add as evidence** and open **Questions → Compare evidence**.
- For a cited answer, select two to eight passages of at least 12 characters spanning at least two different works. You can combine library passages with saved excerpts from one question. Different revisions of a paper count as one work.
- Enter a focused question, choose an agent, then choose **Preview question**. Review the question, titles and passages before choosing **Send selected passages**. This can send article text or saved excerpts to a provider. The selection excludes unselected passages, surrounding text, notes and project cases. Changing the agent or source requires another preview.
- Open the cited passages to check the answer. Yoomi checks that quotes appear in the selected text and that agreements and conflicts cite distinct works. Read the limitations before deciding what to test. An exact quote cannot establish that the interpretation is correct.
- **Answers** reopens previous comparisons locally. An answer retains copies of its selected passages even after you delete a source or question. Choose **Delete answer** to remove that copy. Open **All questions** to see answers beyond the current question.

### Investigate selected passages

With two to eight passages selected, enter a question and choose **Investigate**. Review the recipient and every passage the agent could read, then choose **Start investigation**. This approval covers up to six model requests and five passage reads within five minutes. Your provider may charge for each request. **Preview question** still offers a single request.

The agent first sees the question, titles and labels such as P1 for a passage and W1 for a work. It chooses one passage at a time. Each follow-up can include the text of all passages opened so far. The agent can read only the approved selection. After reading at least two works, it can report findings with exact quotes or explain what evidence is missing. Open the citations to check the interpretation.

Choose **View evidence** for the text of a check or **Run activity** for the sequence of requests and reads. Closing the dialog leaves the investigation running. **Investigations** reopens history across this library. **Stop investigation** prevents further requests. Your provider may still bill a request already sent. The question, opened passages and result remain unencrypted in the local `agent-runs` folder even if you delete the sources. Choose **Delete investigation** to remove the record.

## Test a method you read about

Open **Ask agent → Apply** and choose a passage. With a project open, choose the comparison under **Test against a saved baseline**. This path takes only the passage into the experiment. Choose the baseline and settings there. To supply your own passage, select up to 4,000 characters in a paper or post and choose **Try in project** in the reading assistant. In a PDF, select text on one page at a time. You can also start from a highlight or a question’s saved evidence. Yoomi checks for a single matching method locally. You can switch areas before saving. The project supplies the baseline and you choose the new value.

| Area | Baseline | What to review |
| --- | --- | --- |
| Agent | A failed regression case with a recorded retry and no active plan | Set a limit of 0–3 retries on eligible reads. Inspect cases that passed after a retry. Review the patch before approving a workflow. |
| Inference | A finished benchmark with a reachable configuration and at least two cases | Compare the original load with a new concurrency on the same baseline endpoint. Review prompts and request count before sending. Compare passes, throughput, latency and cost when pricing is available. |
| Post-training | A completed local training run | Change only the step limit. Review the model, data and fixed settings before saving. Start training separately and compare on the same practice cases. |

Saving a draft keeps the selected quote in this project. It does not start a workflow, send benchmark requests or train a model. Open **From this passage** to revisit linked work. On a result, expand **Reading method** and choose **Open in reader** to return to the passage while the source is available.

### Review a plan and its results

Yoomi suggests a retry limit, concurrency or training step count locally from your passage and baseline. Read the reasoning before saving. A fixed step limit can test a shorter training budget. It cannot reproduce an adaptive stopping rule.

Choose **Review with agent** to check the suggestion with your preferred agent. Inspect the passage, optional goal, allowed values and aggregate evidence before choosing **Send for review**. Applying a suggestion only edits the draft. You still approve execution and any experiment budget separately.

After a comparison, Yoomi checks for lost passes, incomplete answers and missed targets. Choose **Explain results** to share the displayed aggregate findings with an agent for a follow-up test. This request excludes the passage, prompts, answers and project files. A provider response cannot change a verdict or start a follow-up.

### Start from a project result

Choose **Find research** in Research or Experiments. Select an unplanned regression failure, a completed benchmark or a finished local training run. You can also start from a supported result in its workspace. Check the measurements and matched words for each passage. A missing tool result, a retrieval error and an incomplete reply lead to different suggestions. Failures without a measured retry open an editable case plan.

Yoomi searches saved text, question excerpts and the last inbox on this device for relevant English or Chinese terms. It shows one matching passage per source. A match tells you what the source discusses. To test whether it helps, choose **Try in project**. The selected result becomes the baseline.

Expand **Project fit and cost** to check the setting, estimated work and proposed diff. You can select a local source folder and a Python, JSON, TOML or YAML file. Yoomi checks simple numeric settings without running or editing the file. When a matching declaration is unambiguous, choose **Review in Code** to prepare a separate task. Check the active configuration before sending. Missing time or price data means the cost is unknown.

### Run a bounded experiment

Start from a saved draft. Review every allowed change and the total budget before approving the first round.

| Workspace | What changes | What to check |
| --- | --- | --- |
| Agent | **Explore retry limits automatically** in a compatible workflow. Choose the allowed retry counts, rounds and seconds. | Each round runs against the same regression suite. A lost pass stops the experiment. Additional limits are exploratory and leave the original plan intact. |
| Inference | **Automatic comparisons** varies concurrency within the approved range. | Review prompts, endpoint, rounds, request and output limits and time. Yoomi stops on a missed quality target or regression. Check throughput alongside p95 latency. Each round measures a setting once, so repeat the comparison before relying on a small gain. |
| Post-training | **Auto training with a budget** on the ready local draft starts at the planned step count. | Review the minutes and allowed intermediate step counts toward the baseline. Compare practice answers and keep the test set separate. |

Cancel a running task to stop further work. Requests already sent can still incur charges. Resource limits bound the work Yoomi schedules. Price estimates use available measurements and rates. They cannot cap a provider's invoice. Review the results before adopting a change.

### Reuse a tested setting

Open **Reusable methods** in Research or Experiments. Review the evidence and choose **Share setting** to make a verified value available to other projects on this device. Eligible results include kept retry improvements, repeated throughput gains without worse p95 latency, and comparable practice gains without regressions. Sample demonstrations do not qualify.

Only the area and numeric setting are shared. Source passages, prompts, endpoints and project details stay out of this list. Choose **Try here** in another project to review the setting against that project's own baseline. Removing a shared setting leaves existing experiments intact.

### Plan a change for a failed case

1. In **Try in project**, choose **Agent** and **Plan a change for a failed case**.
2. Choose a failure. Yoomi shows its baseline, the regression cases to repeat and previous passes to protect. An existing plan opens for review. For a new plan, Yoomi matches common methods to local templates. If nothing matches, adapt the suggested starting point to the passage.
3. Optionally choose **Draft with agent**. Describe the desired behavior without private details. Review the selection and description, choose an agent and click **Send for draft**. Those two fields go to the agent with drafting instructions. Yoomi excludes the case record, reference answers, notes and reading chat. Usage charges may apply.
4. Edit the change, metric and target. For a regression failure, the initial goal requires one more passing case. To meet a numerical goal, the selected failure must pass and all previous passes must hold. **Save experiment** checks that the baseline has not changed, then stores the plan and source in this project. Saving makes no code changes or agent requests.
5. Use **Review prompt trials** for a prompt plan on a regression case, or **Edit code** to review a code change. Each has a separate preview and approval. Choose **Verify change** to compare results on the original tasks. In **Experiments** you can reopen the plan. Expand **Reading method** on the case or a saved decision to see the original selection.

The project keeps its copy of the selection even if you delete the library item or highlight. Case names and results stay out of the shared reading library.

## Start from a failed case

1. In **Monitor**, open a failed task and choose **Research this failure**. Describe the behavior you want to improve without private details, or select an existing question. You can also use **Questions → Link failure** with a project open.
2. **Project cases** shows the current baseline version and previous passes to protect. The link lives in this project. Other projects share the question and public reading library but do not receive its cases, answers to evaluation tasks or experiment history.
3. Use **Recommended reading** to rank cached articles against the question, its excerpts and feedback. **Useful** promotes similar sources. **Exclude** hides an entry for this question and lowers similar results. Undo either vote in the preview or **Excluded** list. No search terms go online. Choose **My library** under **For you** for the original recommendations.
4. Save a small, testable change under **Plan a change**. Choose **Edit code** to review a patch, or save a prompt on a regression case to [run controlled trials](research-trials.md). A trial compares the current and proposed instructions on the same inputs. It stops on a regression, an unverified result, an error, a stop request or the selected trial limit. Confirm the provider and maximum number of requests before starting. A request limit does not cap the amount billed.
5. Use **Verify change** to inspect results on the original cases. A change can improve the aggregate score while breaking a previously passing case. Check those regressions before deciding what to keep.

## Check a code change

Open **Edit code** on a linked plan. Choose the source folder, select the files needed for the change, and review the exact request before sharing it with your agent. Existing limits of eight files and 128 KiB total apply. The editor holds the proposed changes in memory. **Check draft** compares Python and JSON syntax locally without executing project code.

For a behavioral check, include self-contained standard-library Python tests and their local imports in the selected files. Leave the tests unchanged. Use `test.py`, `test_*.py` or `*_test.py` with importable module names. Review the draft, then explicitly approve **Run paired tests**. Each of the two runs receives only the selected Python files in a separate disposable container. No network or host directory is attached. Each run has a limit of 8 seconds of test time, one CPU, 192 MiB and 200 tests. Startup and cleanup take additional time. The comparison requires identical test IDs. **Stop tests** cancels the pair and keeps the draft.

Paired tests require a local Docker daemon on `/var/run/docker.sock` and the pinned Python 3.11.14 slim image `python@sha256:c8271b1f627d0068857dce5b53e14a9558603b527e46f1f901722f935b786a39`. Yoomi never pulls the image or installs dependencies. If the runtime is unavailable you can still review the diff and check syntax. Only **Apply changes** writes the selected files. **Undo changes** restores them if nothing else has changed them. Use your own project checks for other languages, dependencies and end-to-end behavior.

## Find something worth testing

1. Enter two to four keywords, such as “agent evaluation”. **Search** retrieves up to 12 recent papers. For a known paper, paste a numeric arXiv ID or an arxiv.org abstract, PDF or HTML link and choose **Look up**.
2. Select **Use agent** to enable a review, then choose a signed-in program or a configured model server beside the search button. Reading guides, study plans and reports each have their own picker. Choose **Set as default** to reuse a choice for new tasks. See [agent setup](../README.md#your-agent-your-own-sign-in). Native Windows supports search and reading. For agent calls, use [WSL 2](desktop.md#windows).
3. Enter an optional question like “How can we reduce cost per successful task without lowering task completion?” **Suggest keywords** sends that question to your agent. Check the proposed public search terms before continuing.
4. Choose **Search & review**. Yoomi queries the index and gives the agent the topic and public metadata. The agent can select up to four papers. If the review fails, you can still inspect the source results. You can also create a guide from an individual abstract.
5. Open a recommendation to inspect the supporting excerpt, proposed experiment and limitations. Choose **Save picks** for the shortlist or use a bookmark for one paper. Save a separately generated guide with **Save guide**.

The [arXiv API](https://info.arxiv.org/help/api/user-manual.html) supplies recent submissions in selected AI, language, machine learning, multi-agent and software categories. All search words must match. Try fewer terms if a search comes back empty. [Hugging Face Papers](https://huggingface.co/papers) can supply arXiv records if that service fails. Coverage and ordering can differ. Results show the original submission date and the source. Check the version on arXiv before citing a result.

## Deep research

Use **Research → Deep research** when a decision depends on several sources. For example, *Can we reduce retries without losing successful tasks?* You can set this as the first Research tab in **Settings → General**.

1. Enter a study question. Type your own terms or choose **Plan searches** to send just the question to your [selected agent](../README.md#your-agent-your-own-sign-in). Review the suggested questions and remove any private details from the keywords.
2. Choose **Public papers** for keywords or an arXiv ID. **My library** searches titles, IDs, sources, abstracts and blog summaries on this computer. Leave a library query blank for up to 48 recent publications. You can mix the two scopes in successive searches. A batch runs up to four queries in order. Stop after the current query to keep partial results.
3. Select two to eight sources. You can also choose **Add to study** beside a paper in Inbox or Library, or beside a saved blog post with a summary. Expand a title to check the summary. Use **Read paper** to open the reader and **Back** to return. Multiple revisions of a paper count once. Yoomi keeps the first version in the study.
4. Open **Search history** to see which searches failed, returned nothing or contributed no selected work. Choose **Edit and retry** to rerun just one search in its original scope. Each attempt, including a failed one, counts toward the limit of 24. Filter results by search or by terms in the public metadata. **Selected only** shows your shortlist. A hidden selection still counts.
5. Choose **Review sources** to inspect what the agent will receive. **Create report** sends the question and the selected public records. Planning and synthesis can each cost money. If the agent finds insufficient evidence, check the details and use **Review suggested search** when available. No report or plan is saved in that case.
6. Check the findings and [test a change](#check-the-findings-against-your-own-agent).

### Resume work offline

**Save draft** keeps a copy of the question, plan, scope and selected sources on this device across projects. It excludes unselected results, previous searches, case links and agent approvals. **Saved drafts** opens a copy for a fresh round of searches. Identical saves share a draft. Paper summaries are preserved. A post that changed or left the library is omitted with a warning. Delete a draft without affecting reports or the library.

**Saved reports** holds the question, search history, agent, requested model, selected public summaries and response. Reopen a report offline, export it with **Save Markdown**, or delete it. **Review follow-up** starts with the previous selection and editable search terms. It leaves the original report and search history intact. **Compare with previous report** shows the earlier limitations and any added, updated or removed sources. The earlier findings and your assessments stay out of the new request. Choose **Unlink** before synthesis to keep the new report independent. Search, drafts, reading and assessment work without calling an agent.

### Check the findings against your own agent

Expand a source under a finding or choose **Show all evidence**. Choose **Show full abstract** to read a highlighted passage in context. Yoomi checks that the quoted words occur in the supplied summary and requires at least two cited sources overall. Read the originals to assess whether the conclusion follows. Record **Supports claim**, **Unclear** or **Contradicts claim** under each finding. Choose **Unreviewed** to clear an assessment. These judgments are included in the report's Markdown export and stay out of agent requests.

With a project open, choose **Review change** and select a case. A warning identifies any findings you questioned that cite the proposed experiment’s source. Existing case plans are protected. Optionally attach the paper. When you choose to save a new paper, **Open change plan** adds it to the library. Review the proposal, metric and target. Use **Set a suite goal** to define a numerical test. The report link is selected by default and can be removed independently of the paper.

Choose **Save change** to open Improve. Apply the change to a test version and [verify on the same cases](eval.md#plan-and-verify-a-change). For a retry policy, compare cost per successful task and check cases that previously succeeded only after the final retry. A higher total pass count can hide a newly failed case.

**Open research report** returns from a plan or decision. **Experiments in this project** lists linked open plans and saved decisions, including the recorded suite results when available. Follow a regression to Diagnose if its trace still matches the saved revision. A decision reflects a person's judgment. Its evidence and goal status are shown separately. Reports draw on the active project only. Case results and decision notes stay out of the research Markdown export.

Removing a library item leaves question excerpts and report snapshots intact. Deleting a report removes its assessments and makes its links unavailable. The plans, decisions, library items and exported files remain.

## From a paper to an experiment

[Open the self-consistency demo](https://yoomi-labs.github.io/yoomi/paper/) to follow one idea from a published paper to a local change plan.

1. Look up [2203.11171v4](https://arxiv.org/abs/2203.11171v4) in **Research**. Read Section 2. Write down the proposed change and the criterion for keeping it.
2. Compare one greedy answer with a vote over five sampled answers on the same 16 problems. Select **Question 2** to inspect the numerical correction. Then try **Question 1**. What did the parser miss?
3. [Create a Yoomi project with the recorded answers](../examples/paper-to-experiment/README.md). The optional `--save-paper` flag saves the arXiv record and attaches its citation. Choose **Verify change** and compare the suite goal with the release review.

### More papers to try

Try [τ-bench](https://arxiv.org/abs/2406.12045) or [AI Agents That Matter](https://arxiv.org/abs/2407.01502) for evaluation and [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) for training. These are starting points, separate from live search results.

- **Eval** — Select the same held-out cases for both versions. Write down one change, a deadline or cost cap, and a success criterion. Use [Regression and repeated trials](eval.md) to compare outcomes, failures and cost per pass.
- **Train** — Keep the model, data split and evaluation settings fixed. Change one training choice and check the held-out results. Review any preference pairs before using them.

A guide is based only on the abstract. Yoomi checks the returned identifiers and the exact text of each excerpt. These checks cannot establish the validity of a scientific claim or predict a result on your tasks. Read the original, inspect the experimental setup and reproduce the comparison. Research never starts a run or adds training data.

### Try a small study in your browser

Start with a question you can check on the [simulated refund agent](https://yoomi-labs.github.io/yoomi/#stability). Does returning `unknown` when a receipt is missing prevent false confirmations while preserving valid ones?

1. Hold the eight cases and their expected answers fixed. Choose **Retry once**. Read each column across all three runs and note which cases change.
2. Choose **Return unknown**. Count how many cases pass every run. Check the cases with a valid receipt as well as the two missing receipts.
3. Save both Markdown reports. For **Retry once**, 22 of 24 executions pass, but only 6 of 8 cases pass every run. For **Return unknown**, all 8 pass every run. The second run deliberately injects a retry timeout. The example tests a fallback rule and cannot estimate failure rates for a real model.

For a follow-up, try to disprove the result. What happens when the first lookup fails but the retry returns a valid receipt? [Propose an experiment](https://github.com/yoomi-labs/yoomi/issues/new?template=experiment.yml) with an invented input, a baseline and a check that someone else can run.

## Keep several sources open

Choose **Focus mode** above the reader to hide the workspace navigation. Use **Exit focus mode** to bring it back. Escape closes an open panel or search first.

Choose **+** to browse the Inbox or Library while keeping your place. Open another source, then use the tabs to switch. **Split view** puts the current source beside another open tab. With just one tab, choose a second source from the list. Click inside either pane to search it. If the reader is narrower than 840 pixels, Yoomi shows one pane until there is room for both. Focus mode can make room on smaller screens.

Tabs, unsaved drafts and conversations stay in the current window. Save notes or highlights before closing it.

## Read a paper

Select a result or saved paper and choose **Open reader**. The top bar keeps **Overview**, **Text** and **PDF** within reach. The first time you choose Text or PDF, Yoomi saves the paper and requests that format from arXiv. Once downloaded, both copies work offline. Switching views preserves draft notes.

- **Overview** shows the abstract first. Expand long author lists, review an optional agent guide or write private notes.
- **Text** gives you a single column with adjustable type. Open **Contents** to jump to a section. The footer shows your section, scroll progress and estimated reading time remaining. Yoomi typesets supported formulas and keeps unrecognized expressions as plain text. Click a figure to enlarge it. Press **+** or **−** to zoom, drag to pan and press **0** to fit. Use **PDF** if arXiv has no HTML version or a diagram is missing.
- **PDF** shows the original pages. Jump by page number or use **Contents** when the file includes an outline. Follow an internal citation and choose **Back to page** to return. Open **Zoom options** to fit the width, fit a page or use actual size. Click the percentage to reset. Trackpad pinch also works.

On an older text copy, choose **Load figures from arXiv** below the title. Yoomi checks that the article still matches your saved text before adding figures. Your notes, highlights and passages stay in place.

When you first download the text or add figures, Yoomi loads images as you scroll. Reopening a saved paper uses local copies. Choose **Load figure from arXiv** for a missing image or **Retry** after a failed download.

Use **Aa** to change the reading font, size and line spacing without changing the interface. For paper text, abstracts and posts, choose **Compact**, **Wide** (default) or **Full** to adjust the column width. Yoomi remembers these choices in **Settings → Appearance**.

Hover over a linked citation or focus it with the keyboard to preview the reference. Yoomi checks your library for the abstract and related titles. **Look up abstract** sends the cited ID to arXiv when an ID is available. Older text copies need an unambiguous numbered reference. PDF previews need an internal link to a readable bibliography entry. Clicking a PDF link still jumps to the target.

Use **⌘F** or **Ctrl+F** to search an open text or PDF. Enter advances to the next match, Shift+Enter goes back and Escape closes search. In a paper's text or a blog post, **Back to passage** retraces jumps through headings, internal links and searches. A search counts as one jump even if you visit several matches. In a PDF use **Back to page** after following a citation, choosing an outline entry or typing a page number. Each view remembers up to 20 jumps while open.

Select a passage in a saved item and click **Add to notes**. The excerpt joins your private draft. Edit it in **Notes**, optionally choose **Mark as read**, then click **Save notes**. Yoomi remembers the last view, approximate text position and PDF page separately. Scrolling to the end leaves the read flag unchanged.

Find saved papers and posts under **Library** by topic, title, author, source, summary, ID or note. Use **Unread only** to narrow the list. The Library topic is independent of Inbox. Removing a paper deletes its notes, guide, text, PDF and reading position. PDFs up to 100 MB are displayed with [PDF.js](https://github.com/mozilla/pdf.js).

## Read a blog post

Select a post and choose **Open reader** to read it in the window. Yoomi downloads the page from the blog and shows the article with its pictures, tables, code and formulas, without the menus around it. Choose **Save to library** to keep the page and its pictures for offline reading, and **Notes** to write beside it.

- Jump between headings with **Contents**. After following an internal reference, choose **Back to passage** to continue reading. Saved posts remember your approximate scroll position.
- **Original** opens the post in your browser. Use it for paid posts, where a blog only sends the free part. A video, an interactive page or a chart that only the blog itself can draw leaves a link in its place.
- Figures fit the reading column and tall images fit within the reading area. Small icons stay in line with the text. Use **Aa** to adjust the font, size, spacing or column width.
- Click an image or focus it and press Enter to enlarge it. Zoom in and out with **+** and **−**, then drag to inspect a detail. Long screenshots start at the top when you zoom in. Choose **Fit image** or press **0** to see the whole figure. Escape returns to your reading position. The viewer uses the downloaded image and shows a still frame for animations. When a thumbnail links to an image file, **Open original image** opens that link separately.
- A post you save from the list is available offline once you have opened it. The library then shows **Offline page**.
- A post that you read but did not save is deleted at the first refresh after a day.

[Defuddle](https://github.com/kepano/defuddle) finds the article in the page, [DOMPurify](https://github.com/cure53/DOMPurify) removes everything active from it and [Temml](https://temml.org) sets the formulas.

## Highlight and translate

Select up to 4,000 characters. Choose **Highlights → Highlight selection** or **Highlight passage** in the assistant. Add an optional private annotation and choose **Save highlight**. To keep a particular question and answer, choose **Save exchange with highlight** beside the reply. You can attach up to 20 exchanges individually.

Open **Highlights** in the same source and view to jump back, edit the annotation or delete the highlight. The quote remains available there even if Yoomi cannot match it to the current text. An abstract, a reading copy and a PDF each have their own highlights. Removing a source from Library leaves saved highlights and evidence on this computer. Delete unwanted highlights separately before removing the source.

Choose **Bilingual reading** to compare a paragraph or selection with its translation. In PDFs, select text on one page. English is the default target. Select **Chinese** to request a translation into Simplified Chinese. Choose an agent and review the passage. Only **Translate passage** or **Translate again** sends it with translation instructions. The request excludes notes and conversation history. The provider may charge for usage.

Use the arrows to move between paragraphs. The panel keeps up to 100 translations while the view stays open. Yoomi substitutes markers for supported inline formulas and code in a paragraph, then restores the originals in the translation. If the markers change, retry with a different agent. Check terminology, numbers and PDF text against the original.

## Ask about a paper or post

Choose **Ask agent** in a preview or reader. You can start any of the four actions without selecting text or sending a question first. Switching actions keeps your question and task drafts separate.

| Action | What you can do |
| --- | --- |
| **Understand** | Draft a summary, check a claim or ask about the current PDF page. Inspect the passages above the composer, choose an agent and send. Use the page buttons under the reply to return to the evidence. |
| **Investigate** | Edit the study question and search terms, optionally pick more sources from your library, then choose **Open Deep research**. Review the selected public summaries before searching or generating a report. An existing study asks for confirmation before replacement. |
| **Apply to project** | Pick a passage and a project area. Adapt the goal to your own baseline. **Plan with team** prepares a project review. **Open in Code** drafts a request for a minimal diff and regression test. Review the folder and files before sending. |
| **Reproduce** | Name one result and set a target time for planning. The draft asks the team to match the baseline, data, hardware and metrics, flag missing details, and identify any proxy experiment. The time estimate reserves no compute and does not enforce a runtime limit. |

**Investigate** uses the paper’s abstract or a saved post’s public summary of at least 12 characters. For an unsaved post or a short summary, the title seeds the question and search terms. The study excludes private notes, selections and chat history. For full-text comparisons, use **Search & compare**.

**Apply** and **Reproduce** offer the original passages shared with the last answer, along with suggestions from the document. You can also choose **Use this page** in a PDF or select your own text. Check the quote in the draft, especially for long passages that may be shortened. Opening a draft does not call an agent, edit files or start an experiment. To compare a setting on a saved project baseline, see [Test a method you read about](#test-a-method-you-read-about).

### Control what the assistant reads

With **Auto**, a broad question about an open paper looks for the method, measured results and limitations. A post overview samples the beginning, middle and end when available. More specific questions search for relevant text, including numbered figures and tables. You can ask for an answer in another language. In a preview, only the title and available abstract or post summary are attached.

Switch to **Overview** to use representative passages, **This page** to follow the visible PDF page, or **Abstract only** or **Summary only** to exclude body passages. Expand the row above the question to review what will be shared. Choose **Remove document** to chat without it. **Include paper** or **Include post** restores it.

Search runs on this computer using keywords and Chinese and English research terms. It checks up to 300 PDF pages and about two million characters. A numbered page request goes directly to that page. The assistant can receive the title, up to 4,000 characters of summary and up to three passages of 1,200 characters each. It receives extracted text, including matching captions, without image pixels. Scans and long documents can have gaps. If no passage matches, check the fallback above the question or select text yourself.

Selecting text opens **Reading assistant** beside the source or below it in a narrow window. Your Notes draft stays intact. In **Bilingual reading**, selections stay in the translation panel until you choose **Ask agent**. You can quote text across PDF pages for chat. For a highlight, saved evidence or an experiment, select text on a single page.

Write a question or use **Explain**, **Translate** or **Summarize** on a passage to start an editable draft. Choose an agent and press **Enter** to send. **Shift+Enter** adds a line. You can also use the send arrow, **⌘Enter** or **Ctrl+Enter**. Press **Escape** to hide the panel and **Ask agent** to reopen it.

**Show in source** returns to the quoted words and briefly highlights them. For a selection spanning several PDF pages, the reader jumps to the first selected line and marks the rest as you read on. Your conversation and draft stay open.

An attached selection replaces the automatic document context. **Remove passage** returns to the previous conversation and keeps your draft. When a new selection could change an existing conversation, choose **Use new selection** or **Keep current**. Drag the divider to resize the panel or double-click to reset it. To copy text without opening the panel, turn off **Open assistant on selection** in **Aa** or the assistant's **…** menu.

Nothing goes to the agent until you send. The request includes your question, the displayed context and up to three recent exchanges from the same conversation, agent, model and account. Removing the document also excludes earlier document exchanges from the next request. Passage questions have a separate history. Private notes stay local. Yoomi records usage without saving a transcript. Your provider may retain requests.

For a saved item, use the notebook icon beside the passage to add just the quote to your private draft. Beside a reply, **Add exchange to notes** includes the quote, question and answer with an agent label. Review your draft and click **Save notes** to keep it. Only the original passage can be added as evidence.

## Data and accounts

- Opening Research or Library contacts nobody. **Load latest** and **Refresh** read the public feed of each blog and the daily list of Hugging Face Papers. These requests contain the version of Yoomi and nothing you typed. For Anthropic, which has no feed of its own, Yoomi reads the feeds that [rss-feeds](https://github.com/Olshansk/rss-feeds) publishes on GitHub.
- Downloading **Text** or **PDF** sends the arXiv ID to arXiv. The text reader requests figures only from the paper’s directory on arXiv. It keeps up to 64 MiB of images per paper in the local library. Removing the paper clears its images. Links inside a paper open in your browser. Yoomi never runs scripts from a PDF.
- Opening a post asks its blog for the page, and the servers named in the page for its pictures. They see your IP address and the version of Yoomi, and no cookies. Scripts, forms and embedded frames in the page are removed before it is shown.
- In Inbox, search keywords or the requested ID go to the public index. **Search & compare** runs locally until you explicitly submit an agent question. Preview and edit agent-suggested terms because those terms may reflect your private research question.
- Choosing an agent uses the existing [agent setup](../README.md). Discovery can contact configured providers. The selected program handles sign-in and may use a paid plan. To rank papers Yoomi supplies the question or search topic, public titles, IDs, dates and abstracts. Private reading notes, article bodies, run data and trace contents stay out of the prompt. Only use programs you trust.
- The library, highlights, research questions, comparison answers and saved reports live in `$YOOMI_HOME/research.sqlite3`, normally `~/.bluefold/research.sqlite3`, and are shared across projects for that data folder. PDFs are in `papers/`, pages of posts are in `posts/` and the last list of papers and posts is in `reading-list.json` in the same folder. All of it is local and unencrypted. Unsaved search results expire with the service or when evicted. The [Python API](api.md#research) uses the same library.
