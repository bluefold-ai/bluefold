# Reviewing and maintaining Yoomi

Start with one [open question](ROADMAP.md#now). A counterexample someone else can reproduce is a useful review, even if you’ve never submitted code.

## Areas

You can focus on one trainer, benchmark, report format or platform.

| Area | What you could look after | A question to ask in review |
| --- | --- | --- |
| Post-training | [Training adapters](bluefold/trainers.py) and [job tests](tests/test_trainers.py) | Does a change to a trainer keep held-out examples out of its training data? |
| Inference & GPU | [Model servers](bluefold/model_servers.py) and [remote recording](tests/test_remote_recording.py) | What happens when a server omits a token count? |
| Desktop | [Client preferences](ui/settings.mjs) and [packaged builds](CONTRIBUTING.md#desktop-builds) | Can someone open Settings by keyboard and return to an unsaved draft? |
| Research | [Paper citations](tests/test_paper_agent.py) and [replay tests](tests/test_paper_replay.py) | Can someone reproduce the claim with the same recording in Python and the browser? |
| Observability | [Trace imports](bluefold/trace_readers.py) and [privacy tests](tests/test_trace_readers.py) | Can an imported call inherit data from another session? |
| Agent evaluation | [Metrics](bluefold/agent_metrics.py) and [decision reports](tests/test_decision_report.py) | Does the report still flag a failing attempt when someone selects a passing one? |

## Offer a review

[Offer to review an area](https://github.com/yoomi-labs/yoomi/issues/new?template=review.yml). Name the part you can check, link an example if you have one, and say whether you’re available for one change or several. Here’s one way to ask.

> I can review the next inference benchmark change. I’ll check how the report treats a reply that arrived on time but failed its quality check. I can run the Python tests on Linux.

Agree on a first change in the issue. Leave technical feedback on the pull request where the author can act on it. Step back whenever you need to. A note about what remains unverified helps someone else take over.

## Who decides

- **Contributors** bring examples, reproduce results, write code or docs and review each other’s work. Link the evidence behind a proposed change.
- **Reviewers** take responsibility for a specific check. Explain what would block the change, distinguish suggestions from required fixes, and revisit the author’s response. Recommend whether it’s ready to merge.
- **Area maintainers** follow a topic across changes. They help set priorities, choose regression cases with contributors and explain design decisions in the public issue. To take this on, return to your review offer with examples of past reviews, follow-up work and a proposed scope. Agree on responsibilities with the project maintainers.
- **Project maintainers** resolve cross-area tradeoffs, record the reasoning on the issue or pull request, and make final merge and release decisions. Repository permissions and access to release credentials stay separate from these roles.

When two approaches disagree, try to find a small example that distinguishes them and record the result. Follow the [code of conduct](CODE_OF_CONDUCT.md) and [report security issues privately](SECURITY.md).

## Credit

Ask before featuring someone in release notes or on the website. Agree on the name or handle and the work to credit, including independent reproductions, test cases and reviews. People can decline additional credit. GitHub issues, comments and pull requests are already public.
