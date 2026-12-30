# Yoomi on GitHub

Use **Fine-tune LLMs. Speed up inference.** on the banner and this description for both the organization and the repository.

> Yoomi is an open-source desktop agent that runs experiments with Codex or Claude Code.

Follow the headline with the user's goal, the one change tested and the verdict on the same tasks. Name the model and hardware alongside any speed claim. Show regressions even when the score improves. Label simulations wherever they appear.

The [Banking77 trial](../../examples/post-training/banking77/) and [CLI assistant benchmark](../../examples/inference/docs-assistant/) supply the homepage examples. The site serves a copy of each recording in `site/assets/runs/` so readers can download exactly what the charts use. After replacing a recording, update its summary and run `pytest tests/test_site.py` to check the numbers and file copies.

| Surface | Source |
| --- | --- |
| Organization avatar | [avatar.png](avatar.png) |
| Organization profile | [organization.md](organization.md) goes in `profile/README.md` in the public `yoomi-labs/.github` repository. The image points to the main branch of this project. |
| Repository social preview | [github.png](github.png) |
| Repository README | [readme.png](readme.png) |
| Website link preview | [yoomi.png](../../site/assets/yoomi.png) |

The [app mark](../../site/icon.svg) stays simple at small sizes. The [line drawing](../../site/assets/loop.svg) is for large surfaces. With Playwright and Chromium installed as for the UI checks, run `node ui/scripts/brand-assets.mjs` from the repository root to regenerate the four PNGs.
