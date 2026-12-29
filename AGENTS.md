# Loopomi integration

- For UI work, edit `ui/` and preview with `.venv/bin/python checks/preview.py`. Leave generated `bluefold/web/` changes out of feature commits when integrating with the helper. Update notices for dependency changes.
- For a requested merge into main, use `python3 checks/integrate.py merge <branch>` in the clean main checkout. Append `--push` when the request includes updating origin/main. Use `plan HEAD` on the feature branch to see the affected checks.
- If the helper stops, review source conflicts, stage the resolutions and run `python3 checks/integrate.py continue`. Keep the full CI and release checks. See [CONTRIBUTING.md](CONTRIBUTING.md#merging-into-main) for details.
