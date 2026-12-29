# Publishing a desktop update

The [update index](../site/updates.json) has two version fields. `version` identifies the newest application and its release tag. `desktop` identifies the full installers. Use unique, increasing stable `X.Y.Z` versions for both release types. Keep all previous tags intact.

| Release | Example `version` | Example `desktop` | Assets | GitHub Latest |
| --- | --- | --- | --- | --- |
| Full desktop | 0.2.1 | 0.2.1 | Five installers, wheel, checksums and signed manifest | Moves to this release |
| Application patch | 0.2.123 | 0.2.1 | Wheel, checksums and signed manifest | Stays on the full desktop |

The example versions above are illustrative.

## Official announcements

The public feed is [bluefold/announcements.json](../bluefold/announcements.json) on `yoomi-labs/yoomi`’s remote `main`. A release includes the snapshot from its build. Clients with the notification bell can fetch later announcements independently of releases. This reaches every compatible installation that checks, regardless of project or account. Automatic checks require opt-in. Closed clients can catch up while the message is active.

1. Use a new lowercase ID for every message, including replacements. Keep the text public. Never include tokens, customer details or private links. Preview the exact message locally.

   ```sh
   python3 checks/announce.py add reader-tips --title "Reading tips" --body "Open Aa to choose your reading background." --days 7 --preview
   ```

2. Remove `--preview` to edit the local file. Run `python3 checks/announce.py check` and inspect `git diff -- bluefold/announcements.json`. The default lifetime is seven days from composition in UTC. Optional levels are `info`, `success`, `warning` and `error`. Titles and bodies are plain text. The file holds at most 50 announcements and 64 KiB.
3. Review and merge the feed change into remote `main` to publish. No release tag or website deployment is needed. Confirm the message with **Notifications → Check now** on a compatible client. GitHub caching can delay delivery.
4. To withdraw an item, run `python3 checks/announce.py withdraw reader-tips` and publish the reviewed change in the same way. Clients remove it on the next successful check. Offline copies expire locally.

The CLI command `yoomi notify` only writes to the current machine’s inbox. Local senders cannot set the official source, change the feed URL or post to other installations.

## First Yoomi desktop release

Bluefold 0.2.3 and its 0.2.4 patch use runtime 5. The Yoomi source tree changes the Python distribution, installer names and updater, and uses runtime 6. These changes require a full desktop release. The old updater requests `Bluefold-update.json` and expects Bluefold asset names. It cannot install a release that supplies `Yoomi-update.json` and Yoomi packages.

Before tagging the first Yoomi release, follow the full desktop steps below and check the transition.

1. Choose a version newer than 0.2.4. Set both update index fields to it. Leave the published Bluefold assets and tags intact.
2. Include the manual installation steps in the changelog, website and [desktop guide](desktop.md#updating-yoomi). Point existing users to the full installers in the new release. Explain how to keep their project folders and how to [replace a separate CLI](desktop.md#command-line).
3. Test the candidate installer with a disposable Bluefold profile and a project created in Bluefold. Quit the old app, install the candidate manually, then check the running version, reopen the project and restart offline. For subsequent patches, use this first full Yoomi release as the base until a newer full desktop ships.

## Choose the release type

For either type, update `version` in `site/updates.json`, `pyproject.toml` and `bluefold/__init__.py`, the first `## X.Y.Z` entry in `CHANGELOG.md`, and the application links in the README and desktop guide (wheel, CLI tag and release notes). Review the built UI in `bluefold/web/`. A release tag must be `vX.Y.Z` at the reviewed commit.

**Full desktop.** Set `desktop` to the same version. Update `desktop/package.json`, both root versions in its lockfile, the installer links, installer checksums link and website text. Increase [the runtime number](../desktop/update-runtime.json) for changes to Electron, native libraries, the interpreter, bundled dependencies, WSL, the updater or other files required outside the wheel. This makes older desktops offer the installer. The published build uses `npm run build:release`. Keep the published ID and profile name stable. A plain `npm run build` produces [Yoomi Dev](../CONTRIBUTING.md#desktop-builds).

**Application patch.** Change only the patch number within the same major and minor series. Keep `desktop`, the desktop package and lockfile, runtime, installer links and installer checksums at the current full release. The universal wheel contains the complete UI and Python service, so a user can skip intermediate patches. Use a full release if the application needs a different runtime or new dependencies.

Run `python3 checks/patch_compat.py 0.2.1` with the real base version before tagging. The base tag must be a full release and an ancestor. CI compares production desktop files and packaging metadata against that tag, checks the wheel against the tracked source and launches the updated service with Python 3.12 and the pinned desktop dependencies. A failure blocks publication. Never override the check by changing only the advertised base.

The client checks GitHub Latest for a full upgrade first. When none is newer, GitHub Pages can suggest an application version for the current full desktop. Only the signed manifest from the corresponding GitHub tag authorizes the wheel. It covers the version, runtime, schema, filename, size and SHA-256. Full releases use schema 1 and list all six packages. Patches use schema 2 and list one wheel.

## Prepare the release candidate

Push the reviewed version bump and a final `## X.Y.Z` changelog heading to `main` together. The [Release workflow](../.github/workflows/release.yml) runs the main checks once. When this version is newer than the latest public release and has no existing draft, it also prepares the wheel. Only a full release schedules the five installers. Three groups of browser tests and the desktop updater tests run in parallel in both cases. Other main commits still run the checks. Pull requests run [Checks](../.github/workflows/checks.yml) without release permissions.

Windows waits for its native tests and the WSL runtime. Both Mac architectures and Linux can start independently. A Mac request that waits 120 seconds without a runner also tries the other hosted image for the same architecture. The first assignment wins. The coordinator cancels only an unassigned request. If both machines start, both must pass. A failed test stops the release. See the linked **Desktop clients** runs for individual Mac logs.

The build caches downloads by platform, architecture and dependency inputs. It checks the pinned Python archive digest on every use. Each build still makes a fresh runtime and tests the actual installers. The service keeps release artifacts for two days.

To rehearse without creating a draft, manually run **Release** on a branch with the finalized version. After it succeeds, run it again on that same commit with **Rehearse promotion** selected. The second run rechecks package bytes against the first run’s checksums. If no eligible source is available, it builds fresh packages. Only a successful build on `main` at the exact tagged commit can supply a real release.

## Release from the signing Mac

After the reviewed version bump reaches `main`, start from a clean checkout of that commit. Use Python 3.11+, Node 24, Git, and GitHub CLI authenticated for this repository. The release tool uses the existing local signing key at `~/.config/bluefold-release/updates-v1.pem`. Keep that file outside the checkout, readable only by its owner. Never add the key to Actions, an artifact or Git.

Run the same command for both release types, substituting the application tag. For a patch, fetch the full release tag first and keep it unchanged.

```sh
python3 checks/publish.py v0.2.123
```

This command publishes publicly. It pushes a new lightweight tag at the exact commit on `origin/main` and waits up to one hour. Keep the terminal open and let the release finish before advancing main again.

1. The release tag must point at the current commit on `main`. The workflow waits up to 12 minutes for a matching main build. If its checks, packages or provenance cannot be verified, it runs the full tests and build. The draft job recomputes every package hash before attaching any files.
2. The signing Mac checks the independent checksum artifact from the tag run, the draft, all sizes and digests. It signs the manifest offline, verifies the signature, uploads it and checks the uploaded files again before making the release public. The signing key stays on the Mac.
3. The publisher deploys the tagged `site/` tree to `gh-pages`. It starts [two read-only checks](../.github/workflows/verify-release.yml) on the release tag. One downloads all public assets (eight for a desktop or three for a patch) anonymously and verifies their sizes, hashes and signed manifest. The other checks the live website and installer links. A post-publication failure leaves the release online.

A plain tag push stops at the draft. To finish it or reconnect after an interruption, use `python3 checks/publish.py v0.2.123 --resume` with the actual tag. A resumed publisher checks for the same verification run by tag, commit and Pages revision. Add `--verify-locally` to do the full public download on the signing Mac instead. If the checksum artifact has expired, recover trusted build records before signing. Never retag a published version.

## Manual recovery

Prefer `--resume`. The remaining instructions describe full desktop recovery. For a patch, use the same independent checks with only the wheel in `SHA256SUMS`, add `--patch --version X.Y.Z` to every signing and verification command, and publish with `--latest=false`. Confirm that GitHub Latest still points to the full desktop, then deploy the tagged `site/` tree and run `python3 checks/verify_release.py --site`. Never post the new index before the signed release is publicly readable.

## Prepare a draft

1. Build the wheel and run the desktop packaging workflow against the same reviewed commit. The workflow needs the draft in place before it stages the installers. Confirm that the release target and tag point to the tested commit.
2. Check the five installers and wheel against the SHA-256 values from the trusted build. Prepare `SHA256SUMS` with exactly six lines. Each line contains the lowercase digest, two spaces and the filename. Keep an independent copy of these checksums for signing.
3. Put the six packages and `SHA256SUMS` in a clean directory such as `dist/v0.0.1`. Do not add the manifest to its own input checksums.

If downloading every installer to the signing machine is impractical, use `--assets /path/to/verified-assets.json` on **both** commands below. Supply a pre-verified JSON array of the six uploaded packages, optionally including `SHA256SUMS`. Each entry needs `name`, `size` in bytes, `state` equal to `uploaded`, and `digest` in `sha256:<lowercase hex>` format. Confirm the source commit, hashes and sizes against trusted build records before signing. Downloading metadata and checksums from the same unverified draft gives no independent assurance. Keep the trusted `SHA256SUMS` in the release directory. The tool also checks every package present locally.

## Sign offline

Use a trusted, reviewed checkout and Node.js 24. Keep the existing Ed25519 private key in a protected file outside the repository and release directory. Restrict access to the signing account, using mode `0600` on Unix. Keep a secure backup. Never put the key in a build artifact, shared folder, CI job or commit. Only the [public key](../desktop/update-public.pem) ships in Yoomi. Changing it requires a migration plan for clients that already trust the previous key.

Run from the repository root. The key argument is a path to a PEM file.

```sh
version=$(node -p 'require("./desktop/package.json").version')
dir="dist/v$version"
node desktop/sign-update.cjs --dir "$dir" --key /path/to/private-signing-key.pem
node desktop/sign-update.cjs --dir "$dir" --verify
```

The tool reads the checkout's desktop version and runtime by default. Use `--version X.Y.Z` and `--runtime N` only to reproduce the metadata of a specific build. It checks the signing key against the pinned public key and verifies the signature using the same code as the desktop app. It refuses to overwrite an existing `Yoomi-update.json`. If verification fails, stop and inspect the inputs before preparing a new draft.

## Publish and check

Transfer only the signed manifest back to the release machine. Confirm the release is still a draft and upload `Yoomi-update.json` beside the five installers, wheel and `SHA256SUMS`. Compare the uploaded manifest with the signed copy and check the six package digests again. Publish as the latest stable release.

Download the public manifest and packages into a fresh directory and run `node desktop/sign-update.cjs --dir /path/to/downloads --verify` from the matching checkout. For the first Yoomi release, repeat the [manual upgrade check](#first-yoomi-desktop-release) with the public installer. For later releases, test **Check for Updates** from a previous Yoomi desktop. Verify the version after restarting and the ability to start again offline.

## Refresh the website

The [project website](https://yoomi-labs.github.io/yoomi/) is served from the root of the `gh-pages` branch. Its source is [site/](../site/) on `main`. Keep the five installer URLs, checksums, displayed version, and upgrade instructions in `site/index.html` consistent with the README. The example uses synthetic data from the app. Check both the links and scores with Node installed and `pytest -q tests/test_site.py`. Preview with `python -m http.server --bind 127.0.0.1 --directory site`.

After publishing a stable release, push only the reviewed site tree. From a clean checkout, confirm that the remote is correct, then run the following. A normal push will reject a concurrent deployment.

```sh
git fetch origin main gh-pages
tree=$(git rev-parse origin/main:site)
parent=$(git rev-parse origin/gh-pages)
publish=$(git commit-tree "$tree" -p "$parent" -m "Publish website from $(git rev-parse --short origin/main)")
git push origin "${publish}:refs/heads/gh-pages"
```

Check the Pages deployment, try the interactive example, and follow the download links from an anonymous session.
