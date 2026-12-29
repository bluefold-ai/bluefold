// GitHub Actions only stages unsigned drafts. The offline release tool signs the update.
const assert = require("node:assert/strict")
const { execFileSync } = require("node:child_process")
const fs = require("node:fs")
const { names, validateManifest, newer, manifestName } = require("../desktop/update-feed.cjs")
const index = fs.readFileSync(require.resolve("../site/updates.json"))
assert.ok(index.length <= 1024, "The desktop limits the update index to 1 KiB.")
const feed = JSON.parse(index.toString("utf8"))
assert.deepEqual(Object.keys(feed).sort(), ["desktop", "version"])
const { version, desktop } = feed
const patch = version !== desktop
const schema = patch ? 2 : 1
assert.equal(desktop, require("../desktop/package.json").version)
if (patch) {
  assert.ok(newer(version, desktop) && version.split(".").slice(0, 2).join(".") === desktop.split(".").slice(0, 2).join("."),
    "An application patch must advance the patch number of the installer series.")
}
const { runtime } = require("../desktop/update-runtime.json")
const repo = "bluefold-ai/bluefold"
const tag = "v" + version
const sha = process.env.GITHUB_SHA
const packages = names(version, schema) // Checks the same stable version syntax as the client.
const read = path => fs.readFileSync(path, "utf8")
const gh = (args, input) => execFileSync("gh", args, { encoding: "utf8", input, maxBuffer: 32 * 1024 * 1024 })
const api = (path, ...args) => JSON.parse(gh(["api", "repos/" + repo + "/" + path, ...args]))

function checkTag() {
  assert.equal(process.env.GITHUB_REPOSITORY, repo)
  assert.equal(process.env.GITHUB_EVENT_NAME, "push")
  assert.equal(process.env.GITHUB_REF, "refs/tags/" + tag)
  assert.equal(execFileSync("git", ["rev-parse", "HEAD"], { encoding: "utf8" }).trim(), sha)
  for (const ref of ["heads/main", "tags/" + tag]) {
    const { object } = api("git/ref/" + ref)
    assert.equal(object.type, "commit", "Use a lightweight release tag")
    assert.equal(object.sha, sha, ref + " must still point to the tested commit")
  }
}

function notes() {
  const lock = require("../desktop/package-lock.json")
  const project = execFileSync("python3", ["-I", "-c",
    'import tomllib; print(tomllib.load(open("pyproject.toml","rb"))["project"]["version"])'], { encoding: "utf8" })
  assert.equal(project.trim(), version)
  assert.equal(read("bluefold/__init__.py").match(/^__version__ = "([^"]+)"$/m)?.[1], version)
  assert.equal(lock.version, desktop)
  assert.equal(lock.packages[""].version, desktop)
  assert.ok(Number.isSafeInteger(runtime) && runtime >= (patch ? 5 : 1))
  const [heading, ...body] = read("CHANGELOG.md").split(/^## /m)[1].split("\n")
  assert.equal(heading, version, "The first changelog entry must describe the release")
  const changes = body.join("\n").trim()
  assert.ok(changes)
  const base = "https://github.com/" + repo
  const docs = base + "/blob/" + tag + "/docs/"
  const download = base + "/releases/download/" + tag + "/"
  const readme = read("README.md")
  const table = readme.match(/^\| Platform \| Installer \|(?:\n\|.*\|)+/m)?.[0]
  assert.ok(table)
  const installers = base + "/releases/download/v" + desktop + "/"
  for (const name of names(desktop).slice(1)) assert.ok(table.includes(installers + name + ")"), name)
  assert.ok(readme.includes(download + packages[0] + ")"), packages[0])
  return [
    changes.replaceAll("](docs/", "](" + docs),
    "[Workflow guide](" + docs + "eval.md) · [Desktop guide](" + docs + "desktop.md)",
    ...(patch ? ["Install from **Settings → Updates** and restart Loopomi. New users can install the desktop below first.",
      "[Desktop checksums](" + installers + "SHA256SUMS)"] : []),
    "### Download" + (patch ? " · Desktop " + desktop : ""),
    table + "\n| Python | [Wheel](" + download + packages[0] + ") |",
    "[" + (patch ? "Wheel SHA-256" : "SHA-256 checksums") + "](" + download + "SHA256SUMS) · [Signed update manifest](" + download + manifestName(version) + ")"
  ].join("\n\n")
}

function fileInfo(path, name) {
  const stat = fs.lstatSync(path)
  assert.ok(stat.isFile() && stat.size > 0, "Expected a regular, nonempty package")
  const sha256 = execFileSync("sha256sum", [path], { encoding: "utf8" }).split(" ")[0]
  return { name, size: stat.size, sha256 }
}

function collect(draft) {
  // Keep artifacts separate so duplicate filenames cannot silently replace one another.
  const paths = new Map()
  for (const dir of fs.readdirSync("incoming")) {
    if (draft && dir === "release-checksums") continue
    // download-artifact extracts a single matching artifact directly into incoming.
    // Only a patch has exactly one package. fileInfo checks the file before hashing.
    if (patch && dir === packages[0]) {
      assert.ok(!paths.has(dir), "Unexpected or duplicate package")
      paths.set(dir, "incoming/" + dir)
      continue
    }
    assert.ok(dir.startsWith("client-") || dir === "release-wheel")
    const folder = "incoming/" + dir
    assert.ok(fs.lstatSync(folder).isDirectory())
    for (const name of fs.readdirSync(folder)) {
      assert.ok(packages.includes(name) && !paths.has(name), "Unexpected or duplicate package")
      assert.equal(dir === "release-wheel", name.endsWith(".whl"))
      paths.set(name, folder + "/" + name)
    }
  }
  assert.equal(paths.size, packages.length)
  const files = packages.map(name => fileInfo(paths.get(name), name))
  validateManifest({ schema, version, runtime, files }, version)
  const sums = files.map(f => f.sha256 + "  " + f.name + "\n").join("")
  if (!draft) return fs.writeFileSync("SHA256SUMS", sums, { flag: "wx" })
  const path = "incoming/release-checksums/SHA256SUMS"
  assert.equal(read(path), sums, "Packages differ from the checksums artifact")
  paths.set("SHA256SUMS", path)
  files.push(fileInfo(path, "SHA256SUMS"))
  return { paths, files }
}

function stage(body, { paths, files }) {
  checkTag()
  const matches = api("releases?per_page=100", "--paginate", "--slurp").flat().filter(r => r.tag_name === tag)
  assert.ok(matches.length <= 1, "Ambiguous GitHub release")
  const draft = matches[0] || JSON.parse(gh(["api", "repos/" + repo + "/releases", "--method", "POST", "--input", "-"],
    JSON.stringify({ tag_name: tag, target_commitish: sha, name: "Loopomi " + version, body, draft: true })))
  function missing() {
    const release = api("releases/" + draft.id)
    assert.ok(release.draft && !release.prerelease && release.tag_name === tag && release.target_commitish === sha,
      "Expected the exact draft at the tested commit")
    const remaining = new Map(files.map(f => [f.name, f]))
    for (const asset of release.assets) {
      const file = remaining.get(asset.name)
      assert.ok(file && asset.state === "uploaded" && asset.size === file.size && asset.digest === "sha256:" + file.sha256,
        "Unexpected or conflicting draft asset")
      remaining.delete(asset.name)
    }
    return [...remaining.keys()].map(name => paths.get(name))
  }
  const pending = missing()
  if (pending.length) gh(["release", "upload", tag, "--repo", repo, ...pending])
  assert.equal(missing().length, 0)
  console.log("Verified", files.length, "draft assets for", tag, sha)
}

const command = process.argv[2]
// A finalized, unpublished version on main is the release candidate. Other
// changes still run all checks, including work on the next changelog entry.
function prepareMain() {
  if (process.env.GITHUB_REPOSITORY !== repo) return false
  if (read("CHANGELOG.md").match(/^## (.+)$/m)?.[1] !== version) return false
  try {
    const latest = api("releases/latest").tag_name
    return newer(version, latest.slice(1)) && !api("releases?per_page=100").some(r => r.tag_name === tag)
  } catch {
    console.log("::warning::Cannot query releases. Running checks now. The tag will build fresh packages.")
    return false
  }
}

if (command === "validate") {
  const main = process.env.GITHUB_EVENT_NAME === "push" && process.env.GITHUB_REF === "refs/heads/main"
  const build = !main || prepareMain()
  if (build) {
    notes()
    if (process.env.GITHUB_OUTPUT) fs.appendFileSync(process.env.GITHUB_OUTPUT, "patch=" + patch + "\ndesktop=" + desktop + "\n")
  }
  if (!main && process.env.GITHUB_EVENT_NAME !== "workflow_dispatch") checkTag()
  if (process.env.GITHUB_OUTPUT) fs.appendFileSync(process.env.GITHUB_OUTPUT, "build=" + build + "\n")
  if (!build) console.log("Running checks only. No new release to prepare.")
  console.log("Loopomi", version, patch ? "application patch" : "desktop", "runtime", runtime)
} else if (command === "checksums") collect(false)
else if (command === "verify") collect(true)
else if (command === "draft") stage(notes(), collect(true))
else throw Error("Expected validate, checksums, verify or draft")
