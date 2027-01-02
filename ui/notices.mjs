// Writes ../THIRD_PARTY_NOTICES.md: the licence of everything that is built into ../bluefold/web. Usage: npm run notices
import { readFileSync, readdirSync, writeFileSync } from "node:fs"

const here = f => new URL(f, import.meta.url)
const lock = JSON.parse(readFileSync(here("package-lock.json"), "utf8")).packages
// These only leave styles behind. The rest of the build tools leaves nothing.
const styles = ["node_modules/tailwindcss", "node_modules/tw-animate-css", "node_modules/@tailwindcss/typography"]
const groups = new Map()
const add = (licence, name, text) => {
  const key = text.trim().replace(/\r/g, "")
  if (!groups.has(key)) groups.set(key, { licence, names: [] })
  groups.get(key).names.push(name)
}
for (const [path, p] of Object.entries(lock)) {
  // Optional packages, such as the drawing library that PDF.js uses under Node, are not installed everywhere and never built in.
  if (!path || p.optional || (p.dev && !styles.includes(path))) continue
  const file = readdirSync(here(path)).find(f => /^licen[cs]e(\.|$)/i.test(f))
  if (!file) throw new Error(`${path} has no licence file`)
  add(p.license, `${path.split("node_modules/").pop()} ${p.version}`, readFileSync(here(`${path}/${file}`), "utf8"))
}
// The files of vite.config.ts that PDF.js has from other projects.
for (const [file, licence, name] of [
  ["wasm/LICENSE_OPENJPEG", "BSD-2-Clause", "OpenJPEG, which reads JPEG 2000 images for PDF.js"],
  ["wasm/LICENSE_PDFJS_OPENJPEG", "BSD-2-Clause", "Mozilla’s build of OpenJPEG"],
  ["wasm/LICENSE_JBIG2", "BSD-3-Clause and Apache-2.0", "PDFium, which reads JBIG2 and fax images for PDF.js"],
  ["standard_fonts/LICENSE_FOXIT", "BSD-3-Clause", "Foxit fonts, for symbols that a PDF leaves out"],
]) add(licence, name, readFileSync(here(`node_modules/pdfjs-dist/${file}`), "utf8"))
add("MIT", "shadcn/ui, from which the basic controls in ui/src/components/ui are adapted (https://github.com/shadcn-ui/ui)", readFileSync(here("licenses/shadcn.txt"), "utf8"))

const parts = [...groups].map(([text, g]) => ({ ...g, text, names: g.names.sort() })).sort((a, b) => b.names.length - a.names.length || a.names[0].localeCompare(b.names[0]))
writeFileSync(here("../THIRD_PARTY_NOTICES.md"), `# Work of others in Yoomi

Yoomi's own code is under the Apache License 2.0, see LICENSE. The window in \`bluefold/web\` also contains the work below, each under its own licence. This page is written by \`npm run notices\` in \`ui/\`.

The training, evaluation and other tools that Yoomi connects are not part of it. It installs them from their makers when you ask for them, under their own licences. Models also have their own licences. Desktop builds include the Python dependencies in \`pyproject.toml\`, including PyJWT and cryptography for ChatGPT sign-in. Their licence files ship with the Python runtime and are listed in \`bluefold-runtime.json\`.

${parts.map(g => `## ${g.names.length > 1 ? `${g.names.length} packages` : g.names[0].split(/ \d|, /)[0]}, ${g.licence}\n\n${g.names.map(n => `- ${n}`).join("\n")}\n\n\`\`\`text\n${g.text}\n\`\`\``).join("\n\n")}
`)
console.log(`${parts.reduce((n, g) => n + g.names.length, 0)} names, ${parts.length} texts`)
