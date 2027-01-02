import { readFileSync } from "node:fs"
import { fileURLToPath, URL } from "node:url"
import tailwindcss from "@tailwindcss/vite"
import react from "@vitejs/plugin-react"
import { defineConfig, type Plugin } from "vite"

// PDF.js asks for these by name when a paper needs them: the readers of older image formats, and the fonts for symbols that a PDF may leave out.
const pdfFiles = ["wasm/jbig2_nowasm_fallback.js", "wasm/openjpeg_nowasm_fallback.js", "standard_fonts/FoxitSymbol.pfb", "standard_fonts/FoxitDingbats.pfb"]
const pdf: Plugin = {
  name: "pdf-files",
  generateBundle() {
    for (const file of pdfFiles) this.emitFile({ type: "asset", fileName: `pdfjs/${file}`, source: readFileSync(new URL(`./node_modules/pdfjs-dist/${file}`, import.meta.url)) })
  },
}

export default defineConfig({
  plugins: [react(), tailwindcss(), pdf],
  resolve: { alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) } },
  base: "/",
  // Keep bundled dependency strings and Unicode lookup tables portable across checkouts.
  esbuild: { charset: "ascii" },
  build: {
    outDir: "../bluefold/web",
    emptyOutDir: true,
    // The server's rules allow no script inside the page, and no data: address for one.
    assetsInlineLimit: 0,
    modulePreload: { polyfill: false },
    chunkSizeWarningLimit: 900,
  },
})
