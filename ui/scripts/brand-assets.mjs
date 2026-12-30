// Run with the same Playwright install as the UI checks. No network or system fonts.
import { mkdir, readFile } from "node:fs/promises"
import { fileURLToPath } from "node:url"
import { chromium } from "playwright"

const root = fileURLToPath(new URL("../../", import.meta.url))
async function data(path, mime) {
  return "data:" + mime + ";base64," + (await readFile(root + path)).toString("base64")
}
const font = await data("site/assets/plex-sans.woff2", "font/woff2")
const loop = await data("site/assets/loop.svg", "image/svg+xml")
const icon = await data("site/icon.svg", "image/svg+xml")
const slogan = "Fine-tune LLMs. Speed up inference."
const browser = await chromium.launch()
try {
  await mkdir(root + "docs/brand", { recursive: true })
  for (const [path, kind, width, height] of [
    ["docs/brand/avatar.png", "avatar", 800, 800],
    ["docs/brand/readme.png", "readme", 1600, 420],
    ["docs/brand/github.png", "share", 1280, 640],
    ["site/assets/yoomi.png", "share", 1200, 630],
  ]) {
    const page = await browser.newPage({ viewport: { width, height } })
    await page.setContent(`<!doctype html><html lang="en"><style>
      @font-face{font-family:Plex;src:url(${font});font-weight:100 700}
      body{margin:0;background:#0c0d0f;color:#f6f6f7;height:100vh;display:flex;align-items:center;font-family:Plex}
      div{padding-left:7%;z-index:1}
      h1,p{margin:0;letter-spacing:-.04em}
      h1{font-size:9vw;font-weight:550;line-height:1.15}
      p{font-size:3.3vw;letter-spacing:-.025em;font-weight:430;margin-top:1.1vw;color:#adccfa}
      img{position:absolute;width:33%;right:4%}
      .share img{width:47%;right:2%}
      .share p{max-width:46vw;font-size:5vw;line-height:1.12}
      .share small{display:block;font-size:1.95vw;font-weight:430;color:#c2c9d4;margin-top:2.65vw}
      .share span{display:block}
      .avatar img{position:static;margin:auto;width:80%}
    </style><body class="${kind}">
    ${kind === "avatar" ? "" : '<div><h1>Yoomi</h1><p>' + slogan.replace("Fine-tune LLMs.", "<span>Fine-tune LLMs.</span>") + "</p>" +
      (kind === "share" ? "<small>Open-source desktop agent for ML experiments</small>" : "") + "</div>"}
    <img alt="" src="${kind === "avatar" ? icon : loop}"></body></html>`)
    await page.evaluate(async () => {
      await document.fonts.ready
      await document.images[0].decode()
      if (document.body.scrollHeight > innerHeight || document.body.scrollWidth > innerWidth) throw Error("Asset overflows")
    })
    await page.screenshot({ path: root + path })
    await page.close()
  }
} finally {
  await browser.close()
}
