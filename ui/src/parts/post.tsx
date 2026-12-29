import "@/styles/post.css"
import { useLayoutEffect, useMemo, useRef, useState, type MouseEvent } from "react"
import { Picture } from "@/parts/picture-viewer"
import Defuddle from "defuddle"
import DOMPurify from "dompurify"
import temml from "temml"

/** DOMPurify puts this before every id, so nothing in a post can pass for a part of the window. */
const FOREIGN = "user-content-"
const RULES = {
  USE_PROFILES: { html: true, mathMl: true }, SANITIZE_NAMED_PROPS: true, ALLOW_DATA_ATTR: false, ADD_ATTR: ["target"],
  FORBID_TAGS: ["style", "form", "input", "button", "select", "textarea", "dialog", "audio", "video", "source", "canvas", "map", "template"],
  FORBID_ATTR: ["style", "class", "face", "size", "color", "bgcolor", "srcset", "sizes", "loading", "usemap", "background", "autofocus", "tabindex", "popover", "popovertarget", "xlink:href"],
}
/** Stands for the page itself while Defuddle reads it. */
const INSIDE = "https://inside.invalid/?"
/** A document that runs nothing and loads nothing. */
const inert = (html: string) => new DOMParser().parseFromString(html, "text/html")

/** The article in a downloaded page. Defuddle finds it, DOMPurify leaves nothing active in it, and its pictures come through Loopomi. */
function article(html: string, id: string, url: string, offline: boolean) {
  const page = inert(html)
  // Defuddle reads one way of writing formulas per page, and leaves $x$ alone, as a dollar can be money. A page that says how it writes them is taken at its word.
  if (/inlineMath[^\n]{0,9}\[\s*["']\$["']|left:\s*["']\$["']/.test(html)) {
    const texts = page.createTreeWalker(page.body, NodeFilter.SHOW_TEXT)
    for (let text = texts.nextNode(); text; text = texts.nextNode()) {
      if (!text.parentElement?.closest("script, style, pre, code")) text.nodeValue = text.nodeValue!.replace(/(^|[^\\$])\$([^$]+)\$(?!\$)/g, "$1\\($2\\)")
    }
  }
  for (const formula of page.querySelectorAll<HTMLScriptElement>('script[type^="math/tex"]')) formula.replaceWith(formula.type.includes("display") ? `\\[${formula.textContent}\\]` : `\\(${formula.textContent}\\)`)
  // The place in this page that a link leads to.
  const place = (href: string) => { const [page, name] = href.split("#"); return !page || page === url.split("#")[0] ? name : undefined }
  // Defuddle takes a list with links to places in the page for a table of contents, unless there is code in it,
  const contents = [...page.querySelectorAll("ul, ol")].filter(list => {
    const linked = [...list.querySelectorAll("a")].reduce((sum, part) => sum + part.textContent!.length, 0)
    if (linked * 2 < list.textContent!.trim().length) list.lastElementChild?.append(page.createElement("code"))
    else return true
  })
  // and a number that leads to such a place for a footnote: also the "2" of "Figure 2", and then the text after the figure goes to the end of the post. So it sees another address for these.
  for (const part of page.querySelectorAll("a[href]")) {
    const name = place(part.getAttribute("href")!)
    if (name && !part.closest("sup") && !/note|foot|^_?fn|^cit|^ref|^bib|^[rb]\d/i.test(name) && !contents.includes(part.closest("ul, ol")!)) part.setAttribute("href", INSIDE + encodeURIComponent(name))
  }
  // It drops every id but keeps this attribute, so a link to a section or a reference still finds it.
  for (const part of page.querySelectorAll("[id]")) part.setAttribute("headers", "#" + part.id)
  // Its two guesses by class names and by words are off: they take pictures, headings and rows of tables along. A stray line at the end is the smaller harm.
  const { body } = inert(new Defuddle(page, { url, removePartialSelectors: false, removeLowScoring: false }).parse().content)
  for (const part of body.querySelectorAll('[headers^="#"]')) {
    part.id ||= part.getAttribute("headers")!.slice(1)
    part.removeAttribute("headers")
  }
  for (const part of body.querySelectorAll("code:empty")) part.remove()
  const link = (part: Element, href: string) => {
    part.setAttribute("href", href.replace(/^http:/i, "https:")) // the desktop window opens secure addresses only
    part.setAttribute("target", "_blank")
    part.setAttribute("rel", "noreferrer")
    return part
  }
  // What only the original site can show leaves a link: a player, an interactive page, and a chart, which has its colors from there. An icon just goes.
  for (const part of body.querySelectorAll("iframe, video, audio, svg")) {
    const chart = part.localName === "svg", name = part.getAttribute("aria-label") ?? part.getAttribute("title"), src = part.getAttribute("src") ?? ""
    if (chart && (part.parentElement!.closest("svg") || part.querySelectorAll("path, rect, circle, line, text").length < 6)) { part.remove(); continue }
    const label = body.ownerDocument.createElement("a")
    const kind = chart ? "Chart" : part.localName === "video" ? "Video" : part.localName === "audio" ? "Audio" : "Media"
    label.textContent = name?.trim() ? `${kind} · ${name.trim()}` : `Open ${kind.toLowerCase()}`
    label.title = "Open at original site"
    part.replaceWith(link(label, /^https?:/i.test(src) ? src : url))
  }
  for (const part of body.querySelectorAll("annotation, annotation-xml")) part.remove()
  // Defuddle marks a formula that is still LaTeX, but does not set it.
  for (const formula of body.querySelectorAll("math")) {
    if (!formula.childElementCount) formula.outerHTML = temml.renderToString(formula.textContent, { displayMode: formula.getAttribute("display") === "block", throwOnError: false })
  }
  for (const part of body.querySelectorAll("[href]")) {
    const href = part.getAttribute("href")!, name = href.startsWith(INSIDE) ? decodeURIComponent(href.slice(INSIDE.length)) : place(href)
    if (part.localName !== "a") part.removeAttribute("href") // a part of a formula can be a link as well
    else if (name) {
      if (body.querySelector(`[id="${CSS.escape(name)}"]`)) part.setAttribute("href", "#" + name)
      else link(part, url.split("#")[0] + "#" + name)
    } else if (/^https?:/i.test(href)) link(part, href)
    else part.removeAttribute("href")
  }
  for (const picture of body.querySelectorAll("img")) {
    const src = picture.getAttribute("src") ?? ""
    if (!offline && /^https?:/i.test(src)) picture.setAttribute("src", `/posts/${id}?url=${encodeURIComponent(src.replace(/^http:/i, "https:"))}`)
    else if (!/^data:image\//i.test(src)) picture.remove()
  }
  return DOMPurify.sanitize(body.innerHTML, RULES)
}

// A high-resolution emoji can have a large bitmap. Only use the publisher's
// size as an icon hint when the image actually sits in a line of text.
function inlinePicture(image: HTMLImageElement) {
  const { naturalWidth: w, naturalHeight: h } = image
  const width = Number(image.getAttribute("width"))
  const height = Number(image.getAttribute("height"))
  const small = Math.max(w, h) <= 64 || (h <= 36 && w <= 240) ||
    (width > 0 && width <= 40) || (height > 0 && height <= 32 && w <= h * 6)
  if (!small) return false
  const line = image.closest("p, li, td, th, h1, h2, h3, h4, h5, h6, summary, figcaption")
  return !!line?.textContent?.trim()
}

/** A blog post as an article in the style of the window. */
export default function Post({ html, id, url, failed, offline = false }: { html: string; id: string; url: string; failed: React.ReactNode; offline?: boolean }) {
  const box = useRef<HTMLDivElement>(null)
  const installed = useRef<string | null>(null)
  const [picture, setPicture] = useState<HTMLImageElement>()
  const text = useMemo(() => {
    try {
      const found = article(html, id, url, offline)
      const { body } = inert(found)
      if ((body.textContent ?? "").trim().length >= 200) return found
      // A chart and its caption can be the entire post. Still reject empty
      // shells and menus with a logo but no body copy.
      return body.querySelector("img[src]") && [...body.querySelectorAll("p, figcaption")].some(part =>
        !part.closest("a") && part.textContent?.trim()) ? found : null
    } catch { return null }
  }, [html, id, url, offline])

  // A picture gets a second chance and then leaves its description. The post goes in after this listens, so that no picture can fail before.
  useLayoutEffect(() => {
    const parts = box.current
    if (!parts || !text) return
    const ready = ({ target }: Pick<Event, "target">) => {
      if (!(target instanceof HTMLImageElement) || !target.naturalWidth || !target.naturalHeight) return
      if (inlinePicture(target)) {
        target.setAttribute("data-inline", "")
        return
      }
      if (target.closest("summary")) return
      if (!target.closest("figure") && Math.max(target.naturalWidth, target.naturalHeight) < 48) return
      const link = target.closest<HTMLAnchorElement>("a[href]")
      if (link) {
        // Keep ordinary links intact. For a linked thumbnail, the local viewer
        // only uses the decoded image. Opening the source stays a separate action.
        if (link.protocol !== "https:" || !/\.(?:avif|gif|jpe?g|png|svg|webp)$/i.test(link.pathname) ||
          link.textContent?.trim() || link.querySelectorAll("img").length !== 1) return
        link.before(...link.childNodes)
        link.setAttribute("data-image-source", "")
        link.setAttribute("aria-label", "Open original image")
      }
      target.tabIndex = 0
      target.setAttribute("role", "button")
      target.setAttribute("aria-haspopup", "dialog")
      target.setAttribute("aria-label", "Enlarge " + (target.alt || "image"))
    }
    const lost = ({ target }: Pick<Event, "target">) => {
      if (!(target instanceof HTMLImageElement)) return
      if (target.src.endsWith("&again")) target.replaceWith(Object.assign(document.createElement("em"), { textContent: `[Picture not loaded${target.alt && ": " + target.alt}]` }))
      else target.src += "&again"
    }
    parts.addEventListener("error", lost, true)
    parts.addEventListener("load", ready, true)
    if (installed.current !== text || !parts.hasChildNodes()) {
      installed.current = text
      parts.innerHTML = text
    } else {
      // A hidden tab keeps its DOM. Catch image events that fired while its
      // listeners were detached without re-requesting every picture.
      for (const target of parts.querySelectorAll("img")) {
        if (target.complete && target.hasAttribute("src")) (target.naturalWidth ? ready : lost)({ target })
      }
    }
    return () => {
      parts.removeEventListener("load", ready, true)
      parts.removeEventListener("error", lost, true)
    }
  }, [text])

  function enlarge(target: EventTarget) {
    if (!(target instanceof HTMLImageElement) || target.tabIndex !== 0 || !document.getSelection()?.isCollapsed) return
    target.focus({ preventScroll: true })
    setPicture(target)
  }

  // The address of the window belongs to its own pages, so a link to a footnote only scrolls.
  function follow(event: MouseEvent) {
    const href = (event.target as Element).closest("a")?.getAttribute("href")
    if (!href?.startsWith("#")) return enlarge(event.target)
    event.preventDefault()
    box.current?.querySelector("#" + CSS.escape(FOREIGN + href.slice(1)))?.scrollIntoView({ block: "center" })
  }
  return text ? <>
    <div ref={box} className="post prose reading-copy" onClick={follow} onKeyDown={event => {
      if (!(event.target instanceof HTMLImageElement) || event.target.tabIndex !== 0 ||
        (event.key !== "Enter" && event.key !== " ")) return
      event.preventDefault()
      enlarge(event.target)
    }} />
    {picture && <Picture image={picture} long={picture.naturalHeight > picture.naturalWidth * 1.5} close={() => setPicture(undefined)} />}
  </> : failed
}
