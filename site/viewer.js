// Enlarge linked screenshots on the page. Many of them show a dialog with its own close
// button. Opened as a bare file they look like a dialog that won't close, so any click
// closes the viewer. Without JavaScript the links still open the file.
(() => {
  const viewer = document.createElement("dialog")
  if (!viewer.showModal) return
  viewer.id = "viewer"
  viewer.setAttribute("aria-label", "Full-size screenshot")
  const close = document.createElement("button")
  close.type = "button"
  close.textContent = "×"
  close.setAttribute("aria-label", "Close screenshot")
  const stage = document.createElement("div")
  stage.tabIndex = 0
  viewer.append(close, stage)
  viewer.addEventListener("click", () => viewer.close())
  document.body.append(viewer)

  document.addEventListener("click", event => {
    if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return
    const link = event.target.closest('a[href$=".png"], a[href$=".webp"]')
    const shown = link?.querySelector("img")
    if (!shown) return
    event.preventDefault()
    const img = new Image()
    img.alt = shown.alt
    img.src = link.href
    stage.replaceChildren(img)
    viewer.showModal()
    stage.scrollTo(0, 0)
  })
})()
