// Register these operations only on the release window. The address must
// match the current service, including its random port. Routes use only hashes.
function bindUpdateSettings(web, origin, updates, checkbox) {
  function trusted(frame) {
    return !web.isDestroyed() && frame && frame === web.mainFrame && !frame.detached &&
      frame.url.split("#", 1)[0] === origin + "/"
  }
  function handle(channel, action) {
    web.ipc.handle(channel, (event, ...args) => {
      if (event.sender !== web || !trusted(event.senderFrame)) throw Error("Unavailable outside Yoomi")
      return action(...args)
    })
  }
  const read = () => updates.snapshot()
  let last
  function sync(reveal = false) {
    const state = read()
    if (checkbox.checked !== state.automatic) checkbox.checked = state.automatic
    const key = JSON.stringify(state)
    if (!reveal && key === last) return state
    if (!web.isDestroyed() && trusted(web.mainFrame)) {
      web.send("bluefold:updates-changed", state, reveal)
      last = key
    }
    return state
  }
  handle("bluefold:read-updates", read)
  handle("bluefold:set-automatic", value => {
    if (typeof value !== "boolean") throw Error("Expected a boolean")
    updates.automatic(value)
    return sync()
  })
  handle("bluefold:set-auto-download", value => {
    if (typeof value !== "boolean") throw Error("Expected a boolean")
    updates.autoDownload(value)
    return sync()
  })
  handle("bluefold:check-updates", () => updates.check())
  handle("bluefold:download-update", () => updates.download())
  handle("bluefold:cancel-update", () => updates.cancel())
  handle("bluefold:apply-update", () => updates.apply())
  return sync
}

module.exports = { bindUpdateSettings }
