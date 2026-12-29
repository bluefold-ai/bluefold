// A release and a development copy can be open side by side. Everything that
// identifies the app to the system or to its local service differs between them.
// Only electron-builder.release.yml sets the channel, so any other build, and
// running from the source with Electron, is a development copy.
const { channel } = require("./package.json")

const release = { release: true, name: "Loopomi", profile: "bluefold-desktop" }
const development = {
  release: false, name: "Loopomi Dev", profile: "bluefold-desktop-dev",
  // Below the home folder of the system that runs the service: this one or WSL.
  home: ".bluefold-dev"
}

function identity(packaged, value = channel) {
  return packaged && value === "release" ? release : development
}

module.exports = { identity }
