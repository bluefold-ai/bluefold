import assert from "node:assert/strict"
import test from "node:test"
import { excerpt, followUp, followUpShortcut } from "./src/lib/team-composer.ts"

test("quoting does not submit an empty comment or split a Unicode character", () => {
  assert.equal(followUp("   ", "text"), "")
  assert.equal(followUp(" keep my draft "), "keep my draft")
  assert.equal(followUp("Why?", excerpt("first\r\nsecond\u2028third")), "> first\n> second\n> third\n\nWhy?")
  assert.equal(excerpt("🟢".repeat(327)), "🟢".repeat(319) + "…")
})

test("multiline typing, IME composition and unavailable steers cannot send by mistake", () => {
  const enter = { key: "Enter" }
  assert.equal(followUpShortcut(false, false, enter), "send")
  for (const extra of [{shiftKey: true}, {isComposing: true}, {keyCode: 229}, {repeat: true}, {altKey: true}]) {
    assert.equal(followUpShortcut(false, false, { ...enter, ...extra }), undefined)
  }
  const key = { key: "Enter", ctrlKey: true }
  assert.equal(followUpShortcut(false, false, key), "send")
  assert.equal(followUpShortcut(true, true, key), "queue")
  assert.equal(followUpShortcut(true, true, { key: "Enter", metaKey: true, shiftKey: true }), "steer")
  assert.equal(followUpShortcut(true, false, { ...key, shiftKey: true }), undefined)
  for (const extra of [{ctrlKey: false}, {key: "Escape"}, {altKey: true}, {isComposing: true}]) {
    assert.equal(followUpShortcut(true, true, { ...key, ...extra }), undefined)
  }
})
