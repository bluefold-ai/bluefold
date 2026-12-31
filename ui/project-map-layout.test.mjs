import assert from "node:assert/strict"
import test from "node:test"
import { captions, layout } from "./src/lib/project-map-layout.ts"

const nodes = (...ids) => ids.map(id => ({ id, label: id }))
const route = (source, target, condition) => ({
  source, target, label: condition ? "may route to" : "routes to", condition,
})

function checkBounds({ width, height, vertices, links }) {
  for (const a of vertices.values()) {
    assert.ok(a.x >= 0 && a.x + a.width <= width)
    assert.ok(a.y - a.height / 2 >= 0 && a.y + a.height / 2 <= height)
    for (const b of vertices.values()) if (a !== b && a.column === b.column) {
      assert.ok(Math.abs(a.y - b.y) >= (a.height + b.height) / 2)
    }
  }
  for (const link of links) assert.doesNotMatch(link.path, /NaN|undefined|Infinity/)
}

test("workflow keeps branch labels and runs a reciprocal tool path below expanded nodes", () => {
  const workflow = {
    nodes: nodes("START", "model", "tools", "END"),
    edges: [route("START", "model"), route("model", "tools", "Has tool calls"),
      route("model", "END", "No tool calls"), route("tools", "model")],
  }
  for (const size of [75, 210, 345]) {
    const plan = layout(workflow, new Map([["model", size], ["tools", 167]]), "flow", true)
    checkBounds(plan)
    const model = plan.vertices.get("model")
    const tools = plan.vertices.get("tools")
    const visible = captions(plan.links, model, plan.links[0])
    assert.deepEqual(visible.filter(e => e.conditional).map(e => e.text).sort(), ["Has tool calls", "No tool calls"])
    const y = visible.find(e => e.text === "returns").labelAt.y
    assert.ok(y > model.y + model.height / 2 && y > tools.y + tools.height / 2 && y < plan.height)
    assert.ok(tools.y > plan.vertices.get("END").y)
  }
})

test("large fans and cycles keep the active caption and never invent relationships", () => {
  const files = Array.from({ length: 10 }, (_, i) => "file" + i)
  const edges = files.map(target => ({ source: "project", target, label: "contains" }))
  const graph = { nodes: nodes("project", ...files), edges }
  const heights = new Map(files.map((name, i) => [name, 60 + i * 23]))
  const plan = layout(graph, heights, "overview", true)
  checkBounds(plan)
  const active = plan.links[6]
  const labels = captions(plan.links, plan.vertices.get("project"), active)
  assert.ok(labels.includes(active))
  assert.ok(labels.length < edges.length)
  assert.equal(plan.links.length, edges.length)
  const cycle = { nodes: nodes("a", "b", "c", "d"),
    edges: [route("a", "b"), route("b", "c"), route("c", "a"), route("b", "b"), route("a", "absent")] }
  for (const detailed of [true, false]) {
    const result = layout(cycle, heights, "call", detailed)
    checkBounds(result)
    assert.equal(result.links.length, 4)
    const isolated = layout({ ...graph, edges: [] }, heights, "overview", detailed)
    checkBounds(isolated)
    assert.equal(isolated.links.length, 0)
  }
})
