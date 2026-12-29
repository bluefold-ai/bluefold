import assert from "node:assert/strict"

// Exercise real approval and benchmark workers without a provider account.
export const inferenceSetup = `
def setup_inference(project):
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from bluefold import api

    class Model(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = body["messages"][0]["content"]
            assert prompt.startswith("Refund ") and "throughput" not in prompt
            number = int(prompt.split(".")[0].split()[1])
            answer = ["settled", "pending", "unknown", "settled", "unknown", "pending", "settled", "unknown"][number - 1]
            data = json.dumps(dict(choices=[dict(message=dict(role="assistant", content=answer), finish_reason="stop")],
                                   usage=dict(prompt_tokens=10, completion_tokens=1))).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    host = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    threading.Thread(target=host.serve_forever, daemon=True).start()
    endpoint = api.add_model_server("Lab", f"http://127.0.0.1:{host.server_port}/v1", "lab/base")
    side = dict(target=dict(server=endpoint["id"]), maxTokens=12)
    settings = dict(before=side, after=side, concurrency=1)
    preview = api.benchmark_preview(project, settings)
    key = api.run_benchmark(project, settings, preview["stamp"], approved=True)["id"]
    assert api.task(key, wait=15)["state"] == "done"
`

export async function checkReadingInference(page, shot, reviews) {
  const quote = "Measure throughput at higher request concurrency."
  const paragraph = page.locator(".post").getByText(quote, { exact: true })
  const assistant = page.getByRole("complementary", { name: "Reading assistant" })
  const dialog = page.getByRole("dialog")
  const button = (name, root = page) => root.getByRole("button", { name, exact: true })
  await paragraph.selectText()
  await button("Try in project", assistant).click()
  const load = dialog.getByRole("combobox", { name: "New concurrency", exact: true })
  await load.waitFor()
  assert.equal(await load.inputValue(), "2")
  await load.selectOption("4")
  await dialog.getByText("Concurrent requests · 1 → 4").waitFor()
  await dialog.getByText(/16 requests · Up to/).waitFor()
  await shot("reading-inference")
  await button("Save benchmark draft", dialog).click()
  await dialog.getByRole("link", { name: "Review requests" }).click()
  const run = button("Run comparison")
  await run.waitFor()
  assert.ok(await run.isDisabled())
  assert.doesNotMatch(await page.getByRole("list", { name: "Prompts to send" }).innerText(), /throughput/)
  await page.getByRole("checkbox", { name: /I approve sending these prompts/ }).check()
  const launched = page.waitForRequest("**/api/run_benchmark")
  await run.click()
  const request = (await launched).postDataJSON()
  assert.match(request.reading_draft, /^reading-/)
  assert.deepEqual(request.config.before, request.config.after)
  assert.deepEqual(request.config.optimization.levels, [1, 4])
  await page.getByRole("heading", { name: "Benchmark results", exact: true }).waitFor()
  const metrics = page.getByRole("table", {name: "Benchmark measurements"})
  await metrics.getByText("Concurrency 1", {exact:true}).waitFor()
  await metrics.getByText("Concurrency 4", {exact:true}).waitFor()
  const assessment = page.getByRole("region", { name: "Bluefold assessment" })
  await button("Explain results", assessment).click()
  const send = button("Send for review", assessment)
  await send.waitFor()
  await assessment.getByText(/Share only the assessment above and concurrency 4/).waitFor()
  assert.equal(reviews().length, 1, "Viewing an assessment must not contact an agent")
  assert.match(await assessment.innerText(), /Passed 8\/8 → 8\/8/)
  assert.doesNotMatch(await assessment.innerText(), /Measure throughput at higher|Refund 1\.|lab\.example|Recovering from tool failures/)
  await shot("reading-assessment-preview")
  const submitted = page.waitForRequest("**/api/explain_reading_outcome")
  await send.click()
  assert.equal((await submitted).postDataJSON().approved, true)
  await assessment.getByText("Both loads preserved every pass.", { exact: false }).waitFor()
  await assessment.getByText("Repeat the pair and check tail latency.", { exact: false }).waitFor()
  assert.equal(reviews().length, 2)
  const review = reviews()[1]
  assert.equal(review.agent, "codex")
  const payload = JSON.parse(review.prompt.split("\n\n").at(-1))
  assert.deepEqual(Object.keys(payload).sort(), ["facts", "lane", "nextStep", "status", "summary", "value"])
  assert.equal(payload.lane, "inference")
  assert.equal(payload.value, 4)
  assert.ok(payload.facts.some(fact => fact.includes("Passed 8/8 → 8/8")))
  assert.doesNotMatch(review.prompt, /Measure throughput at higher|Limit tool retries|Reading tests|Refund 1\.|lab\.example|lab\/base|127\.0\.0\.1/)
  await shot("reading-assessment-reply")
  const source = page.getByRole("region", { name: "Research method" })
  await source.locator("summary").click()
  await source.getByText(quote, { exact: true }).waitFor()
  await shot("reading-inference-result")
  await button("Open in reader", source).click()
  await paragraph.waitFor()
  await page.waitForFunction(value => [...(CSS.highlights.get("bluefold-evidence") ?? [])]
    .some(range => range.toString() === value), quote)
  if (await assistant.isVisible()) await button("Close assistant", assistant).click()
  await assistant.waitFor({ state: "hidden" })
}
