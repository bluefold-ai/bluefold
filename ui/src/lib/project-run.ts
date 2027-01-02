// Intercept standalone launch requests only. Questions, quotes and compound
// instructions stay in chat. No user text is ever interpreted as a command.
const launch = /^(?:(?:please|can you|could you|would you)\s+)*(?:start|launch|boot|run)(?: up)? (?:it|this|(?:this |the |my |our )?(?:project|repo|app|application|server))(?: locally| for me| now)?(?: please)?[.!?]*$/i
const hanLaunch = /^(?:\u8bf7|\u5e2e\u6211|\u4f60\u6765|\u4f60\u5e2e\u6211|\u76f4\u63a5)*(?:\u628a(?:\u8fd9\u4e2a)?\u9879\u76ee)?(?:\u8dd1|\u542f\u52a8|\u8fd0\u884c)(?:\u4e00\u4e0b|\u4e0b|\u8d77\u6765)?(?:(?:\u8fd9\u4e2a|\u6b64)?(?:\u9879\u76ee|\u5e94\u7528|\u670d\u52a1))?[\u3002\uff01\uff1f?!]*$/

export function wantsProjectRun(text: string) {
  const request = text.normalize("NFKC").trim()
  return launch.test(request) || hanLaunch.test(request) || request === "/run"
}

export type LaunchOption = { command: string; directory: string; script: string; permission?: string; setup?: boolean; missing: boolean; stamp: string }
export type RunPreview = { root: string; options: LaunchOption[]; scheduler: boolean }
export type LocalRun = {
  id: string; project: string; root: string; command: string; directory: string; startedAt: string; endedAt: string | null
  state: "starting" | "running" | "listening" | "stopping" | "done" | "stopped" | "failed"
  active: boolean; ports: number[] | null; output: string; exitCode: number | null; problem: string | null
}

export const runTitle = {
  starting: "Starting project", running: "Project running", listening: "Listening",
  stopping: "Stopping project", done: "Command finished", stopped: "Project stopped", failed: "Run failed",
}

export function runSummary(run: LocalRun) {
  if (run.state === "listening" && run.ports?.length) return "Listening on " + run.ports.join(", ")
  return runTitle[run.state]
}
