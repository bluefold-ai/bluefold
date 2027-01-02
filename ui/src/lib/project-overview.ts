export type ProjectNode = {
  id: string
  kind: "source" | "agent" | "inference" | "training" | "data" | "model" | "infra" | "evidence"
  label: string
  detail: string
  files: string[]
  facts: { label: string; value: string }[]
}

export type ModuleEvent = {
  kind: "function" | "class" | "import" | "call" | "flow" | "tool" | "setting"
  line: number; label: string; detail: string; component?: string
  value?: string; fromName?: string; toName?: string
  condition?: string; conditionLine?: number
}
export type ProjectModule = {
  path: string; language: string; lines?: number; entry: boolean; recipe: boolean
  components: { kind: ProjectNode["kind"]; label: string; relation: string; facts: ProjectNode["facts"] }[]
  references: string[]; events: ModuleEvent[]; partial: boolean
}
export type ProjectEdge = { source: string; target: string; label: string; condition?: string }
export type ProjectSource =
  | { kind: "local"; path: string }
  | { kind: "github"; repo: string }
  | { kind: "ssh"; computer: string; path: string }
  | { kind: "service"; target: { localPort: number } | { server: string } | { computer: string; port: number }; gpu: boolean }

export type ProjectInspection =
  | { page: "connect" | "watch"; path: string }
  | { page: "inference"; service: Extract<ProjectSource, { kind: "service" }> }

export type ImportPreview = {
  source: ProjectSource; destination: string; operation: string; stamp: string
}
export type ProjectFinding = {
  title: string; detail: string
  action: "connect" | "watch" | "inference" | "code" | "team" | "benchmark"
  node: string | null
}
export type ProjectOverview = {
  project: string; name: string; source: ProjectSource; destination: string; revision: string
  scannedAt: string; scanned: number; truncated: boolean; languages: string[]; stack?: string[]
  areas: ("agent" | "training" | "inference")[]
  nodes: ProjectNode[]; edges: ProjectEdge[]; findings: ProjectFinding[]
  trainingPath?: string | null
  modules?: ProjectModule[]
}
