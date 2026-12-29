import { ExternalLink } from "lucide-react"
import { Button } from "@/components/ui/button"
import { PageHeader, SectionHeader } from "@/components/ui/page-header"
import { at } from "@/route"

export function WindowsTraining() {
  const desktop = navigator.userAgent.includes("BluefoldDesktop/")
  return (
    <section className="grid min-w-0 gap-2 border-t border-border pt-5">
      <SectionHeader title="Train with WSL 2"
        description="Training, model downloads and agent planning require a Linux or macOS backend. On Windows, run Loopomi in Windows Subsystem for Linux (WSL 2)."
        actions={<Button asChild variant="ghost"><a href="https://github.com/bluefold-ai/bluefold/blob/main/docs/desktop.md#windows" target="_blank" rel="noreferrer">Windows setup guide<ExternalLink aria-hidden="true" className="size-3.5" /></a></Button>} />
      {desktop && <p className="text-xm text-muted-foreground">After setup, choose <strong className="font-medium text-foreground">Loopomi → Restart with WSL 2</strong> in the app menu.</p>}
    </section>
  )
}

export function WindowsStart({ ready, page, onProject }: { ready: boolean; page: string; onProject: (kind: "new" | "open") => void }) {
  const prepare = page === "prepare"
  return (
    <div className="mx-auto grid w-full min-w-0 max-w-workspace gap-5">
      <PageHeader title={prepare ? "Prepare data" : "Loopomi for Windows"}
        description={prepare ? "Keep training, practice and test files in one project." : "Prepare data, compare answers and monitor training on this computer."} />
      <SectionHeader className="border-t border-border pt-5" title={ready ? "Project files" : "Choose a project"}
        description={ready ? "Compare two sets of answers or prepare data for a new run." : "Create a project or open an existing folder."}
        actions={ready ? <>
          <Button asChild><a href={at("compare")}>Compare results</a></Button>
          <Button asChild variant="ghost"><a href={at("prepare")}>Prepare data</a></Button>
        </> : <>
          <Button onClick={() => onProject("new")}>New project</Button>
          <Button variant="ghost" onClick={() => onProject("open")}>Open a folder</Button>
        </>} />
      <SectionHeader className="border-t border-border pt-5" title="Watch training"
        description="Open a log file or folder to track loss and learning rate. No project required."
        actions={<Button asChild variant="ghost"><a href={at("watch")}>Watch logs</a></Button>} />
      <SectionHeader className="border-t border-border pt-5" title="Review corrected answers"
        description="Choose cases from Monitor to prepare a local training file."
        actions={<Button asChild variant="ghost"><a href={at("examples")}>Select examples</a></Button>} />
      <WindowsTraining />
    </div>
  )
}
