import "@/styles/reading.css"
import { useEffect, useId, useRef } from "react"
import { Minus, Plus } from "lucide-react"
import { Popover } from "radix-ui"
import { call } from "@/api"
import { Button } from "@/components/ui/button"
import { menuPanel } from "@/components/ui/menu-styles"
import { SegmentedControl, SegmentedControlItem } from "@/components/ui/segmented-control"
import { Switch } from "@/components/ui/switch"
import { toast } from "@/components/ui/toast"
import { usePreferences } from "@/parts/preferences"
import { ReadingBackground } from "@/parts/reading-background"
import { useNativeWindows } from "@/platform"

export type ReadingPlace = { mode: "text" | "pdf" | "overview"; position: number }
export const progressLabel = (place?: ReadingPlace | null) => place && place.position > 0
  ? Math.round(place.position / 100) + "% through text" : ""

export function ReadingOptions({ report = false, assistant = false, pdf = false }: { report?: boolean; assistant?: boolean; pdf?: boolean }) {
  const { prefs: { openReadingAssistant }, update } = usePreferences()
  const windows = useNativeWindows()
  const id = useId()
  return <Popover.Root>
    <Popover.Trigger asChild>
      <Button type="button" size="icon-sm" variant="ghost" title="Reading appearance" aria-label="Reading appearance">
        <span className="text-[15px] font-medium tracking-tight">Aa</span>
      </Button>
    </Popover.Trigger>
    <Popover.Portal>
      <Popover.Content align="end" sideOffset={6} collisionPadding={8} aria-label="Reading appearance"
        className={menuPanel + " grid w-68 max-w-[calc(100vw-1rem)] max-h-(--radix-popover-content-available-height) gap-3 overflow-y-auto bg-popover p-3 text-xm"}>
        {!report && <ReadingBackground pdf={pdf} />}
        {pdf ? <p className="text-xs leading-5 text-muted-foreground">Page tint also affects figures. Choose Auto for the original PDF colors.</p>
          : <TextOptions report={report} />}
        {assistant && !windows && <div className="flex items-center justify-between gap-2 border-t border-border pt-3">
          <label htmlFor={id} className="cursor-pointer font-medium">Open assistant on selection</label>
          <Switch id={id} checked={openReadingAssistant} onCheckedChange={checked => update({ openReadingAssistant: checked })} />
        </div>}
      </Popover.Content>
    </Popover.Portal>
  </Popover.Root>
}

function TextOptions({ report }: { report: boolean }) {
  const { prefs: { readingSize: size, readingFont, readingWidth, readingSpacing }, update } = usePreferences()
  return <>
    <div className={"flex items-center justify-between" + (report ? "" : " border-t border-border pt-3")}>
      <span className="font-medium">Text size</span>
      <div className="flex items-center gap-1">
        <Button size="icon-sm" variant="outline" aria-label="Decrease text size" disabled={size <= 15} onClick={() => update({ readingSize: size - 2 })}><Minus /></Button>
        <output className="w-11 text-center tabular-nums">{size} px</output>
        <Button size="icon-sm" variant="outline" aria-label="Increase text size" disabled={size >= 23} onClick={() => update({ readingSize: size + 2 })}><Plus /></Button>
      </div>
    </div>
    <SegmentedControl className="w-full" aria-label="Reading font" value={readingFont} onValueChange={value => update({ readingFont: value === "serif" ? "serif" : "app" })}>
      <SegmentedControlItem className="flex-1" value="app">App font</SegmentedControlItem>
      <SegmentedControlItem className="flex-1 font-serif text-base" value="serif">Serif</SegmentedControlItem>
    </SegmentedControl>
    {!report && <div className="grid gap-2 border-t border-border pt-3">
      <span className="font-medium">Text width</span>
      <SegmentedControl className="w-full" aria-label="Text width" value={readingWidth}
        onValueChange={value => update({ readingWidth: value as typeof readingWidth })}>
        <SegmentedControlItem className="flex-auto px-1.5" value="compact">Compact</SegmentedControlItem>
        <SegmentedControlItem className="flex-auto px-1.5" value="wide">Wide</SegmentedControlItem>
        <SegmentedControlItem className="flex-auto px-1.5" value="full">Full</SegmentedControlItem>
      </SegmentedControl>
    </div>}
    <div className="grid gap-2">
      <span className="font-medium">Line spacing</span>
      <SegmentedControl className="w-full" aria-label="Line spacing" value={readingSpacing}
        onValueChange={value => update({ readingSpacing: value as typeof readingSpacing })}>
        <SegmentedControlItem className="flex-auto px-1.5" value="tight">Tight</SegmentedControlItem>
        <SegmentedControlItem className="flex-auto px-1.5" value="normal">Normal</SegmentedControlItem>
        <SegmentedControlItem className="flex-auto px-1.5" value="relaxed">Relaxed</SegmentedControlItem>
      </SegmentedControl>
    </div>
  </>
}

// Opening another excerpt remounts the reader. Keep the write order across
// those mounts, including when a previous view is still saving on close.
let readingWrites = Promise.resolve()
export function queueReadingWrite(write: () => Promise<void>) {
  readingWrites = readingWrites.then(write)
  return readingWrites
}

export function useReadingPlace(kind: "post" | "paper", id: string | undefined, place: ReadingPlace | null | undefined,
  mode: ReadingPlace["mode"], refresh: () => void, fromExcerpt = false) {
  const position = useRef(place?.position ?? 0)
  // The library can still show the position from before the pending write.
  const saved = useRef(fromExcerpt ? undefined : place)
  const pending = useRef<ReturnType<typeof setTimeout>>(undefined)
  const written = useRef<Promise<void>>(undefined)
  const failed = useRef(false)
  const removed = useRef(false)
  const write = (where: ReadingPlace["mode"]) => {
    clearTimeout(pending.current)
    const fraction = position.current
    if (!id || removed.current || (where === saved.current?.mode && fraction === saved.current.position)) return
    saved.current = { mode: where, position: fraction }
    written.current = queueReadingWrite(async () => {
      try {
        await call("keep_reading_place", { kind, id, mode: where, position: fraction })
        failed.current = false
      } catch {
        if (!failed.current) toast.error("Could not save your reading position")
        failed.current = true
        saved.current = undefined
      }
    })
  }
  useEffect(() => {
    if (id && (mode !== "overview" || saved.current)) write(mode)
    return () => {
      if (id && (mode !== "overview" || saved.current)) write(mode)
    }
  }, [mode, id])
  return {
    position,
    moved: (value: number) => {
      position.current = value
      clearTimeout(pending.current)
      if (id) pending.current = setTimeout(() => write("text"), 800)
    },
    flush: () => {
      if (mode === "text") write(mode)
      void written.current?.then(refresh)
    },
    drop: () => { removed.current = true; clearTimeout(pending.current) },
  }
}
