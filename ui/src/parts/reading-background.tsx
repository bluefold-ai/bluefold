import type { CSSProperties } from "react"
import { Check, Monitor, Pipette } from "lucide-react"
import { RadioGroup } from "radix-ui"
import { usePreferences } from "@/parts/preferences"

const papers = [
  ["auto", "Auto"], ["#ffffff", "White"], ["#faf1dc", "Paper"],
  ["#e3efe5", "Sage"], ["#20242c", "Night"],
] as const

function luminance(hex: string) {
  const [r, g, b] = [1, 3, 5].map(i => {
    const c = parseInt(hex.slice(i, i + 2), 16) / 255
    return c <= .04045 ? c / 12.92 : ((c + .055) / 1.055) ** 2.4
  })
  return .2126 * r + .7152 * g + .0722 * b
}

// Keep the paper local to the scrolling content. The reader toolbar, notes
// and agent can keep using the app theme even on a dark sheet in a light app.
export function useReadingPaper() {
  const { prefs: { readingBackground: paper } } = usePreferences()
  if (paper === "auto") return {}
  const bg = luminance(paper) + .05
  const dark = 1.05 / bg > bg / .05
  const ink = (lightPaper: string, darkPaper: string) => {
    const color = dark ? darkPaper : lightPaper
    const fg = luminance(color) + .05
    return Math.max(bg, fg) / Math.min(bg, fg) >= 4.5 ? color : dark ? "#ffffff" : "#000000"
  }
  return {
    "data-theme": dark ? "dark" : "light",
    style: {
      "--background": paper,
      "--foreground": ink("#22252a", "#e8ebf0"),
      "--muted-foreground": ink("#585e65", "#b2bccb"),
      "--action-ink": ink("#18599b", "#9acaff"),
    } as CSSProperties,
  }
}

export function ReadingBackground({ pdf = false, compact = false }: { pdf?: boolean; compact?: boolean }) {
  const { prefs, update } = usePreferences()
  const value = prefs.readingBackground.toLowerCase()
  const selected = papers.find(([color]) => color === value)
  const change = (readingBackground: string) => update({ readingBackground })
  return <div className="grid min-w-0 gap-2">
    {!compact && <div className="flex items-center justify-between gap-2">
      <span className="font-medium">Background</span>
      <span className="text-xs text-muted-foreground">{selected?.[1] ?? value.toUpperCase()}</span>
    </div>}
    <div className="flex items-center gap-2">
      <RadioGroup.Root aria-label="Reading background" orientation="horizontal" value={value} onValueChange={change}
        className="flex min-w-0 flex-1 items-center justify-between gap-1">
        {papers.map(([color, name]) => <RadioGroup.Item key={color} value={color}
          aria-label={name} title={color === "auto" ? pdf ? "Original PDF colors" : "Follow app theme" : name}
          className="focus-ring inline-flex aspect-square w-8 cursor-pointer items-center justify-center rounded-full border border-foreground/20 data-[state=checked]:ring-2 data-[state=checked]:ring-action data-[state=checked]:ring-offset-2 data-[state=checked]:ring-offset-popover"
          style={color === "auto" ? undefined : { backgroundColor: color, color: luminance(color) < .179 ? "#fff" : "#22252a" }}>
          {color === "auto" ? <Monitor className="size-4" /> : <RadioGroup.Indicator><Check className="size-4" /></RadioGroup.Indicator>}
        </RadioGroup.Item>)}
      </RadioGroup.Root>
      <label title="Custom background color" data-custom={!selected} className="relative flex size-8 shrink-0 items-center justify-center rounded-full border border-foreground/20 focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-ring data-[custom=true]:ring-2 data-[custom=true]:ring-action data-[custom=true]:ring-offset-2 data-[custom=true]:ring-offset-popover"
        style={selected ? undefined : { backgroundColor: value, color: luminance(value) < .179 ? "white" : "black" }}>
        <Pipette className="size-4" />
        <input type="color" aria-label="Custom background color" value={value === "auto" ? "#ffffff" : value}
          onChange={event => change(event.currentTarget.value)} className="absolute inset-0 size-full cursor-pointer opacity-0" />
      </label>
    </div>
  </div>
}
