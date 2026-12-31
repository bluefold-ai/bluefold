import type { RefObject } from "react"

type Props = {
  container: RefObject<HTMLDivElement | null>
  size: number; initial: number; move: (size: number) => void
  label?: string; min?: number; max?: number
}

/** Width of the right pane as a percentage of its workspace. */
export function CodeDivider({ container, size, initial, move, label = "Panel width", min = 28, max = 68 }: Props) {
  const change = (value: number) => move(Math.min(max, Math.max(min, Math.round(value))))
  return <div role="separator" aria-orientation="vertical" aria-label={label} aria-valuemin={min} aria-valuemax={max}
    aria-valuenow={size} aria-valuetext={size + "%"} tabIndex={0} title="Resize panel · Double-click to reset"
    className="absolute inset-y-0 -left-1 w-[9px] cursor-col-resize touch-none select-none focus-ring-inset after:absolute after:inset-y-0 after:left-[3px] after:w-[3px] hover:after:bg-input-focus active:after:bg-input-focus"
    onPointerDown={e => { e.preventDefault(); e.currentTarget.setPointerCapture(e.pointerId) }}
    onPointerMove={e => {
      if (!e.currentTarget.hasPointerCapture(e.pointerId) || !container.current) return
      const box = container.current.getBoundingClientRect()
      change((box.right - e.clientX) * 100 / box.width)
    }}
    onDoubleClick={() => move(initial)}
    onKeyDown={e => {
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        e.preventDefault()
        change(size + (e.key === "ArrowLeft" ? 3 : -3))
      }
    }} />
}
