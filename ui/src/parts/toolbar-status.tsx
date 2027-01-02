import type { LucideIcon } from "lucide-react"
import { Popover } from "radix-ui"
import { Button } from "@/components/ui/button"
import { cn } from "@/lib/utils"

type Props = {
  icon: LucideIcon
  label: string
  count: number
  description?: string
  warning?: boolean
  accessibleName?: string
}

export function ToolbarStatus({ icon: Icon, label, count, description, warning, accessibleName }: Props) {
  return <Popover.Trigger asChild>
    <Button variant="ghost" size="sm" aria-label={accessibleName ?? label} aria-description={description}
      title={description ? `${label} · ${description}` : accessibleName ?? label}
      className="size-8 px-0 md:h-7 md:w-auto md:gap-2 md:px-2">
      {/* Keep both labels and neighboring controls in place when counts change. */}
      <span aria-hidden className="relative grid size-[18px] place-items-center">
        <Icon className={cn("size-[18px] md:size-4 md:text-muted-foreground", count > 0 && "-translate-x-0.5 translate-y-0.5 md:hidden")} />
        {count > 0 && <span className={cn(
          "absolute -top-[10px] -right-1.5 min-w-[14px] rounded-full bg-action px-0.5 text-center text-[10px] leading-[14px] font-semibold text-white tabular-nums",
          "md:inset-auto md:min-w-4 md:px-1 md:text-[11px] md:leading-4",
          warning && "bg-warning text-background",
        )}>{count > 99 ? "99+" : count}</span>}
      </span>
      <span className="hidden md:inline">{label}</span>
    </Button>
  </Popover.Trigger>
}
