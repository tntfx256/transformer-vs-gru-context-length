import type { ReactNode } from "react"
import { cn } from "@/lib/utils"
import { Badge } from "@/components/ui/badge"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { useSlide } from "./context"

/* ---------------------------------------------------------------- frame -- */

type SlideProps = {
  /** Heading shown at top left. Numbered automatically unless `number={false}`. */
  title?: ReactNode
  /** Small section label at top right; also drives Up/Down section jumps. */
  section?: string
  /** Prefix the heading with a running number ("3. Title"). Pass a number to override. */
  number?: boolean | number
  className?: string
  children?: ReactNode
}

/** The 1600x900 frame every layout sits in: padding, header with rule, body that fills the rest. */
export function Slide({ title, section, number = true, className, children }: SlideProps) {
  const { label: running } = useSlide()
  const label = typeof number === "number" ? number : number ? running : null
  return (
    <section className="flex h-[900px] w-[1600px] flex-col bg-surface px-[100px] pt-[60px] pb-[56px]">
      {title && (
        <header className="mb-8 flex shrink-0 items-baseline justify-between gap-6 border-b-2 pb-4">
          <h2 className="font-heading text-[42px] leading-tight font-medium tracking-tight text-primary">
            {label !== null && `${label}. `}
            {title}
          </h2>
          {section && <span className="text-[22px] whitespace-nowrap text-muted-foreground">{section}</span>}
        </header>
      )}
      <div data-slide-body className={cn("flex min-h-0 flex-1 flex-col justify-center-safe gap-7 text-[26px] leading-normal", className)}>
        {children}
      </div>
    </section>
  )
}

/* ------------------------------------------------------------ building blocks -- */

export function Bullets({ items, className }: { items: ReactNode[]; className?: string }) {
  return (
    <ul className={cn("flex flex-col gap-3.5", className)}>
      {items.map((it, i) => (
        <li key={i} className="relative pl-8 text-[24px] leading-snug">
          <span aria-hidden className="absolute top-[0.5em] left-1.5 size-[0.36em] bg-primary" />
          {it}
        </li>
      ))}
    </ul>
  )
}

export function Callout({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <div className={cn("relative shrink-0 overflow-hidden rounded-xl bg-callout py-5 pr-7 pl-8 text-[25px] leading-snug", className)}>
      <Pill />
      {children}
    </div>
  )
}

/**
 * The Windows 11 selection pill (WinUI NavigationView: a 3 px bar, radius 2, on the item's edge, accent colour),
 * centred on its box's border line, which clips the outer half. Its length follows the box: it runs along the whole
 * straight part of that border, from one corner's radius to the other's. `side="left"` (default) or `"right"`
 * gives a vertical pill, `"top"` or `"bottom"` a horizontal one. The box needs `relative overflow-hidden`; `inset` is its corner
 * radius (default the boxes' `rounded-xl`).
 */
export function Pill({
  color,
  side = "left",
  inset = "var(--radius-xl)",
  className,
}: {
  color?: string
  side?: "left" | "right" | "top" | "bottom"
  inset?: string
  className?: string
}) {
  const vertical = side === "left" || side === "right"
  const place = vertical
    ? { top: inset, bottom: inset, [side]: 0 }
    : { left: inset, right: inset, [side]: 0 }
  return (
    <span
      aria-hidden
      className={cn(
        "absolute rounded-full bg-primary",
        vertical ? "w-1.5" : "h-1.5",
        { left: "-translate-x-1/2", right: "translate-x-1/2", top: "-translate-y-1/2", bottom: "translate-y-1/2" }[side],
        className,
      )}
      style={{ ...place, ...(color ? { background: color } : {}) }}
    />
  )
}

/** A flat shadcn Card with the deck's sizes. `accent` adds a pill of that colour on its left border (any CSS colour). */
export function Panel({
  title,
  accent,
  children,
  className,
}: {
  title?: ReactNode
  accent?: string
  children: ReactNode
  className?: string
}) {
  return (
    <Card className={cn("relative justify-center gap-4 overflow-hidden rounded-xl bg-card py-7 text-[24px] shadow-none ring-1 ring-border [--card-spacing:--spacing(8)]", className)}>
      {accent && <Pill color={accent} />}
      {title && (
        <CardHeader>
          <CardTitle className="font-heading text-[30px] font-medium text-primary">{title}</CardTitle>
        </CardHeader>
      )}
      <CardContent className="leading-snug">{children}</CardContent>
    </Card>
  )
}

export function Grid({ cols = 2, children, className }: { cols?: 2 | 3 | 4; children: ReactNode; className?: string }) {
  const c = { 2: "grid-cols-2", 3: "grid-cols-3", 4: "grid-cols-4" }[cols]
  return <div className={cn("grid items-stretch gap-8", c, className)}>{children}</div>
}

export function Figure({ src, alt, caption, className }: { src: string; alt: string; caption?: ReactNode; className?: string }) {
  return (
    <figure className={cn("flex h-full w-full flex-col items-center justify-center gap-3 rounded-xl border bg-card p-5", className)}>
      <img src={src} alt={alt} className="h-auto max-h-[560px] w-full min-w-0 rounded-md bg-white object-contain p-1.5" />
      {caption && <figcaption className="text-center text-[17px] text-muted-foreground">{caption}</figcaption>}
    </figure>
  )
}

export function Stat({ value, label }: { value: ReactNode; label: ReactNode }) {
  return (
    <div className="text-center">
      <div className="font-heading text-[56px] leading-none font-extrabold text-primary">{value}</div>
      <div className="mt-2 text-[20px] font-medium text-muted-foreground">{label}</div>
    </div>
  )
}

export function StatRow({ stats }: { stats: { value: ReactNode; label: ReactNode }[] }) {
  return (
    <div className="grid shrink-0 gap-6" style={{ gridTemplateColumns: `repeat(${stats.length}, 1fr)` }}>
      {stats.map((s, i) => (
        <Stat key={i} {...s} />
      ))}
    </div>
  )
}

/** A shadcn Table styled like the deck: accent header, striped rows, wrapping cells. */
export function DataTable({
  head,
  rows,
  align,
  size = "md",
  className,
}: {
  head: ReactNode[]
  rows: ReactNode[][]
  /** Per-column alignment, e.g. ["left", "right", "right"]. */
  align?: ("left" | "right" | "center")[]
  size?: "sm" | "md"
  className?: string
}) {
  const text = size === "sm" ? "text-[18px]" : "text-[22px]"
  const pad = size === "sm" ? "px-4 py-2.5" : "px-5 py-3.5"
  const a = (i: number) => (align?.[i] === "right" ? "text-right" : align?.[i] === "center" ? "text-center" : "text-left")
  return (
    <Table className={cn("border", text, className)}>
      <TableHeader>
        <TableRow className="hover:bg-transparent">
          {head.map((h, i) => (
            <TableHead key={i} className={cn("h-auto border bg-card font-heading font-bold whitespace-normal text-primary", pad, a(i))}>
              {h}
            </TableHead>
          ))}
        </TableRow>
      </TableHeader>
      <TableBody>
        {rows.map((r, ri) => (
          <TableRow key={ri} className="even:bg-stripe hover:bg-transparent">
            {r.map((c, ci) => (
              <TableCell key={ci} className={cn("border whitespace-normal", pad, a(ci))}>
                {c}
              </TableCell>
            ))}
          </TableRow>
        ))}
      </TableBody>
    </Table>
  )
}

/* ---------------------------------------------------------------- layouts -- */

/** Cover: badge, title, subtitle, a details card on the left; any visual on the right. */
export function TitleSlide({
  badge,
  title,
  subtitle,
  details,
  visual,
}: {
  badge?: ReactNode
  title: ReactNode
  subtitle?: ReactNode
  details?: [ReactNode, ReactNode][]
  visual?: ReactNode
}) {
  return (
    <Slide number={false} section="Title" className="grid grid-cols-2 items-center gap-14">
      <div className="flex flex-col justify-center">
        {badge && (
          <Badge variant="outline" className="mb-6 h-auto rounded-md bg-secondary px-4 py-1.5 text-[17px] font-medium tracking-wider text-primary uppercase">
            {badge}
          </Badge>
        )}
        <h1 className="mb-5 font-heading text-[56px] leading-[1.15] font-medium tracking-tight text-primary">{title}</h1>
        {subtitle && <p className="mb-9 font-heading text-[30px] leading-snug font-light text-muted-foreground">{subtitle}</p>}
        {details && (
          <Panel className="max-w-[640px] py-6">
            <Bullets
              className="gap-2.5"
              items={details.map(([k, v], i) => (
                <span key={i}>
                  <strong>{k}:</strong> {v}
                </span>
              ))}
            />
          </Panel>
        )}
      </div>
      <div className="flex h-full w-full items-center">{visual}</div>
    </Slide>
  )
}
TitleSlide.unnumbered = true

/** Big centred section divider. */
export function SectionSlide({ kicker, title, section }: { kicker?: ReactNode; title: ReactNode; section?: string }) {
  return (
    <Slide number={false} section={section} className="items-center text-center">
      {kicker && <div className="font-heading text-[28px] tracking-widest text-muted-foreground uppercase">{kicker}</div>}
      <h2 className="font-heading text-[80px] leading-tight font-semibold text-primary">{title}</h2>
    </Slide>
  )
}
SectionSlide.unnumbered = true

/** Figure on the left (wider), explanation on the right. Set `flip` to swap sides. */
export function FigureSlide({
  title,
  section,
  figure,
  children,
  flip,
}: {
  title: ReactNode
  section?: string
  figure: ReactNode
  children: ReactNode
  flip?: boolean
}) {
  return (
    <Slide title={title} section={section} className="grid grid-cols-[1.25fr_1fr] items-stretch gap-8">
      {flip ? (
        <>
          {children}
          {figure}
        </>
      ) : (
        <>
          {figure}
          {children}
        </>
      )}
    </Slide>
  )
}

/** Closing slide: summary on the left, thank-you on the right. */
export function ClosingSlide({
  title = "Conclusion",
  section = "Summary & Questions",
  points,
  thanks = "Thank you",
  contact,
}: {
  title?: ReactNode
  section?: string
  points: ReactNode[]
  thanks?: ReactNode
  contact?: ReactNode
}) {
  return (
    <Slide title={title} section={section} className="grid grid-cols-2 items-center gap-12">
      <Panel>
        <Bullets items={points} />
      </Panel>
      <div className="text-center">
        <div className="font-heading text-[96px] leading-none font-extrabold text-primary">{thanks}</div>
        <div className="mt-5 text-[26px] font-medium text-muted-foreground">Questions?</div>
        {contact && <div className="mt-8 text-[20px] text-muted-foreground">{contact}</div>}
      </div>
    </Slide>
  )
}

export function ReferencesSlide({ refs, title = "References" }: { refs: ReactNode[]; title?: ReactNode }) {
  return (
    <Slide title={title} section="Sources" number={false} className="justify-start">
      <Bullets className="gap-3 [&_li]:text-[19px]" items={refs} />
    </Slide>
  )
}
ReferencesSlide.unnumbered = true
