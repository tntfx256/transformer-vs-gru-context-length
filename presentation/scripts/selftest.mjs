#!/usr/bin/env node
// Self-test for the template: `pnpm selftest`. Builds the deck three times and checks that
//   1. the sample deck passes `export.mjs` and numbers its slides without gaps;
//   2. a deck with Turkish, Greek, arrows and maths signs in every text style passes;
//   3. a deck with an overfull slide and a letter the deck's fonts lack fails, naming each slide.
// src/slides.tsx is put back afterwards.
import { execFileSync, spawnSync } from "node:child_process"
import { copyFileSync, readFileSync, writeFileSync } from "node:fs"

const SLIDES = "src/slides.tsx"
const KEEP = "node_modules/.tmp-slides.orig.tsx"
const head = `import { Deck } from "./deck/Deck"
import { Bullets, Callout, DataTable, Panel, SectionSlide, Slide, Stat, TitleSlide, ReferencesSlide } from "./deck/components"
`
const GOOD = `${head}
const t = "Çağrı İşleyiş ığüşöç ĞÜŞÖÇ αβγ Δ λ μ σ → ← ↑ ↓ ≤ ≥ ≠ ≈ ∞ √ ∑ − × ±"
export default function Slides() {
  return (
    <Deck>
      <TitleSlide badge={t} title={t} subtitle={t} details={[[t, t]]} />
      <Slide title={t} section={t}>
        <Bullets items={[t, <em key="i">{t}</em>, <strong key="b">{t}</strong>, <strong key="bi"><em>{t}</em></strong>]} />
        <Callout><span className="font-normal">{t}</span> <span className="font-medium">{t}</span> <span className="font-semibold">{t}</span></Callout>
      </Slide>
      <SectionSlide kicker={t} title="Çağrı αβ →" />
      <Slide title="Table" section={t}>
        <DataTable head={[t, t]} rows={[[t, t]]} size="sm" />
        <Panel title={t}><Stat value="ğ ≤ 3" label={t} /></Panel>
      </Slide>
      <ReferencesSlide refs={[t]} />
    </Deck>
  )
}
`
const BAD = `${head}
export default function Slides() {
  return (
    <Deck>
      <TitleSlide title="Fixture" />
      <Slide title="Too much" section="A">
        <Bullets items={Array.from({ length: 30 }, (_, i) => "Line " + i)} />
        <Callout>Bottom</Callout>
      </Slide>
      <Slide title="Fits" section="A"><Callout>Fine</Callout></Slide>
      <Slide title="Missing letter" section="B"><Callout>Persian سلام here</Callout></Slide>
      <ReferencesSlide refs={["x"]} />
    </Deck>
  )
}
void [DataTable, Panel, SectionSlide, Stat]
`

let failed = 0
const ok = (cond, what) => {
  console.log(`${cond ? "ok  " : "FAIL"} ${what}`)
  if (!cond) failed++
}
const build = () => {
  const r = spawnSync("pnpm", ["build"], { encoding: "utf8" })
  if (r.status !== 0) throw new Error(`build failed\n${r.stdout}${r.stderr}`)
}
const check = (theme) => {
  const r = spawnSync("node", ["scripts/export.mjs", "--theme", theme, "--out", `out/selftest-${theme}.pdf`], { encoding: "utf8" })
  return { code: r.status, text: r.stdout + r.stderr }
}
const labels = () => {
  const chrome = process.env.CHROME_PATH || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
  const dom = execFileSync(chrome, ["--headless=new", "--disable-gpu", "--virtual-time-budget=10000", "--dump-dom",
    `file://${process.cwd()}/dist/index.html?print=1`], { encoding: "utf8", maxBuffer: 1 << 30, stdio: ["ignore", "pipe", "ignore"] })
  return JSON.parse(decodeURIComponent(dom.match(/data-deck-report="([^"]*)"/)[1])).map((s) => s.label)
}

copyFileSync(SLIDES, KEEP)
try {
  build()
  for (const theme of ["dark", "light"]) {
    const r = check(theme)
    ok(r.code === 0, `sample deck passes (${theme})${r.code ? "\n" + r.text : ""}`)
  }
  const got = labels().filter((n) => n !== null)
  ok(got.length > 0 && got.every((n, i) => n === i + 1), `sample deck numbers run 1..${got.length} without gaps (${got.join(",")})`)
  ok(!/https?:\/\/(?!www\.w3\.org)[^"' )]+\.(woff2?|css|js)\b/.test(readFileSync("dist/index.html", "utf8")), "built file loads no remote font, style or script")
  ok(!/@font-face|font\/woff/.test(readFileSync("dist/index.html", "utf8")), "built file bundles no font")

  writeFileSync(SLIDES, GOOD)
  build()
  const good = check("dark")
  ok(good.code === 0, `Turkish, Greek, arrows and maths pass in every style${good.code ? "\n" + good.text : ""}`)

  writeFileSync(SLIDES, BAD)
  build()
  const bad = check("dark")
  ok(bad.code === 1, "bad fixture fails")
  ok(/slide 2 "1\. Too much": content is \d+px larger/.test(bad.text), "overflow is reported on slide 2")
  ok(!/slide 3 /.test(bad.text), "the slide that fits is not reported")
  ok(/slide 4 "3\. Missing letter": some text is drawn in /.test(bad.text), "a letter the fonts lack is reported on slide 4")
  ok(spawnSync("node", ["scripts/export.mjs", "--out", "out/selftest-dark.pdf", "--no-verify"]).status === 0, "--no-verify exits 0")
} finally {
  copyFileSync(KEEP, SLIDES)
  build()
}
console.log(failed ? `${failed} check(s) failed` : "selftest passed")
process.exit(failed ? 1 : 0)
