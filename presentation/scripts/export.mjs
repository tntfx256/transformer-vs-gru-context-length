#!/usr/bin/env node
// Print the built deck (dist/index.html) to PDF with headless Chrome, one 1600x900 page per slide.
// Usage: node scripts/export.mjs [--theme dark|light] [--out deck.pdf] [--png] [--no-verify]
//   --png also renders every page to out/<name>-NN.png (needs poppler's pdftoppm) for a visual check.
// After printing it fails (exit 1) and names the slide when content is cut off, or when text is
// drawn in a font that isn't the deck's (Exo 2, IBM Plex Sans Condensed, Menlo; DECK_FONTS=A,B,C
// names others, as they appear in `pdffonts`). --no-verify reports the same without failing.
import { execFileSync } from "node:child_process"
import { existsSync, mkdirSync, readdirSync, rmSync } from "node:fs"
import path from "node:path"
import { pathToFileURL } from "node:url"

const args = process.argv.slice(2)
const opt = (name, dflt) => {
  const i = args.indexOf(`--${name}`)
  return i >= 0 ? args[i + 1] : dflt
}
const theme = opt("theme", "dark")
const html = path.resolve("dist/index.html")
const out = path.resolve(opt("out", `out/deck-${theme}.pdf`))
if (!existsSync(html)) throw new Error("dist/index.html missing: run `pnpm build` first")
mkdirSync(path.dirname(out), { recursive: true })

const chrome =
  process.env.CHROME_PATH ||
  [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
  ].find(existsSync)
if (!chrome) throw new Error("Chrome not found; set CHROME_PATH")

const url = `${pathToFileURL(html).href}?print=1&theme=${theme}`
const run = (flags) =>
  execFileSync(chrome, ["--headless=new", "--disable-gpu", "--virtual-time-budget=10000", ...flags, url], {
    stdio: ["ignore", "pipe", "ignore"],
    maxBuffer: 1 << 30,
    encoding: "utf8",
  })

run(["--no-pdf-header-footer", `--print-to-pdf=${out}`])
console.log(`PDF: ${out}`)

if (args.includes("--png")) {
  const base = out.replace(/\.pdf$/, "")
  for (const f of readdirSync(path.dirname(base))) {
    if (f.startsWith(`${path.basename(base)}-`) && f.endsWith(".png")) rmSync(path.join(path.dirname(base), f))
  }
  execFileSync("pdftoppm", ["-r", "60", "-png", out, base])
  console.log(`PNGs: ${base}-NN.png`)
}

// Checks. They fail the run (exit 1) unless --no-verify is given.
const problems = []
const headings = {}

// The deck measures each slide's overflow in print mode and leaves
// a report on <html>; see usePrintReport in src/deck/Deck.tsx.
const dom = run(["--window-size=1600,900", "--dump-dom"])
const m = dom.match(/data-deck-report="([^"]*)"/)
if (!m) {
  problems.push("no layout report in the page: is this deck built from the current template?")
} else {
  const report = JSON.parse(decodeURIComponent(m[1]))
  for (const s of report) {
    const where = `slide ${s.slide}${s.heading ? ` "${s.heading}"` : ""}`
    if (s.overflow > 0) problems.push(`${where}: content is ${s.overflow}px larger than the slide and is cut off`)
    headings[s.slide] = where
  }
  console.log(`Measured ${report.length} slides`)
}

// Fonts, read from the PDF page by page: every font it embeds must be one of the deck's own.
// Another name means a font isn't installed, or a letter or symbol isn't in it.
const fonts = (process.env.DECK_FONTS || "Exo2,IBMPlexSans,Menlo").split(",")
const own = (name) => fonts.some((f) => name.replace(/[\s-]/g, "").startsWith(f))
const fontsOn = (page) =>
  execFileSync("pdffonts", page ? ["-f", String(page), "-l", String(page), out] : [out], { encoding: "utf8" })
    .split("\n")
    .slice(2)
    .filter(Boolean)
    .map((row) => row.split(/\s+(?=Type 1|Type 3|TrueType|CID )/)[0].trim().replace(/^[A-Z]{6}\+/, ""))
try {
  const all = [...new Set(fontsOn())]
  for (const f of fonts.slice(0, 2)) {
    if (!all.some((name) => name.replace(/[\s-]/g, "").startsWith(f))) problems.push(`the font ${f} is not in the PDF: install it on this Mac (Exo 2, IBM Plex Sans Condensed)`)
  }
  if (all.some((name) => !own(name))) {
    const pages = Number(execFileSync("pdfinfo", [out], { encoding: "utf8" }).match(/Pages:\s+(\d+)/)[1])
    for (let page = 1; page <= pages; page++) {
      const stray = [...new Set(fontsOn(page))].filter((name) => !own(name))
      if (stray.length) problems.push(`${headings[page] ?? `slide ${page}`}: some text is drawn in ${stray.join(", ")}, not the deck's fonts: a letter or symbol they lack, or a figure with its own font`)
    }
  }
} catch (e) {
  problems.push(`fonts not checked: pdffonts and pdfinfo (poppler) are needed (${e.code ?? e.message})`)
}

if (problems.length) {
  for (const p of problems) console.error(`CHECK FAILED (${theme}): ${p}`)
  if (!args.includes("--no-verify")) process.exit(1)
} else {
  console.log(`Checks passed (${theme})`)
}
