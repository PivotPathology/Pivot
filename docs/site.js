"use strict"

const select = (s, root = document) => root.querySelector(s)
const all = (s, root = document) => Array.from(root.querySelectorAll(s))
const element = (name, text, className) => {
  const result = document.createElement(name)
  if (text !== undefined) result.textContent = text
  if (className) result.className = className
  return result
}

function publication(info) {
  for (const link of all("[data-link]")) {
    const url = info[link.dataset.link]
    if (url) {
      link.href = url
      link.hidden = false
    }
  }
  const hasResources = Boolean(info.paper || info.code || info.models || info.bibtex)
  select("#resources").hidden = !hasResources
  select('nav a[href="#resources"]').hidden = !hasResources
  const byline = select("#byline")
  if (info.authors?.length) {
    byline.hidden = false
    info.authors.forEach((a, i) => {
      const name = element(a.url ? "a" : "span", a.name)
      if (a.url) name.href = a.url
      const marks = [...(a.affiliations || [])]
      if (a.equal) marks.push("*")
      if (a.corresponding) marks.push("†")
      if (marks.length) name.append(element("sup", marks.join(", ")))
      if (i) byline.append(", ")
      byline.append(name)
    })
    info.affiliations?.forEach((affiliation, i) => byline.append(element("small", (i + 1) + " " + affiliation)))
    const key = []
    if (info.authors.some(a => a.equal)) key.push("* Equal contribution")
    if (info.authors.some(a => a.corresponding)) key.push("† Corresponding author")
    if (key.length) byline.append(element("small", key.join("  ·  ")))
  }
  if (info.bibtex) {
    const citation = select("#citation")
    citation.hidden = false
    const pre = select("pre", citation)
    pre.textContent = info.bibtex
    const copy = select("button", citation)
    copy.onclick = async () => {
      try {
        await navigator.clipboard.writeText(info.bibtex)
        copy.textContent = "Copied"
      } catch {
        window.getSelection().selectAllChildren(pre)
        copy.textContent = "Text selected"
      }
      setTimeout(() => { copy.textContent = "Copy BibTeX" }, 2200)
    }
  }
}
publication(window.pivotPublication || {})

const menu = select("#menu")
const navigation = select("#navigation")
const links = all("a:not([hidden])", navigation)
function setMenu(open) {
  navigation.classList.toggle("open", open)
  menu.setAttribute("aria-expanded", String(open))
}
menu.onclick = () => setMenu(!navigation.classList.contains("open"))
document.addEventListener("click", event => {
  if (!menu.contains(event.target)) setMenu(false)
})
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && navigation.classList.contains("open")) {
    setMenu(false)
    menu.focus()
  }
})
function currentSection() {
  const bottom = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 2
  let current = links[0]
  for (const link of links) {
    if (bottom || select(link.hash).getBoundingClientRect().top <= 125) current = link
  }
  if (current.hasAttribute("aria-current")) return
  links.forEach(link => link.removeAttribute("aria-current"))
  current.setAttribute("aria-current", "location")
}
window.addEventListener("scroll", currentSection, {passive:true})
window.addEventListener("resize", currentSection)
currentSection()

const figures = [
  {
    key:"framework", label:"Framework", width:2460, height:1000,
    caption:"The original caption stays intact as Pivot adds text targets and links images that share concepts.",
    alt:"Pivot framework from the ontology bank through offline retrieval to training with three losses"
  },
  {
    key:"retrieval", label:"Concept retrieval", width:1900, height:1162,
    caption:"The histograms show why raw scores differ. Quantiles put the three encoders on a common scale before their scores are added.",
    alt:"Three encoders give different scores for necrosis. Pivot converts them to percentiles for each encoder and concept, then sums them to rank concepts."
  },
  {
    key:"targets", label:"Training targets", width:1800, height:1201,
    caption:"The shaded cells mark positive pairs. IOC includes both occurrences of B. VOC excludes the diagonal.",
    alt:"The batch contains three images with three concepts each. ITC is diagonal, IOC includes both occurrences of B for images 1 and 2, and VOC links only those two images."
  }
]
const steps = all(".steps button")
const figure = select("#figure-image")
const figureLink = select(".figure-link")
const dialog = select("dialog")
let figureIndex = 0
steps.forEach((step, index) => {
  step.onclick = () => {
    if (index === figureIndex) return
    steps.forEach((item, i) => {
      item.setAttribute("aria-pressed", String(i === index))
      document.getElementById(item.getAttribute("aria-controls")).hidden = i !== index
    })
    figureIndex = index
    const next = figures[index]
    figure.style.visibility = "hidden"
    figure.onload = figure.onerror = () => { figure.style.visibility = "" }
    figure.loading = "eager"
    figure.src = figureLink.href = "assets/figures/" + next.key + ".png"
    figure.alt = next.alt
    figure.width = next.width
    figure.height = next.height
    select("#figure-number").textContent = "Fig. " + (index+2)
    select("#figure-caption").textContent = next.caption
  }
})
const scrollArea = select(".zoom-scroll")
const zoom = select("#zoom-size")
function zoomTo(large) {
  scrollArea.classList.toggle("large", large)
  zoom.textContent = large ? "Fit figure" : "Zoom in"
  scrollArea.scrollTo(0, 0)
}
zoom.onclick = () => zoomTo(!scrollArea.classList.contains("large"))
select("img", dialog).onclick = zoom.onclick
figureLink.onclick = event => {
  if (!dialog.showModal || event.ctrlKey || event.metaKey || event.shiftKey) return
  event.preventDefault()
  const full = select("img", dialog)
  full.src = figure.src
  full.alt = figure.alt
  select("#zoom-title").textContent = figures[figureIndex].label
  dialog.showModal()
  zoomTo(false)
  select("#close").focus()
}
select("#open-figure").onclick = () => figureLink.click()
select("#close").onclick = () => dialog.close()
dialog.onclick = event => { if (event.target === dialog) dialog.close() }

// Paper Tables 1, 2 (Pivot columns) and 3. Pairs are [WF1, BAcc] for each task, then the reported average.
const scores = {
  matched: [
    ["Quilt-Net", 0.60, 0.60, 0.09, 0.26, 0.32, 0.40, 0.33, 0.42],
    ["Pivot-Quilt", 0.65, 0.61, 0.30, 0.51, 0.30, 0.42, 0.42, 0.51],
    ["KEP", 0.61, 0.60, 0.53, 0.44, 0.42, 0.50, 0.52, 0.52],
    ["Pivot-KEP", 0.77, 0.74, 0.49, 0.41, 0.65, 0.70, 0.63, 0.62]
  ],
  scale: [
    ["Pivot-L", 0.75, 0.73, 0.67, 0.70, 0.74, 0.75, 0.61, 0.61, 0.62, 0.65, 0.88, 0.88, 0.61, 0.62, 0.57, 0.57, 0.43, 0.43, 0.65, 0.66],
    ["Pivot-H", 0.94, 0.91, 0.63, 0.73, 0.65, 0.71, 0.82, 0.82, 0.86, 0.86, 0.96, 0.96, 0.78, 0.79, 0.37, 0.49, 0.55, 0.55, 0.73, 0.76]
  ],
  efficiency: [
    ["KEP-16", 0.66, 0.63, 0.58, 0.50, 0.53, 0.61, 0.59, 0.58],
    ["CONCH", 0.77, 0.76, 0.41, 0.58, 0.61, 0.66, 0.60, 0.66],
    ["PathGen-CLIP", 0.64, 0.65, 0.51, 0.56, 0.61, 0.59, 0.58, 0.60],
    ["PivotP", 0.74, 0.72, 0.62, 0.57, 0.64, 0.71, 0.67, 0.67]
  ]
}
const tasks = ["CRC-100K", "SICAP", "WSSS4LUAD", "BACH", "PanNuke", "LC25000", "SkinCancer", "CRC-MSI", "RenalCell"]
const metrics = ["Weighted F1", "Balanced accuracy"]
const inSentence = ["weighted F1", "balanced accuracy"]
const titles = {matched:"Matched zero-shot comparisons", scale:"Zero-shot performance at scale", efficiency:"Learning from 223,169 public pairs"}
let view = "matched"
let metric = 0

function addBar(label, score, feature, divider = false) {
  const row = element("div", undefined, "bar")
  row.classList.toggle("featured", feature)
  row.classList.toggle("break", divider)
  const rail = element("div", undefined, "track")
  const bar = element("span")
  bar.style.width = score * 100 + "%"
  rail.append(bar)
  row.append(element("span", label), rail, element("strong", score.toFixed(2)))
  select("#plot").append(row)
}

function scoreTable(labels) {
  const table = element("table")
  table.createCaption().textContent = "Table " + ({matched:1, scale:2, efficiency:3})[view] + " · " + metrics[metric] + " by task"
  const header = table.createTHead().insertRow()
  const body = table.createTBody()
  for (const label of ["Task", ...scores[view].map(row => row[0])]) {
    const th = element("th", label)
    th.scope = "col"
    header.append(th)
  }
  labels.forEach((label, i) => {
    const row = body.insertRow()
    const th = element("th", label)
    th.scope = "row"
    row.append(th)
    for (const values of scores[view]) row.insertCell().textContent = values[1 + 2*i + metric].toFixed(2)
    if (label === "Average") row.className = "featured"
  })
  select(".table-scroll").replaceChildren(table)
}

function showResults() {
  all("[data-view]").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.view === view)))
  all("[data-metric]").forEach(b => b.setAttribute("aria-pressed", String(+b.dataset.metric === metric)))
  select("#chart-title").textContent = titles[view]
  const plot = select("#plot")
  plot.replaceChildren()
  const labels = [...tasks.slice(0, view === "scale" ? 9 : 3), "Average"]
  const rows = scores[view]
  select("#plot-title").textContent = view === "scale" ? "Pivot-H by task" : "Three-task average"
  let note
  if (view === "scale") {
    const h = rows[1]
    labels.forEach((name, i) => addBar(name, h[1 + 2*i + metric], i === 9, i === 9))
    note = "Trained on 2.9M public pairs, Pivot-H has the highest nine-task averages in Table 2 at 0.73 weighted F1 and 0.76 balanced accuracy. The models differ in their encoders and training recipes."
  } else {
    rows.forEach((row, index) => addBar(row[0], row.at(metric - 2), row[0].startsWith("Pivot"), view === "matched" && index === 2))
    const gain = i => (rows[i+1].at(metric - 2) - rows[i].at(metric - 2)).toFixed(2)
    note = view === "matched"
      ? "With the same training data, encoders and schedule as each baseline, Pivot increases average " + inSentence[metric] + " by " + gain(0) + " for Quilt-Net and " + gain(2) + " for KEP."
      : "PivotP averages 0.67 on both metrics using 223,169 public PathCap pairs. It matches or exceeds models trained on more than five times as many pairs in Table 3."
  }
  const ticks = element("div", undefined, "axis")
  ticks.setAttribute("aria-hidden", "true")
  for (const tick of ["0", "0.25", "0.50", "0.75", "1"]) ticks.append(element("span", tick))
  plot.append(ticks)
  select("#result-note").textContent = note
  scoreTable(labels)
}
for (const b of all("[data-view]")) b.onclick = () => { view = b.dataset.view; showResults() }
for (const b of all("[data-metric]")) b.onclick = () => { metric = +b.dataset.metric; showResults() }
showResults()
