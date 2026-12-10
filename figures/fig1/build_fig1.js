// Fig. 1 | The order-book argument and how the paper tests it — built as one native PowerPoint slide.
//
//   node build_fig1.js                 -> ../out/main/fig1_framework.pptx
//
// Every point, line, block and text item is a native, separately named PowerPoint object (Selection Pane shows
// the names); only the small line icons are images (Tabler icons rendered to PNG at 4x their printed size).
// Sizes are in millimetres from the top-left corner of the 180 mm wide slide; colours and type come from
// ../tokens/tokens.json, the same tokens the Python figures use. Numbers come from ../data/numbers.json and the
// Source Data, so the figure and the text cannot drift apart. Text is ink, ink2 or white only; colour sits on the
// marks, and the colour key at the bottom is the colour dictionary of the whole paper.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const tb = require("react-icons/tb");

const ROOT = path.resolve(__dirname, "..");
const T = JSON.parse(fs.readFileSync(path.join(ROOT, "tokens/tokens.json"), "utf8"));
// design scheme, as in figkit/style.py: FIG_SCHEME (else tokens.json "scheme") names tokens/schemes/<name>.json
const SCHEME = (process.env.FIG_SCHEME || T.scheme || "").trim();
if (SCHEME) {
  const S = JSON.parse(fs.readFileSync(path.join(ROOT, "tokens/schemes", SCHEME + ".json"), "utf8"));
  for (const [fam, tiers] of Object.entries(S.family || {})) Object.assign(T.family[fam], tiers);
  Object.assign(T.neutral, S.neutral || {});
}
// neutral context (as figkit/style.py C.ctx): today the demand greys
T.family.ctx = { ...T.family.demand };
// role-based colour (as figkit/style.py use_roles): FIG_ROLES names a chord file, FIG_ROLE_TABLE the role
// table; every family the table names for "fig1" takes its role's tiers, and ctx takes the neutral role N
const ROLE_MODE = !!process.env.FIG_ROLES;
if (ROLE_MODE) {
  const R = JSON.parse(fs.readFileSync(process.env.FIG_ROLES, "utf8")).roles;
  const TAB = JSON.parse(fs.readFileSync(process.env.FIG_ROLE_TABLE, "utf8")).figures.fig1 || {};
  T.family.ctx = { ...R.N };
  for (const [fam, spec] of Object.entries(TAB)) {
    if (fam.startsWith("_")) continue;
    const [role, shift] = typeof spec === "string" ? [spec, {}] : [spec.role, spec.tiers || {}];
    T.family[fam] = Object.fromEntries(["L", "F", "M", "D"].map((t) => [t, R[role][shift[t] || t]]));
    T.family[fam].S = R[role].S || T.family[fam].M;
  }
}
const OUT = path.join(ROOT, process.env.FIG_OUT || "out", "main");
// numbers.json is written by Python and may contain NaN, which JSON.parse rejects
const N = Object.fromEntries(Object.entries(JSON.parse(fs.readFileSync(path.join(ROOT, "data/numbers.json"), "utf8")
  .replace(/\bNaN\b/g, "null"))).map(([k, v]) => [k, v.value]));
const csv = (name) => {
  const [head, ...rows] = fs.readFileSync(path.join(ROOT, "data/source_data", name + ".csv"), "utf8").trim().split("\n");
  const keys = head.split(",");
  return rows.map((r) => Object.fromEntries(r.split(",").map((v, i) => [keys[i], v])));
};

// layout: centre of panel a's loop, top of panel b and, from them, the slide height (rows 3 mm apart; the colour key
// sits 6.5 mm below panel b's time axis and 2.5 mm above the bottom edge)
// TOP: y of the letter "a" text box, set so its ink starts 0.3 mm below the slide top (PowerPoint text boxes carry
// about 1 mm of leading above the glyphs); BOTTOM: slide height below BY, set so the colour key's ink ends 0.3 mm above
// the bottom edge, the same outer blank as the Python figures (figkit io.save trims those to 0.3 mm)
const TOP = -0.7, CY = 35.1, BY = 72.1, BOTTOM = 46.4;
// LOOP_DX: the loop, its node labels and the lever pills sit this far right of their first position, so that the
// right-most label ends at the right edge of the slide; the dataset cards stay at the left edge
const LOOP_DX = 13.6;
const W = 180, H = BY + BOTTOM;              // slide, mm
const IN = (mm) => mm / 25.4;
const hex = (c) => c.replace("#", "").toUpperCase();
const F = T.family, NU = T.neutral, FS = T.font, LW = T.stroke_pt;
// type scale, as in figkit/style.py typeset: when Fig. 1 is listed in tokens "compact", headings (node, centre and
// card titles) take compact.axis_pt and all other text compact.text_pt; otherwise the standard sizes. Bold: letters only.
const CP = T.compact || {};
const COMPACT = (CP.figures || []).includes("fig1");
const TXT = COMPACT ? CP.text_pt : FS.t2_pt, HEAD = COMPACT ? CP.axis_pt : FS.t1_pt;
const INK = hex(NU.ink), INK2 = hex(NU.ink2), WHITE = "FFFFFF";
const fmt1 = (v) => Number(v).toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const fmt0 = (v) => Math.round(Number(v)).toLocaleString("en-US");

const pres = new pptxgen();
pres.defineLayout({ name: "FIG1", width: IN(W), height: IN(H) });
pres.layout = "FIG1";
pres.title = "Fig. 1";
const slide = pres.addSlide();
slide.background = { color: WHITE };

// ---------------------------------------------------------------------------------------------- primitives
function text(name, s, x, y, w, h, o = {}) {
  slide.addText(s, {
    objectName: name, x: IN(x), y: IN(y), w: IN(w), h: IN(h), margin: 0, isTextBox: true,
    fontFace: FS.family, fontSize: o.size || TXT, color: o.color || INK, bold: !!o.bold,
    align: o.align || "left", valign: o.valign || "middle", fit: "none", wrap: o.wrap !== false,
    lineSpacingMultiple: o.ls || 0.95, paraSpaceBefore: 0, paraSpaceAfter: 0,
  });
}
function runs(name, parts, x, y, w, h, o = {}) {      // several styled runs (lines) in one text box
  const arr = parts.map((p, i) => ({ text: p.t, options: { fontSize: p.size || TXT, bold: !!p.bold, color: p.color || INK,
    breakLine: i < parts.length - 1 } }));
  slide.addText(arr, { objectName: name, x: IN(x), y: IN(y), w: IN(w), h: IN(h), margin: 0, isTextBox: true,
    fontFace: FS.family, align: o.align || "left", valign: o.valign || "middle", fit: "none",
    lineSpacingMultiple: o.ls || 1.0, paraSpaceBefore: 0, paraSpaceAfter: 0 });
}
function box(name, x, y, w, h, fill, o = {}) {
  slide.addShape(o.round === false ? pres.shapes.RECTANGLE : pres.shapes.ROUNDED_RECTANGLE, {
    objectName: name, x: IN(x), y: IN(y), w: IN(w), h: IN(h),
    ...(fill ? { fill: { color: hex(fill), transparency: o.transp || 0 } } : {}),
    line: o.line ? { color: hex(o.line), width: o.lw || LW.guide } : { type: "none" },
    rectRadius: o.round === false ? undefined : (o.r === undefined ? 0.12 : o.r),
  });
}
// straight line from (x1, y1) to (x2, y2) in mm; arrowheads by option
function line(name, x1, y1, x2, y2, color, o = {}) {
  const x = Math.min(x1, x2), y = Math.min(y1, y2), w = Math.abs(x2 - x1), h = Math.abs(y2 - y1);
  const flipH = x2 < x1, flipV = y2 < y1;
  const ln = { color: hex(color), width: o.lw || LW.secondary };
  if (o.dash) ln.dashType = o.dash;
  if (o.end) ln.endArrowType = o.end;
  if (o.begin) ln.beginArrowType = o.begin;
  slide.addShape(pres.shapes.LINE, { objectName: name, x: IN(x), y: IN(y), w: IN(w), h: IN(h), flipH, flipV, line: ln });
}
function tri(name, x, y, w, h, fill, rot = 0) {
  slide.addShape(pres.shapes.ISOSCELES_TRIANGLE, { objectName: name, x: IN(x), y: IN(y), w: IN(w), h: IN(h),
    fill: { color: hex(fill) }, line: { type: "none" }, rotate: rot });
}
// path through points in mm (native custom geometry, editable in PowerPoint): filled polygon, or open stroked polyline
function geom(name, pts, o) {
  const xs = pts.map((q) => q[0]), ys = pts.map((q) => q[1]);
  const x0 = Math.min(...xs), y0 = Math.min(...ys);
  const p = pts.map((q, i) => ({ x: IN(q[0] - x0), y: IN(q[1] - y0), ...(i === 0 ? { moveTo: true } : {}) }));
  slide.addShape(pres.shapes.CUSTOM_GEOMETRY, {
    objectName: name, x: IN(x0), y: IN(y0), w: IN(Math.max(Math.max(...xs) - x0, 0.01)), h: IN(Math.max(Math.max(...ys) - y0, 0.01)),
    ...o, points: o.fill ? [...p, { close: true }] : p,
  });
}
const poly = (name, pts, fill, o = {}) => geom(name, pts, { fill: { color: hex(fill), transparency: o.transp || 0 }, line: { type: "none" } });
const polyline = (name, pts, color, o = {}) =>
  geom(name, pts, { line: { color: hex(color), width: o.lw || LW.secondary, ...(o.dash ? { dashType: o.dash } : {}) } });
async function icon(name, Comp, color, x, y, size) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + hex(color), size: 512, strokeWidth: 1.6 }));
  const png = await sharp(Buffer.from(svg)).resize(512, 512).png().toBuffer();
  slide.addImage({ objectName: name, data: "image/png;base64," + png.toString("base64"), x: IN(x), y: IN(y), w: IN(size), h: IN(size) });
}
const letter = (s, x, y) => text(`letter_${s}`, s, x, y, 5, 4, { size: FS.letter_pt, bold: true, valign: "top" });
// panel letter only, as in the Python figures (figkit Canvas.head): the figures carry no panel titles
const head = (s, x, y) => letter(s, x, y);
// horizontal bracket with downward ticks, line in the colour of what it groups, ink label above (as in Fig. 4a)
function phase(name, x0_, x1_, y, label, color) {
  polyline(`${name}_bracket`, [[x0_, y + 1.0], [x0_, y], [x1_, y], [x1_, y + 1.0]], color, { lw: LW.secondary });
  text(`${name}_label`, label, (x0_ + x1_) / 2 - 20, y - 3.0, 40, 2.8, { align: "center", valign: "bottom" });
}

// ---------------------------------------------------------------------------------------------- numbers
// the article's chain of numbers: records -> load -> segments; locations -> sites -> positions; accounts -> items
const segments = N.segments, candidate = N.candidate_gw, positions = N.n_slots, sites = N.n_usable, locations = N.n_candidate;
const records = 6004;          // data-centre source records, operating facilities included (quoted in the article; not in numbers.json)
const accounts = 27, items = 47, learning = 15;   // INL capital accounts, cost items, items that learn (the article's Methods)

async function build() {
  // ============================================================================================ panel a
  // three dataset cards (left; each feeds its node with a straight arrow that meets the disc away from the loop arrows) -> the economies-of-series loop, four glyph
  // nodes joined by native arc arrows, with coordinated deployment in its centre; the loop fills the width
  head("a", 0, TOP);
  const R = 23, cxr = 110 + LOOP_DX, cyr = CY, rN = 5.2, gap = 15.5, g = rN / 4.5;   // g scales the glyphs
  const node = { top: [cxr, cyr - R], right: [cxr + R, cyr], bottom: [cxr, cyr + R], left: [cxr - R, cyr] };
  const arcs = [["orders_to_experience", 270 + gap, 360 - gap], ["experience_to_cost", gap, 90 - gap],
                ["cost_to_breakeven", 90 + gap, 180 - gap], ["breakeven_to_orders", 180 + gap, 270 - gap]];
  for (const [k, a0, a1] of arcs) {
    slide.addShape(pres.shapes.ARC, { objectName: `a_loop_${k}`, x: IN(cxr - R), y: IN(cyr - R), w: IN(2 * R), h: IN(2 * R),
      angleRange: [a0, a1], line: { color: INK2, width: LW.primary, endArrowType: "triangle" } });
  }
  for (const [k, [x, y]] of Object.entries(node)) {
    slide.addShape(pres.shapes.OVAL, { objectName: `a_node_${k}`, x: IN(x - rN), y: IN(y - rN), w: IN(2 * rN), h: IN(2 * rN),
      fill: { color: WHITE }, line: { color: INK2, width: LW.secondary } });
  }
  // node glyphs, each about 5.6 x 4 mm: what the quantity at that node looks like in the result figures
  {
    const [x, y] = node.top;             // orders: annual plant orders as bars
    [1.3, 2.3, 1.8, 3.4].forEach((h, i) => box(`a_glyph_orders_bar${i}`, x - 2.65 * g + i * 1.4 * g, y + 1.7 * g - h * g, 1.0 * g, h * g, F.comp.M, { round: false }));
  }
  {
    const [x, y] = node.right;           // experience: cumulative orders as a rising step line
    polyline("a_glyph_experience", [[x - 2.8 * g, y + 1.7 * g], [x - 1.4 * g, y + 1.7 * g], [x - 1.4 * g, y + 0.9 * g], [x - 0.1 * g, y + 0.9 * g], [x - 0.1 * g, y - 0.3 * g],
      [x + 1.3 * g, y - 0.3 * g], [x + 1.3 * g, y - 1.7 * g], [x + 2.8 * g, y - 1.7 * g]], F.comp.D, { lw: LW.secondary });
  }
  {
    const [x, y] = node.bottom;          // cost: component learning (blue, flattens) against system learning (red dashed)
    const curve = (b) => Array.from({ length: 11 }, (_, i) => { const t = i / 10;
      return [x - 2.8 * g + 5.6 * g * t, y - 1.8 * g + 3.6 * g * (1 - Math.pow(1 + 20 * t, -b))]; });
    polyline("a_glyph_cost_system", curve(0.5), F.sys.S, { lw: LW.secondary, dash: "sysDash" });
    polyline("a_glyph_cost_component", curve(0.12), F.comp.M, { lw: LW.secondary });
  }
  {
    const [x, y] = node.left;            // break-even: falling break-even price that stays above the buyers' price band
    box("a_glyph_breakeven_buyers", x - 2.9 * g, y + 0.7 * g, 5.8 * g, 1.2 * g, F.demand.F, { round: false });
    polyline("a_glyph_breakeven_price", Array.from({ length: 9 }, (_, i) => { const t = i / 8;
      return [x - 2.8 * g + 5.6 * g * t, y - 2.0 * g + 1.8 * g * (1 - Math.pow(1 + 12 * t, -0.6))]; }), F.comp.M, { lw: LW.secondary });
  }
  const nodeText = (k, title, sub, x, y, w, align) => runs(`a_node_${k}_text`, [{ t: title, size: HEAD }, { t: sub, color: INK2 }],
    x, y, w, 6.4, { align, ls: 1.02 });
  nodeText("top", "Annual reactor orders", "within site and factory limits", node.top[0] + rN + 1.5, node.top[1] - 6.6, 34, "left");
  nodeText("right", "National experience", "modules and plants ordered", node.right[0] + rN + 1.5, node.right[1] - 3.2, 30, "left");
  nodeText("bottom", "New-plant cost", "item by item", node.bottom[0] - 20, node.bottom[1] + rN + 1.6, 40, "center");
  // "buyers' baseline price" (the defined term); the box extends 6 mm to the left, into empty space
  nodeText("left", "Break-even price", "against buyers' baseline price", node.left[0] - rN - 1.5 - 30, node.left[1] - 8.0, 30, "right");
  text("a_arc_label_1", "more experience", cxr + 17.0, cyr - 21.0, 20, 3);
  text("a_arc_label_2", "factory and site\nwork learns", cxr + 19.5, cyr + 14.0, 20, 6, { ls: 1.0 });
  text("a_arc_label_3", "cheaper\nplants", cxr - 29.5, cyr + 14.8, 10, 6, { ls: 1.0, align: "right" });
  text("a_arc_label_4", "orders that raise\nfleet value", cxr - 40.5, cyr - 20.2, 19.5, 6, { ls: 1.0, align: "right" });
  // text colour rule (design/marks_and_text_spec.md): headings and labels on marks in ink; the lines under a heading
  // (node, card and centre sub-lines) are notes in ink2
  runs("a_centre", [{ t: "Coordinated deployment", size: HEAD },
    { t: "one planner sets all orders", color: INK2 }, { t: "to maximize fleet value", color: INK2 },
    { t: "(early losses, later gains)", color: INK2 }],
    cxr - 15.5, cyr - 6.0, 31, 12.0, { align: "center", ls: 1.05 });
  // dataset cards: thin outline in the family colour, the article's chain of numbers in plain type
  const cx0 = 2, cw = 44, ch = 12.6;
  const cards = [
    { key: "land", fam: F.supply, ic: tb.TbMapPin, title: "Land", lines: [`${fmt0(locations)} candidate locations`,
      `→ ${fmt0(sites)} usable sites`, `→ ${fmt0(positions)} plant positions`], yc: node.top[1] - 3.5 },
    { key: "demand", fam: F.demand, ic: tb.TbServer2, title: "Data center demand", lines: [`${fmt0(records)} source records`,
      `→ ${fmt1(candidate)} GW candidate load`, `→ ${segments} segments`], yc: node.left[1] },
    { key: "learning", fam: F.comp, ic: tb.TbListDetails, title: "Learning dataset", lines: [`${accounts} INL cost accounts`,
      `→ ${items} cost items`, `→ ${learning} items that learn`], yc: node.bottom[1] + 3.2 },
  ];
  for (const c of cards) {
    box(`a_card_${c.key}`, cx0, c.yc - ch / 2, cw, ch, WHITE, { line: NU.rule, lw: LW.guide, r: 0.06 });
    await icon(`a_icon_${c.key}`, c.ic, c.fam.D, cx0 + 1.3, c.yc - 2.4, 4.8);
    runs(`a_card_${c.key}_text`, [{ t: c.title, size: HEAD }, ...c.lines.map((t) => ({ t, color: INK2 }))],
      cx0 + 7.4, c.yc - ch / 2 + 0.9, cw - 7.9, ch - 1.8, { ls: 1.0 });
  }
  const cx1 = cx0 + cw;
  // arrow tip on the disc edge at the card's height
  const edge = (c, n) => node[n][0] - Math.sqrt((rN + 0.3) ** 2 - (c.yc - node[n][1]) ** 2);
  line("a_in_land", cx1, cards[0].yc, edge(cards[0], "top"), cards[0].yc, NU.ink2, { end: "triangle" });
  line("a_in_demand", cx1, cards[1].yc, edge(cards[1], "left"), cards[1].yc, NU.ink2, { end: "triangle" });
  line("a_in_learning", cx1, cards[2].yc, edge(cards[2], "bottom"), cards[2].yc, NU.ink2, { end: "triangle" });
  // levers acting on the break-even comparison
  const pills = [["revenue", "Additional revenue", F.demand], ["carbon", "Carbon price", F.carbon], ["credits", "ITC, PTC, loan guarantee", F.support]];
  const px = 50.0 + LOOP_DX, pw = 26.0, ph = 3.1;
  pills.forEach(([k, s_, fam], i) => {
    const y = cyr + 2.5 + i * (ph + 0.4);
    box(`a_lever_${k}`, px, y, pw, ph, fam.L, { r: 0.5 });
    text(`a_lever_${k}_text`, s_, px, y, pw, ph, { align: "center" });
  });
  const a45 = Math.SQRT1_2 * (rN + 0.3);
  line("a_levers_to_node", px + pw + 0.4, cyr + 5.7, node.left[0] - a45, node.left[1] + a45, INK2, { end: "triangle" });

  // ============================================================================================ panel b
  const by = BY;                         // top of panel b
  head("b", 0, by + 1.0);
  const x0 = 26, x1 = 179.6, y0 = 2028, y1 = 2056;   // the time axis ends at the right edge
  const X = (yr) => x0 + (yr - y0) / (y1 - y0) * (x1 - x0);
  const rows = { buyer: by + 11, reactor: by + 21, factory: by + 32 };
  text("b_row_buyer", "Buyer", 4, rows.buyer - 2, 20, 4);
  text("b_row_reactor", "Reactor", 4, rows.reactor - 2, 20, 4);
  text("b_row_factory", "Factories\nand credit", 4, rows.factory - 3, 20, 6, { ls: 1.0 });
  // phases in the colours of Fig. 4a: first purchase (order to delivery) and renewal 15 years later
  phase("b_phase_first", X(2030), X(2038), by + 4.0, "First purchase", NU.ink2);
  phase("b_phase_renewal", X(2047), X(2053), by + 4.0, "Renewal", NU.ink2);
  const bh = 3.2;
  // buyer: first-purchase window around arrival 2036, other supplier for 15 years, renewal
  box("b_buyer_window", X(2035), rows.buyer - bh / 2, X(2038) - X(2035), bh, F.time.F, { round: false });
  text("b_buyer_window_label", "first-purchase window", X(2035) - 24.5, rows.buyer - 1.5, 23.5, 3, { align: "right" });
  // arrival: a short vertical tick under the window (triangles mean "beyond the axis" in the data figures)
  line("b_buyer_arrival", X(2036.5), rows.buyer + bh / 2, X(2036.5), rows.buyer + bh / 2 + 2.0, INK, { lw: LW.secondary });
  text("b_buyer_arrival_label", "arrives 2036", X(2036.5) + 0.9, rows.buyer + bh / 2, 16, 3);
  box("b_buyer_other", X(2038), rows.buyer - bh / 2 + 0.7, X(2052) - X(2038), bh - 1.4, F.ctx.L, { round: false });
  // a label on the grey bar, so ink like the other labels in panel b
  text("b_buyer_other_label", "otherwise another supplier for 15 years", X(2038.6), rows.buyer - bh / 2 - 3.4, 44, 3);
  box("b_buyer_renewal", X(2052), rows.buyer - bh / 2, X(2053) - X(2052), bh, (F.renewal || F.demand).F, { round: false });
  text("b_buyer_renewal_label", "renews 2052", X(2053) + 1, rows.buyer - 1.5, 16, 3);
  // reactor: an order in 2030-2032 delivers in 2035-2037; the band joins each order year to its delivery year
  // order, band and delivery in the neutral greys (dark, light, mid), not the component-learning purple of the key
  const rh = 2.2, rT = rows.reactor - 5.0, rB = rows.reactor + 1.4;
  const reactorPair = (tag, o0, o1) => {
    poly(`b_reactor_build${tag}`, [[X(o0), rT + rh], [X(o1), rT + rh], [X(o1 + 5), rB], [X(o0 + 5), rB]], F.ctx.L);
    box(`b_reactor_order${tag}`, X(o0), rT, X(o1) - X(o0), rh, F.ctx.D, { round: false });
    box(`b_reactor_delivery${tag}`, X(o0 + 5), rB, X(o1 + 5) - X(o0 + 5), rh, F.ctx.M, { round: false });
  };
  reactorPair("", 2030, 2033);
  reactorPair("2", 2047, 2048);
  text("b_reactor_order_label", "order", X(2030) - 9.0, rT - 0.4, 8.4, 3, { align: "right" });
  text("b_reactor_delivery_label", "delivery", X(2035) - 12.0, rB - 0.4, 11.4, 3, { align: "right" });
  text("b_reactor_build_label", "5 years", X(2034) - 6, (rT + rh + rB) / 2 - 1.4, 12, 2.8, { align: "center" });
  text("b_reactor_order2_label", "or order 2047 for renewal", X(2047) - 27, rT - 0.4, 26, 3, { align: "right" });

  // factories: plants per year (bars) and the reference ITC years
  const fac = csv("Fig4a_procurement_and_factory").filter((r) => +r.year <= 2052);
  const fmax = Math.max(...fac.map((r) => +r.factory_plants));
  for (const r of fac) {
    const hh = 4.6 * (+r.factory_plants) / fmax;
    box(`b_factory_${r.year}`, X(+r.year) + 0.25, rows.factory + 2.2 - hh, X(+r.year + 1) - X(+r.year) - 0.5, hh, F.supply.M, { round: false });
  }
  box("b_itc_30", X(2030), rows.factory + 3.0, X(2034) - X(2030), 1.6, F.support.M, { round: false });
  // credit tiers at the shared opacity by rate (tokens "support_rate_alpha"), as in Figs 4 and 5
  box("b_itc_22", X(2034), rows.factory + 3.0, X(2035) - X(2034), 1.6, F.support.M, { round: false, transp: Math.round((1 - T.support_rate_alpha["0.225"]) * 100) });
  box("b_itc_15", X(2035), rows.factory + 3.0, X(2036) - X(2035), 1.6, F.support.M, { round: false, transp: Math.round((1 - T.support_rate_alpha["0.15"]) * 100) });
  text("b_itc_label", "investment tax credit to 2035", X(2036) + 0.8, rows.factory + 2.3, 40, 3);
  const f2030 = fac.find((r) => r.year === "2030").factory_plants;
  const f2034 = fac.filter((r) => +r.year <= 2034).reduce((s, r) => s + +r.factory_plants, 0);
  text("b_factory_label", `plants factories can make: ${f2030} a year in 2030, ${f2034} in total by 2034`, X(2030), rows.factory - 5.6, 62, 3);
  // time axis
  const ax = rows.factory + 6.5;
  line("b_axis", X(2028), ax, X(2056), ax, INK, { lw: LW.axis });
  for (let yr = 2030; yr <= 2055; yr += 5) {
    line(`b_tick_${yr}`, X(yr), ax, X(yr), ax + 0.7, INK, { lw: LW.tick });
    text(`b_tick_label_${yr}`, String(yr), X(yr) - 5, ax + 0.9, 10, 2.8, { align: "center" });
  }

  // ============================================================================================ colour key
  // one swatch per colour family, in the order the families appear in the paper; every figure uses these meanings
  // label widths are the Arial 6 pt advance widths in mm (measured once), so the row spreads evenly from kx0 to kx1
  const key = ROLE_MODE
    // role-based colour: only the three meanings that stay fixed across the figures are keyed
    ? [["comp", "Component learning", 19.1], ["sys", "System learning", 15.2], ["ctx", "References and context", 22.4]]
    : [["demand", "Demand and buyers", 19.1], ["time", "First-purchase window", 21.2], ["supply", "Sites and factories", 17.4],
       ["comp", "Component learning", 19.1], ["sys", "System learning", 15.2], ["support", "Public support", 13.4],
       ["carbon", "Carbon price", 12.1]];
  const ky = ax + 6.5, sw = 3.2, sg = 1.1;
  const kx0 = 2.0, kx1 = 179.8;          // the key spans the slide, from the cards' left edge to the right edge
  // role-based colour: the three entries sit at the left edge, 8 mm apart, instead of spreading over the width
  const kgap = ROLE_MODE ? 8.0 : (kx1 - kx0 - key.reduce((s, k) => s + sw + sg + k[2], 0)) / (key.length - 1);
  let kx = kx0;
  for (const [fam, name, tw] of key) {
    box(`key_${fam}_swatch`, kx, ky - 0.9, sw, 1.8, (fam === "sys" ? F.sys.S : F[fam].M), { round: false });
    text(`key_${fam}_label`, name, kx + sw + sg, ky - 1.5, tw + 2, 3, { wrap: false });
    kx += sw + sg + tw + kgap;
  }

  fs.mkdirSync(OUT, { recursive: true });
  const out = path.join(OUT, "fig1_framework.pptx");
  await pres.writeFile({ fileName: out });
  console.log("wrote", out);
}

build().catch((e) => { console.error(e); process.exit(1); });
