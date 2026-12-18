// Build a one-page Word brief from a JSON spec.
// Usage: node common/make_brief.js <spec.json>
// Spec: {out, title, subtitle, figure, caption, blocks: [...]}
//   block: {h: "Heading"} | {p: runs} | {bullets: [runs, ...]} | {table: {widths, rows}} | {figure: true}
//   runs: "plain text" or {t: "text", b: true, i: true}
const fs = require("fs");
const path = require("path");
const {Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType,
  ShadingType, BorderStyle, AlignmentType, LevelFormat} = require("docx");

const spec = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const base = path.dirname(path.resolve(process.argv[2]));
const F = "Arial", BLUE = "1F5FA8", SZ = 18;

const runs = (rs, size = SZ) => (Array.isArray(rs) ? rs : [rs]).map(r =>
  typeof r === "string" ? new TextRun({text: r, font: F, size})
    : new TextRun({text: r.t, font: F, size, bold: !!r.b, italics: !!r.i, color: r.c}));
const para = (rs, opt = {}) => new Paragraph({spacing: {after: 50}, ...opt, children: runs(rs, opt.size)});
const head = t => new Paragraph({spacing: {before: 90, after: 30}, keepNext: true,
  children: [new TextRun({text: t, font: F, size: 20, bold: true, color: BLUE})]});
const bd = {style: BorderStyle.SINGLE, size: 4, color: "BFBFBF"};

function table(t) {
  const W = t.widths;
  const cell = (txt, i, hd) => new TableCell({
    width: {size: W[i], type: WidthType.DXA}, margins: {top: 20, bottom: 20, left: 60, right: 60},
    shading: hd ? {type: ShadingType.CLEAR, fill: "E8EEF7", color: "auto"} : undefined,
    children: [new Paragraph({alignment: i ? AlignmentType.CENTER : AlignmentType.LEFT,
      children: [new TextRun({text: txt, font: F, size: 16, bold: !!hd})]})]});
  return new Table({width: {size: W.reduce((a, b) => a + b, 0), type: WidthType.DXA}, columnWidths: W,
    borders: {top: bd, bottom: bd, left: bd, right: bd, insideHorizontal: bd, insideVertical: bd},
    rows: t.rows.map((r, j) => new TableRow({children: r.map((c, i) => cell(c, i, j === 0))}))});
}

const kids = [
  new Paragraph({spacing: {after: 10}, children: [new TextRun({text: spec.title, font: F, size: 27, bold: true})]}),
  para([{t: spec.subtitle, c: "666666"}], {size: 15}),
];
for (const b of spec.blocks) {
  if (b.h) kids.push(head(b.h));
  if (b.p) kids.push(para(b.p));
  if (b.bullets) for (const r of b.bullets)
    kids.push(para(r, {numbering: {reference: "bul", level: 0}, spacing: {after: 15}}));
  if (b.table) { kids.push(table(b.table)); kids.push(new Paragraph({spacing: {after: 30}, children: []})); }
  if (b.figure) {
    const w = spec.fig_w || 650;
    kids.push(new Paragraph({spacing: {before: 50, after: 10}, alignment: AlignmentType.CENTER,
      children: [new ImageRun({type: "png", data: fs.readFileSync(path.join(base, spec.figure)),
        transformation: {width: w, height: Math.round(w * (spec.fig_ratio || 3.4 / 11))}})]}));
    kids.push(para([{t: spec.caption, i: true, c: "666666"}], {size: 14, alignment: AlignmentType.CENTER}));
  }
}
const doc = new Document({
  numbering: {config: [{reference: "bul", levels: [{level: 0, format: LevelFormat.BULLET, text: "•",
    alignment: AlignmentType.LEFT, style: {paragraph: {indent: {left: 280, hanging: 180}}}}]}]},
  sections: [{properties: {page: {margin: {top: 680, bottom: 680, left: 960, right: 960}}}, children: kids}]});
Packer.toBuffer(doc).then(buf => fs.writeFileSync(path.join(base, spec.out), buf));
