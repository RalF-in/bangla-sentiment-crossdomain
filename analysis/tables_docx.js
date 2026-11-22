// Phase 2: render out/tables.json + out/figures/*.png into one Word file with template-style captions.
// Usage: node tables_docx.js <out_dir>
const fs = require("fs");
const path = require("path");
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, ShadingType,
        AlignmentType, BorderStyle, ImageRun, HeadingLevel, PageBreak } = require("docx");

const OUT = process.argv[2];
const tables = JSON.parse(fs.readFileSync(path.join(OUT, "tables.json"), "utf8"));
const FONT = "Times New Roman", W = 9026; // A4, 1-inch margins
const border = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
const borders = { top: border, bottom: border, left: border, right: border };

const caption = (text) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 240, after: 120 }, keepNext: true,
  children: [new TextRun({ text, font: FONT, size: 22, bold: true })] });
const note = (text) => new Paragraph({ spacing: { before: 80, after: 240 },
  children: [new TextRun({ text: "Note: ", font: FONT, size: 18, italics: true, bold: true }), new TextRun({ text, font: FONT, size: 18, italics: true })] });

function cell(text, width, { header = false, bold = false, left = false } = {}) {
  return new TableCell({ borders, width: { size: width, type: WidthType.DXA },
    shading: header ? { fill: "E7E6E6", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 50, bottom: 50, left: 80, right: 80 },
    children: [new Paragraph({ alignment: left ? AlignmentType.LEFT : AlignmentType.CENTER,
      children: [new TextRun({ text, font: FONT, size: 18, bold: header || bold })] })] });
}

function table(t) {
  const n = t.header.length;
  let widths = t.widths || Array(n).fill(Math.floor(W / n));
  const tot = widths.reduce((a, b) => a + b, 0);
  widths[widths.length - 1] += W - tot;
  const isBold = (r, c) => t.bold.some(([rr, cc]) => rr === r && cc === c);
  const rows = [new TableRow({ tableHeader: true, children: t.header.map((h, i) => cell(h, widths[i], { header: true })) })];
  t.rows.forEach((r, ri) => rows.push(new TableRow({ cantSplit: true,
    children: r.map((v, ci) => cell(v, widths[ci], { bold: isBold(ri, ci), left: ci === 0 && t.num === "3.3" })) })));
  return [caption(`Table ${t.num}: ${t.title}`), new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: widths, rows }), note(t.notes)];
}

const FIGS = [
  ["fig0_class_distribution", "3.2", "Class distribution of the final dataset per domain"],
  ["fig1_heatmaps_macro_f1", "4.1", "3×3 Macro-F1 matrices (training domain × test domain) for each model and the TF-IDF + LR baseline"],
  ["fig2_in_vs_cross_domain", "4.2", "In-domain vs cross-domain Macro-F1 per model, with the average drop under domain shift"],
  ["fig3_domain_drop_by_shift", "4.3", "Macro-F1 drop for each of the six domain shifts; negative values indicate a higher score on the unseen domain"],
  ["fig4_efficiency_tradeoff", "4.4", "Efficiency–performance trade-off: cross-domain Macro-F1 vs training time, peak GPU memory and inference latency"],
  ["fig5_per_class_f1", "4.5", "Per-class F1 (Negative, Neutral, Positive), averaged over all nine train–test cells"],
];
function figure([file, num, title]) {
  const png = fs.readFileSync(path.join(OUT, "figures", file + ".png"));
  const w = png.readUInt32BE(16), h = png.readUInt32BE(20);
  const wpx = 600, hpx = Math.round(wpx * h / w); // ~6.25 in wide
  return [new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true,
            children: [new ImageRun({ type: "png", data: png, transformation: { width: wpx, height: hpx },
              altText: { title: `Figure ${num}`, description: title, name: file } })] }),
          caption(`Figure ${num}: ${title}`)];
}

const h1 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(text)] });
const p = (text) => new Paragraph({ spacing: { after: 120 }, children: [new TextRun({ text, font: FONT, size: 22 })] });

const ch3 = tables.filter(t => t.num.startsWith("3")), ch4 = tables.filter(t => t.num.startsWith("4"));
const children = [
  h1("FYDP report: figures and tables (Phase 2)"),
  p("Generated from the 39 run files of Kaggle version all-v1 (36 transformer runs + 3 TF-IDF + LR runs; Tesla T4; data fingerprint 51198b5c9318807a81aec9a65e81de23). Copy each item into the matching chapter of the report. Figure 3.1 is reserved for the methodology diagram."),
  h1("Chapter 3 items"), ...ch3.flatMap(table), ...figure(FIGS[0]),
  new Paragraph({ children: [new PageBreak()] }),
  h1("Chapter 4 tables"), ...ch4.flatMap(table),
  new Paragraph({ children: [new PageBreak()] }),
  h1("Chapter 4 figures"), ...FIGS.slice(1).flatMap(figure),
];
const doc = new Document({
  styles: { default: { document: { run: { font: FONT, size: 22 } },
    heading1: { run: { font: FONT, size: 28, bold: true }, paragraph: { spacing: { before: 240, after: 120 }, keepNext: true } } } },
  sections: [{ properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } }, children }],
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync(path.join(OUT, "FYDP_Phase2_Figures_and_Tables.docx"), b); console.log("ok"); });
