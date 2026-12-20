// Rebuilds the Appendix N tables (Tables 32-35) from appendix_n_evidence.json and checks the counts quoted in the text.
// Run: node build_matched_tables.js [outDir]    (default outDir: generated_tables)
const fs = require('fs');
const path = require('path');
const ev = JSON.parse(fs.readFileSync(path.join(__dirname, 'appendix_n_evidence.json'), 'utf8'));
const OUT = process.argv[2] || path.join(__dirname, 'generated_tables');
const M4 = ['P', 'ST_m', 'R_deg', 'SA_T_m'];
const rel = (a, b) => (a / b - 1) * 100;
const sgn = (x, d = 1) => (x < 0 ? '$-$' : '+') + Math.abs(x).toFixed(d);
const med = a => { const s = [...a].sort((x, y) => x - y); return s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2; };
const eq = (a, b, m) => { if (a !== b) throw new Error(`assert ${m}: got ${a}, expected ${b}`); };
const head = (size = '8}{9.4', sep = '3pt') => `\\begingroup\n\\fontsize{${size}}\\selectfont\n\\setlength{\\tabcolsep}{${sep}}`;
const save = (n, t) => fs.writeFileSync(path.join(OUT, n + '.tex'), '% Generated from saved scalar results.\n' + t + '\n');
fs.mkdirSync(OUT, { recursive: true });

// ---- releases (Table 32)
const ver = Object.fromEntries(ev.source_versions.map(s => [s.name, s]));
const short = n => { const s = ver[n]; return `\\texttt{${s.repository.replace('https://github.com/', '').replace(/_/g, '\\_')}}\\,@\\,\\texttt{${s.commit.slice(0, 7)}}`; };
const REL = [
  ['Refine the native prediction; compared with Known-K NativeRefine', [
    ['MegaSaM depth stage (CVD)', short('MegaSaM'), 'native depth, cameras, K'],
    ['pyARBA', short('pyARBA'), 'native init., K, same RoMa matches'],
    ['EPO + Any2Full', short('EPO'), 'native init., K (focal optimized)'],
    ['', short('Any2Full'), ''],
  ]],
  ['Reconstruct from RGB; compared with RGB-only VGGT and DA3 + NativeRefine', [
    ['CUT3R', short('CUT3R'), 'RGB'],
    ['MonST3R', short('MonST3R'), 'RGB'],
    ['Test3R', short('Test3R'), 'RGB'],
    ['MegaSaM (full)', short('MegaSaM'), 'RGB'],
    ['GGPT', short('GGPT'), 'RGB'],
    ['FreeGeometry', short('FreeGeometry'), 'RGB'],
    ['RobustCVD', short('RobustCVD'), 'RGB'],
    ['MASt3R-SLAM', short('MASt3R-SLAM'), 'RGB (uncalibrated)'],
  ]],
  ['Reconstruct from RGB with known intrinsics; compared with Known-K NativeRefine', [
    ['DROID-SLAM', short('DROID-SLAM'), 'RGB, K'],
  ]],
];
save('matched_release', `\\begin{table}[!htb]
\\centering
\\caption{Additional baselines and their inputs. Every method receives only the original target views of each window: three frames in the 567 TartanAir and TUM RGB-D windows and six camera views in the 33 nuScenes windows. CUT3R, Test3R and GGPT run on all 600 windows, the other methods on the 567 temporal windows. Group headings give the NativeRefine rows each method is compared with.}
\\label{tab:matched-release}
${head('7.6}{9', '3pt')}
\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}lll@{}}
\\toprule
Method & Official release & Inputs \\\\
${REL.map(([g, rows]) => `\\midrule\n\\multicolumn{3}{@{}l}{\\emph{${g}}} \\\\\n` + rows.map(r => r.join(' & ') + ' \\\\').join('\n')).join('\n')}
\\bottomrule
\\end{tabular*}
\\endgroup
\\end{table}`);

// ---- same initialization (Table 33)
const CELL = { 'map-dev': 'MA TartanAir DEV', 'map-cal': 'MA TartanAir CAL', 'map-test-new': 'MA TUM', 'pi3x-dev': 'Pi3X TartanAir DEV', 'pi3x-cal': 'Pi3X TartanAir CAL', 'pi3x-test-new': 'Pi3X TUM' };
const rowsSame = [], cnt = { cvd: [0, 0], pya: [0, 0, 0, 0], epo: [0, 0, 0, 0] };
for (const c of ev.same_init.cells) {
  const panel = id => c.panels.find(p => p.panel_id === id);
  const pick = (p, id) => p.rows.find(r => r.row_id === id).metrics;
  const cvd = panel('cvd'), pya = panel('pyarba'), epo = panel('epo');
  const v = [];
  const nrC = pick(cvd, 'nr'), b1 = pick(cvd, 'megasam-cvd');
  for (const [i, m] of ['P', 'ST_m'].entries()) { const d = rel(nrC[m], b1[m]); v.push(d); if (d < 0) cnt.cvd[i]++; }
  const nrP = pick(pya, 'nr'), b2 = pick(pya, 'pyarba');
  for (const [i, m] of M4.entries()) { const d = rel(nrP[m], b2[m]); v.push(d); if (d < 0) cnt.pya[i]++; }
  const nrE = pick(epo, 'nr'), b3 = pick(epo, 'epo-any2full');
  for (const [i, m] of M4.entries()) { const d = rel(nrE[m], b3[m]); v.push(d); if (d < 0) cnt.epo[i]++; }
  rowsSame.push(`${CELL[c.cell_id]} & ${c.paired_scored}/${c.windows} & ${v.map(x => sgn(x)).join(' & ')} \\\\`);
}
eq(cnt.cvd.join(','), '6,6', 'CVD counts'); eq(cnt.pya.join(','), '6,5,1,1', 'pyARBA counts'); eq(cnt.epo.join(','), '6,6,6,6', 'EPO counts');
save('matched_same_init', `\\begin{table}[!htb]
\\centering
\\caption{Baselines started from the same native prediction, intrinsics and windows as Known-K NativeRefine. Entries are NativeRefine's relative change in \\% against each method; negative values favor NativeRefine. The MegaSaM depth stage keeps the native cameras, so only P and ST differ. MA: MapAnything.}
\\label{tab:matched-same-init}
${head('7.6}{9', '2.4pt')}
\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}lrrrrrrrrrrr@{}}
\\toprule
 & & \\multicolumn{2}{c}{vs MegaSaM depth} & \\multicolumn{4}{c}{vs pyARBA} & \\multicolumn{4}{c}{vs EPO + Any2Full} \\\\
\\cmidrule(lr){3-4}\\cmidrule(lr){5-8}\\cmidrule(lr){9-12}
Cell & Windows & P & ST & P & ST & R & SA-T & P & ST & R & SA-T \\\\
\\midrule
${rowsSame.join('\n')}
\\midrule
Better & & ${cnt.cvd.map(x => x + '/6').join(' & ')} & ${cnt.pya.map(x => x + '/6').join(' & ')} & ${cnt.epo.map(x => x + '/6').join(' & ')} \\\\
\\bottomrule
\\end{tabular*}
\\endgroup
\\end{table}`);

// ---- independent RGB systems (Tables 34-35)
const T = id => ev.systems.tables.find(t => t.id === id);
const SYS = [['cut3r', 'CUT3R', 600], ['monst3r', 'MonST3R', 567], ['test3r', 'Test3R', 600], ['megasam_full', 'MegaSaM (full)', 567], ['ggpt', 'GGPT', 600], ['freegeometry', 'FreeGeometry', 567], ['robustcvd', 'RobustCVD', 567], ['mast3r_slam', 'MASt3R-SLAM', 567]];
const EXPECT = {
  cut3r: ['1/5 2/5 3/5 3/5', '5/5 5/5 5/5 5/5'], monst3r: ['4/5 1/5 3/5 2/5', '5/5 5/5 5/5 5/5'], test3r: ['3/5 4/5 5/5 5/5', '5/5 5/5 5/5 5/5'],
  megasam_full: ['5/5 5/5 5/5 5/5', '5/5 5/5 5/5 5/5'], ggpt: ['3/7 4/7 2/7 2/7', '6/7 6/7 3/7 6/7'], freegeometry: ['0/5 1/5 0/5 2/5', '5/5 4/5 4/5 5/5'],
  robustcvd: ['5/5 4/5 5/5 5/5', '5/5 5/5 5/5 5/5'], mast3r_slam: ['1/3 3/3 2/3 3/3', '3/3 3/3 3/3 3/3'],
};
const versus = t => {
  const r = { v: {}, d: {} };
  for (const c of t.cells) {
    if (!c.n) continue;
    const b = c.rows[0], v = c.rows.find(x => x.label === 'VGGT + NativeRefine'), d = c.rows.find(x => x.label === 'DA3 + NativeRefine');
    for (const m of M4) { (r.v[m] = r.v[m] || []).push(rel(v.metrics[m], b.metrics[m])); (r.d[m] = r.d[m] || []).push(rel(d.metrics[m], b.metrics[m])); }
  }
  return r;
};
const k = x => M4.map(m => `${x[m].filter(z => z < 0).length}/${x[m].length}`);
const countRows = [], medRows = [];
for (const [id, label, attempted] of SYS) {
  const t = T(id);
  const n = t.cells.reduce((s, c) => s + c.n, 0);
  const r = versus(t);
  eq(k(r.v).join(' '), EXPECT[id][0], id + ' VGGT'); eq(k(r.d).join(' '), EXPECT[id][1], id + ' DA3');
  countRows.push(`${label} & ${n}/${attempted} & ${k(r.v).join(' & ')} & ${k(r.d).join(' & ')} \\\\`);
  medRows.push(`${label} & ${M4.map(m => sgn(med(r.v[m]))).join(' & ')} & ${M4.map(m => sgn(med(r.d[m]))).join(' & ')} \\\\`);
}
eq(ev.droid.attempted, 567, 'DROID attempts'); eq(ev.droid.outputs, 0, 'DROID outputs');
countRows.push(`DROID-SLAM & 0/567 & \\multicolumn{8}{c}{does not initialize from three frames} \\\\`);
save('matched_systems', `\\begin{table}[!htb]
\\centering
\\caption{Baselines that reconstruct from RGB alone, against the RGB-only VGGT and DA3 rows of NativeRefine. Coverage is the number of windows with a complete scored output. Entries count the cells where NativeRefine is better; cells split TartanAir and TUM into five temporal groups, with the two nuScenes splits added for GGPT. Means use each method's covered windows for both rows, with equal physical-group weights.}
\\label{tab:matched-systems}
${head('7.8}{9.2', '3pt')}
\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}lrrrrrrrrr@{}}
\\toprule
 & & \\multicolumn{4}{c}{vs VGGT + NativeRefine} & \\multicolumn{4}{c}{vs DA3 + NativeRefine} \\\\
\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}
Method & Coverage & P & ST & R & SA-T & P & ST & R & SA-T \\\\
\\midrule
${countRows.join('\n')}
\\bottomrule
\\end{tabular*}
\\endgroup
\\end{table}`);
save('matched_systems_median', `\\begin{table}[!htb]
\\centering
\\caption{Median over cells of NativeRefine's relative change in \\% against each RGB-only baseline, on the same covered windows as Table~\\ref{tab:matched-systems}. Negative values favor NativeRefine.}
\\label{tab:matched-systems-median}
${head('7.8}{9.2', '3pt')}
\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}lrrrrrrrr@{}}
\\toprule
 & \\multicolumn{4}{c}{vs VGGT + NativeRefine} & \\multicolumn{4}{c}{vs DA3 + NativeRefine} \\\\
\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}
Method & P & ST & R & SA-T & P & ST & R & SA-T \\\\
\\midrule
${medRows.join('\n')}
\\bottomrule
\\end{tabular*}
\\endgroup
\\end{table}`);

// ---- counts quoted in the Appendix N text
// CUT3R with its optional global alignment loses more cells to NativeRefine than its online output.
const ga = versus(T('cut3r_global_alignment'));
eq(k(ga.v).join(' '), '2/5 5/5 5/5 4/5', 'CUT3R global alignment VGGT');
// Coverage quoted in the text and in Table 34.
const cov = id => T(id).cells.reduce((s, c) => s + c.n, 0);
eq([cov('ggpt'), cov('mast3r_slam'), cov('freegeometry'), cov('robustcvd'), cov('monst3r'), cov('cut3r')].join(','), '413,157,546,535,566,559', 'coverage');
// EPO with Any2Full against the native prediction it starts from: cells where it lowers the rotation error.
const epoR = ev.same_init.cells.filter(c => { const p = c.panels.find(q => q.panel_id === 'epo'); const g = id => p.rows.find(r => r.row_id === id).metrics.R_deg; return g('epo-any2full') < g('native'); }).length;
eq(epoR, 2, 'EPO lowers native rotation');
console.log('tables written:', fs.readdirSync(OUT).filter(f => f.startsWith('matched_')).join(', '), '| all assertions passed');
