// Rebuilds the Appendix O table (Table 36) from sensitivity_windows.json and checks the numbers quoted in the text
// against sensitivity_windows.json, bound_usage.json and nondev_replay_windows.json.
// Run: node build_sensitivity_table.js [outDir]    (default outDir: generated_tables)
const fs = require('fs');
const path = require('path');
const load = n => JSON.parse(fs.readFileSync(path.join(__dirname, n), 'utf8'));
const ev = load('sensitivity_windows.json');
const usage = load('bound_usage.json').states;
const replay = load('nondev_replay_windows.json');
const OUT = process.argv[2] || path.join(__dirname, 'generated_tables');
const mean = a => a.reduce((s, x) => s + x, 0) / a.length;
const med = a => { const s = [...a].sort((x, y) => x - y); return s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2; };
const sgn = x => (x < 0 ? '$-$' : '+') + Math.abs(x).toFixed(2);
const ok = (c, m) => { if (!c) throw new Error('assert ' + m); };

// ---- cell means: windows within a recording, then the two recordings
const MODELS = [['map', 'MA'], ['pi3x', 'Pi3X']];
const cellMean = (model, pick) => mean(['tum_far', 'tum_teddy'].map(r => mean(ev.cells[`${model}_${r}`].map(pick))));
const vsNative = (model, setting, m) => (cellMean(model, w => w.settings[setting][m]) / cellMean(model, w => w.native[m]) - 1) * 100;
const vsFrozen = (model, setting, m) => (cellMean(model, w => w.settings[setting][m]) / cellMean(model, w => w.settings.frozen[m]) - 1) * 100;

// ---- table
const S = ev.settings;
const cam = s => `${S[s].rotation_bound_rad}/${S[s].translation_bound_fraction}`;
const sched = s => `${S[s].joint_steps}+${S[s].refit_steps}`;
const GROUPS = [
  ['Depth bound', s => `${S[s].depth_bound}`, 'depth'],
  ['Ray bound', s => `${S[s].ray_bound}`, 'ray'],
  ['Camera bounds', cam, 'camera'],
  ['Regularization weight', s => `${S[s].regularization_weight}`, 'regularization'],
  ['Schedule', sched, 'schedule'],
];
const cells = s => MODELS.map(([m]) => `${sgn(vsNative(m, s, 'P'))} & ${sgn(vsNative(m, s, 'ST'))}`).join(' & ');
const rows = [`Frozen configuration & & ${cells('frozen')} \\\\`, '\\midrule'];
for (const [label, value, key] of GROUPS) {
  rows.push(`${label} (${value('frozen')}) & ${value(key + '_half')} & ${cells(key + '_half')} \\\\`);
  rows.push(` & ${value(key + '_double')} & ${cells(key + '_double')} \\\\`);
}
fs.mkdirSync(OUT, { recursive: true });
fs.writeFileSync(path.join(OUT, 'sensitivity.tex'), `% Generated from saved scalar results.
\\begin{table}[!htb]
\\centering
\\caption{One-at-a-time perturbation of the fixed constants on TUM fresh (92 windows per backbone). Entries are the relative change in \\% against native; negative values are improvements. The first row is the frozen configuration and reproduces the TUM fresh rows of Table~\\ref{tab:mechanism-complete}. Camera bounds are the rotation bound in radians and the translation bound as a fraction of the median native depth. MA: MapAnything.}
\\label{tab:sensitivity}
\\begingroup
\\fontsize{8}{9.2}\\selectfont
\\setlength{\\tabcolsep}{3pt}
\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}llrrrr@{}}
\\toprule
Constant & Value & MA P & MA ST & Pi3X P & Pi3X ST \\\\
\\midrule
${rows.join('\n')}
\\bottomrule
\\end{tabular*}
\\endgroup
\\end{table}
`);

// ---- numbers quoted in the Appendix O text
const perturbed = Object.keys(S).filter(s => s !== 'frozen');
const models = MODELS.map(([m]) => m);
// 184 windows, and the frozen configuration reproduces the non-DEV replay of each window.
let windows = 0;
for (const [cell, list] of Object.entries(ev.cells)) {
  const saved = Object.fromEntries(replay[cell].map(w => [w.case_id, w.arms]));
  for (const w of list) {
    windows += 1;
    for (const m of ['P', 'ST', 'R', 'SA']) {
      ok(Math.abs(w.settings.frozen[m] - saved[w.case_id].native_refine[m]) <= 1e-6 + 1e-5 * Math.abs(saved[w.case_id].native_refine[m]), `replay ${cell} ${w.case_id} ${m}`);
      ok(Math.abs(w.native[m] - saved[w.case_id].native[m]) <= 1e-6 + 1e-5 * Math.abs(saved[w.case_id].native[m]), `native ${cell} ${w.case_id} ${m}`);
    }
  }
}
ok(windows === 184, '184 windows');
// P and ST improve over native in all 20 perturbed runs; P stays within 0.7% of the frozen configuration.
ok(perturbed.length * models.length === 20, '20 perturbed runs');
for (const m of models) for (const s of perturbed) {
  ok(vsNative(m, s, 'P') < 0 && vsNative(m, s, 'ST') < 0, `improves over native ${m} ${s}`);
  ok(Math.abs(vsFrozen(m, s, 'P')) < 0.7, `P within 0.7% ${m} ${s}`);
}
const span = (keys, f) => models.flatMap(m => keys.map(s => f(m, s)));
// Depth bound and regularization weight: ST within 0.25%; ray bound: within 3%.
ok(Math.max(...span(['depth_half', 'depth_double', 'regularization_half', 'regularization_double'], (m, s) => Math.abs(vsFrozen(m, s, 'ST')))) <= 0.25, 'depth and regularization');
ok(Math.max(...span(['ray_half', 'ray_double'], (m, s) => Math.abs(vsFrozen(m, s, 'ST')))) < 3, 'ray bound');
// Camera bounds or schedule halved: ST 12% to 23% below native; doubled: a further 4.5% to 8.2% below the frozen configuration.
const halved = span(['camera_half', 'schedule_half'], (m, s) => -vsNative(m, s, 'ST'));
const doubled = span(['camera_double', 'schedule_double'], (m, s) => -vsFrozen(m, s, 'ST'));
ok(Math.round(Math.min(...halved)) === 12 && Math.round(Math.max(...halved)) === 23, 'halved range');
ok(Math.min(...doubled).toFixed(1) === '4.5' && Math.max(...doubled).toFixed(1) === '8.2', 'doubled range');
// Bound usage over the 1200 Known-K replays.
ok(usage.length === 1200 && usage.filter(u => u.split === 'DEV').length === 548, '1200 states');
ok(Math.round(100 * med(usage.map(u => u.depth_bound_usage))) === 6, 'median depth usage');
ok(usage.filter(u => u.depth_saturated_fraction === 0).length === 1195, 'depth coefficients');
ok(med(usage.map(u => u.ray_adjustment_rms)).toFixed(3) === '0.085', 'ray RMS');
ok((100 * mean(usage.map(u => u.ray_at_bound_fraction))).toFixed(1) === '0.3', 'rays at bound');
console.log('table written: sensitivity.tex | all assertions passed');
