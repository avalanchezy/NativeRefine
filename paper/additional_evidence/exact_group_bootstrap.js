// Exact paired group bootstrap for the nuScenes intervals.
// Enumerates all G^G ordered resamples of physical groups, so the result does not
// depend on a random seed or on group order. CPU only; reads saved scalars only.
// Estimator: ratio of equal-group means minus one, in percent.
// Interval: inverse-CDF percentile, order statistics ceil(.025 N) and ceil(.975 N).
// Run: node exact_group_bootstrap.js   Output: exact_ci.json (same directory).
const fs = require('fs');
const path = require('path');

const here = __dirname;
const SUPP = path.join(here, '..') + '/';
const P = 'shared_scale_point_relative_error';
const T = 'shared_scale_translation_m';

function exactInterval(a, b) {
  const G = a.length;
  const N = Math.pow(G, G);
  const values = new Float64Array(N);
  const idx = new Array(G).fill(0);
  for (let n = 0; n < N; n++) {
    let x = 0, y = 0;
    for (let k = 0; k < G; k++) { x += a[idx[k]]; y += b[idx[k]]; }
    values[n] = (x / y - 1) * 100;
    for (let k = 0; k < G; k++) { if (++idx[k] < G) break; idx[k] = 0; }
  }
  values.sort();
  const sum = v => v.reduce((t, x) => t + x, 0);
  return {
    point: (sum(a) / sum(b) - 1) * 100,
    lo: values[Math.ceil(0.025 * N) - 1],
    hi: values[Math.ceil(0.975 * N) - 1],
    groups: G,
    resamples: N,
  };
}

function groupMeans(cases, read) {
  const g = new Map();
  for (const c of cases) {
    if (!g.has(c.group)) g.set(c.group, []);
    g.get(c.group).push(read(c));
  }
  return [...g.keys()].sort().map(k => g.get(k).reduce((t, x) => t + x, 0) / g.get(k).length);
}

const ALL = JSON.parse(fs.readFileSync(path.join(here, 'allview_windows.json'), 'utf8'));
const out = {
  schema: 'exact_group_bootstrap_v1',
  method: 'all G^G ordered resamples of physical groups; ratio of equal-group means minus one; inverse-CDF percentile',
  all_view: {},
  reference_view_dev_full_vs_no_nuisance: {},
};

for (const cell of ['map_DEV', 'pi3x_DEV', 'map_CAL', 'pi3x_CAL']) {
  const cases = ALL[cell].map(c => ({ group: c.group_id, r: c.arms }));
  const m = (arm, metric) => groupMeans(cases, c => c.r[arm][metric === P ? 'P' : 'ST']);
  out.all_view[cell] = {
    P_vs_native: exactInterval(m('native_refine', P), m('native', P)),
    ST_vs_native: exactInterval(m('native_refine', T), m('native', T)),
    P_vs_no_nuisance: exactInterval(m('native_refine', P), m('no_nuisance_refit', P)),
    ST_vs_no_nuisance: exactInterval(m('native_refine', T), m('no_nuisance_refit', T)),
  };
}

const K = JSON.parse(fs.readFileSync(SUPP + 'knownk_mechanisms/knownk_results.json', 'utf8'));
for (const cell of ['map_nusc', 'pi3x_nusc']) {
  const w = K.cohorts[cell].paired_vs.no_nuisance_refit[T].windows.map(x => ({ group: x.group_id, f: x.native_refine, r: x.reference }));
  out.reference_view_dev_full_vs_no_nuisance[cell] = exactInterval(groupMeans(w, c => c.f), groupMeans(w, c => c.r));
}

fs.writeFileSync(path.join(here, 'exact_ci.json'), JSON.stringify(out, null, 1));
console.log(JSON.stringify(out, (k, v) => (typeof v === 'number' && !Number.isInteger(v) ? +v.toFixed(3) : v)));
