// Rebuilds the revision tables from the scalars in this folder and the rest of the supplement.
// Run from anywhere: node build_tables.js   Output: generated_tables/
const fs = require('fs');
const path = require('path');
const EX = __dirname + '/';
const S = path.join(__dirname, '..') + '/';
const OUT = EX + 'generated_tables/';
const J = p => JSON.parse(fs.readFileSync(p, 'utf8'));
const s = J(EX + 'nondev_replay_summary.json'), X = J(EX + 'official_comparison.json'), CI = J(EX + 'exact_ci.json'), T = J(EX + 'external_tables.json'), WIN = J(EX + 'nondev_replay_windows.json');
const F = J(S + 'evidence/FINAL_AGGREGATE.json'), D = J(S + 'evidence/DEV_CONTROLS_AGGREGATE.json');
const K = J(S + 'knownk_mechanisms/knownk_results.json'), E = J(S + 'rgb_only_extension/evidence.json'), SO = J(S + 'evidence/DEV_SO3_DIAGNOSTIC.json');
const pk = 'shared_scale_point_relative_error', tk = 'shared_scale_translation_m', R3 = 'pose_rotation_so3_projected_deg', TA = 'pose_scale_aligned_translation_m';
const rel = (a, b) => (a / b - 1) * 100;
const sgn = (x, d = 2) => (x < 0 ? '$-$' : '+') + Math.abs(x).toFixed(d);
const eq = (a, b, msg) => { if (a !== b) throw new Error(`assert ${msg}: got ${a}, expected ${b}`); };
const near = (a, b, tol, msg) => { if (Math.abs(a - b) > tol) throw new Error(`assert ${msg}: got ${a}, expected ${b}`); };
const save = (name, tex) => fs.writeFileSync(OUT + name + '.tex', '% Generated from saved scalar results.\n' + tex + '\n');
fs.mkdirSync(OUT, { recursive: true });

const head = (size = '8}{9.2', sep = '3pt') => `\\begingroup\n\\fontsize{${size}}\\selectfont\n\\setlength{\\tabcolsep}{${sep}}`;
const FULLNAME = { MA: 'MapAnything', Pi3X: 'Pi3X' };
const DEV = [['nuScenes DEV', 'MA', 'map_nusc'], ['nuScenes DEV', 'Pi3X', 'pi3x_nusc'], ['TartanAir DEV', 'MA', 'map_tart'], ['TartanAir DEV', 'Pi3X', 'pi3x_tart']];
const ND = [['nuScenes CAL', 'MA', 'map_nusc'], ['nuScenes CAL', 'Pi3X', 'pi3x_nusc'], ['TartanAir CAL', 'MA', 'map_tart'], ['TartanAir CAL', 'Pi3X', 'pi3x_tart'], ['TUM observed', 'MA', 'map_tum_observed'], ['TUM observed', 'Pi3X', 'pi3x_tum_observed'], ['TUM fresh', 'MA', 'map_tum_fresh'], ['TUM fresh', 'Pi3X', 'pi3x_tum_fresh']];
const devArm = (k, a) => { const q = K.cohorts[k].equal_group[a]; return { P: q[pk], ST: q[tk], R: q.rotation_deg, SA: q.sa_translation_m, Abs: q.depth_absrel }; };
const ndArm = (k, a) => { const q = s.paper_cells[k].equal_group[a]; return { P: q.P, ST: q.ST_m, R: q.R_SO3_deg, SA: q.SA_T_m, Abs: q.depth_absrel }; };

// ---- completeness of the replay
eq(s.status, 'ALL_8_PAPER_CELLS_COMPLETE', 'replay status'); eq(s.completed_backbone_windows, 652, 'replay windows');
for (const c of Object.values(s.cohorts)) for (const v of Object.values(c.results.diagnostics)) eq(v.score_failure_windows + v.prediction_noncomplete_windows, 0, "replay failures");

// ---- Table: complete mechanism controls (main text)
const relRow = (get, k) => { const f = get(k, 'native_refine'), n = get(k, 'native'), z = get(k, 'no_nuisance_refit'), d = get(k, 'emit_nuisance'), c = get(k, 'centered_joint'); return [rel(f.P, n.P), rel(f.ST, n.ST), rel(f.P, z.P), rel(f.ST, z.ST), rel(f.R, z.R), rel(f.SA, z.SA), rel(f.P, d.P), rel(f.ST, d.ST), rel(f.P, c.P), rel(f.ST, c.ST)]; };
const devRows = DEV.map(([c, m, k]) => [c, m, relRow(devArm, k)]), ndRows = ND.map(([c, m, k]) => [c, m, relRow(ndArm, k)]);
const improved = rows => rows[0][2].map((_, i) => rows.filter(r => r[2][i] < 0).length);
const iDev = improved(devRows), iNd = improved(ndRows);
['4,4,3,1,3,2,3,2,4,2', '7,7,4,2,4,5,7,4,8,5'].forEach((t, i) => eq([iDev, iNd][i].join(','), t, 'mechanism counts'));
const bothOf = (get, list, a, b) => list.filter(([, , k]) => get(k, a).P < get(k, b).P && get(k, a).ST < get(k, b).ST).length;
eq(bothOf(devArm, DEV, 'native_refine', 'native'), 4, 'both vs native DEV'); eq(bothOf(ndArm, ND, 'native_refine', 'native'), 6, 'both vs native nonDEV');
eq(bothOf(devArm, DEV, 'native_refine', 'no_nuisance_refit'), 1, 'both vs noN DEV'); eq(bothOf(ndArm, ND, 'native_refine', 'no_nuisance_refit'), 2, 'both vs noN nonDEV');
eq(bothOf(devArm, DEV, 'no_nuisance_refit', 'native'), 4, 'noN both DEV'); eq(bothOf(ndArm, ND, 'no_nuisance_refit', 'native'), 7, 'noN both nonDEV');
const body = rows => rows.map(([c, m, v]) => `${c} & ${m} & ${v.map(x => sgn(x)).join(' & ')} \\\\`).join('\n');
save('mechanism_complete', `\\begin{table}[t]
\\centering
\\caption{Complete Known-K mechanism controls. Entries are NativeRefine's relative change in \\% against each control; negative values favor NativeRefine. DEV rows come from the 548-replay study (Table~\\ref{tab:knownk-mechanisms}) and non-DEV rows from the 652-replay study (Table~\\ref{tab:nondev-mechanisms}). Direct emission and centered joint share NativeRefine's cameras, so only P and ST differ. MA: MapAnything.}
\\label{tab:mechanism-complete}
${head()}
\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}llrrrrrrrrrr@{}}
\\toprule
 & & \\multicolumn{2}{c}{vs native} & \\multicolumn{4}{c}{vs no-nuisance+refit} & \\multicolumn{2}{c}{vs direct emission} & \\multicolumn{2}{c}{vs centered joint} \\\\
\\cmidrule(lr){3-4}\\cmidrule(lr){5-8}\\cmidrule(lr){9-10}\\cmidrule(lr){11-12}
Cohort & Model & P & ST & P & ST & R & SA-T & P & ST & P & ST \\\\
\\midrule
${body(devRows)}
\\midrule
${body(ndRows)}
\\midrule
\\multicolumn{2}{l}{Improved, DEV} & ${iDev.map(x => x + '/4').join(' & ')} \\\\
\\multicolumn{2}{l}{Improved, non-DEV} & ${iNd.map(x => x + '/8').join(' & ')} \\\\
\\bottomrule
\\end{tabular*}
\\endgroup
\\end{table}`);

// ---- Table: non-DEV absolute values
const ARMS = [['native', 'Native'], ['centered_joint', 'Centered joint'], ['no_nuisance_joint', 'No-nuisance joint'], ['no_nuisance_refit', 'No-nuisance + refit'], ['emit_nuisance', 'Direct emission'], ['native_refine', 'NativeRefine']];
const block = ([c, m, k]) => { const cols = ['P', 'ST', 'R', 'SA', 'Abs'], best = {}; for (const q of cols) best[q] = Math.min(...ARMS.map(([a]) => ndArm(k, a)[q])); const cell = s.paper_cells[k]; const lines = ARMS.map(([a, l]) => { const v = ndArm(k, a); return [l, ...cols.map(q => { const t = v[q].toFixed(4); return v[q] - best[q] < 1e-12 ? `\\textbf{${t}}` : t; })].join(' & ') + ' \\\\'; }); return `\\multicolumn{6}{l}{\\textbf{${FULLNAME[m]} / ${c}} ($n=${cell.windows}$, ${cell.groups} groups)} \\\\\n${lines.join('\n')}`; };
save('nondev_mechanisms', `\\begin{table}[p]
\\centering
\\caption{Non-DEV Known-K controls: equal-group means per block, with the same conventions as Table~\\ref{tab:knownk-mechanisms}. Rotation uses the $\\mathrm{SO}(3)$ diagnostic. Bold marks blockwise best values. Fresh TUM uses regenerated native predictions (Appendix~\\ref{app:nondev-mechanisms}).}
\\label{tab:nondev-mechanisms}
${head('7.6}{8.7')}
\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}lrrrrr@{}}
\\toprule
Method & P$\\downarrow$ & Shared T (m)$\\downarrow$ & R (deg)$\\downarrow$ & SA-T (m)$\\downarrow$ & AbsRel$\\downarrow$ \\\\
\\midrule
${ND.map(block).join('\n\\midrule\n')}
\\bottomrule
\\end{tabular*}
\\endgroup
\\end{table}`);

// ---- Table: tails
const devTail = (k, metric) => { const w = a => K.cohorts[k].paired_vs[a][metric].windows; const n = new Map(w('native').map(x => [x.case_id, x.reference])); const count = (list, key) => list.filter(x => n.get(x.case_id) > 0 && x[key] > 1.05 * n.get(x.case_id)).length; return { full: count(w('native'), 'native_refine'), noN: count(w('no_nuisance_refit'), 'reference'), direct: count(w('emit_nuisance'), 'reference'), n: n.size }; };
const ndTail = (k, metric) => { const names = k.endsWith('_fresh') ? [k.replace('_fresh', '_far'), k.replace('_fresh', '_teddy')] : [k]; const t = { full: 0, noN: 0, direct: 0, n: 0 }; for (const c of names) { const r = s.cohorts[c].results, q = r.tails_vs_native; t.full += q.native_refine[metric].worse_over_5_percent; t.noN += q.no_nuisance_refit[metric].worse_over_5_percent; t.direct += q.emit_nuisance[metric].worse_over_5_percent; t.n += r.windows; } return t; };
const tailRows = [...DEV.map(([c, m, k]) => [c, m, devTail(k, pk), devTail(k, tk)]), ...ND.map(([c, m, k]) => [c, m, ndTail(k, 'P'), ndTail(k, 'ST_m')])];
const nd = tailRows.slice(4), sum = (i, f) => nd.reduce((t, r) => t + r[i][f], 0);
eq([sum(2, 'direct'), sum(2, 'full'), sum(2, 'noN')].join(','), '472,38,15', 'P tails'); eq([sum(3, 'direct'), sum(3, 'full'), sum(3, 'noN')].join(','), '158,141,140', 'ST tails'); eq(sum(2, 'n'), 652, 'tail windows');
eq(tailRows.slice(0, 4).map(r => r[2].direct).join(','), '6,11,14,113', 'DEV P direct tails'); eq(tailRows.slice(0, 4).map(r => r[3].full).join(','), '0,0,0,34', 'DEV ST full tails');
const tailLine = r => `${r[0]} & ${r[1]} & ${r[2].n} & ${r[2].full} & ${r[2].noN} & ${r[2].direct} & ${r[3].full} & ${r[3].noN} & ${r[3].direct} \\\\`;
save('mechanism_tails', `\\begin{table}[t]
\\centering
\\caption{Windows worsening by more than 5\\% relative to native, by output. MA: MapAnything.}
\\label{tab:mechanism-tails}
${head()}
\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}llrrrrrrr@{}}
\\toprule
 & & & \\multicolumn{3}{c}{P} & \\multicolumn{3}{c}{ST} \\\\
\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}
Cohort & Model & Windows & Ours & No-nuisance & Direct & Ours & No-nuisance & Direct \\\\
\\midrule
${tailRows.slice(0, 4).map(tailLine).join('\n')}
\\midrule
${tailRows.slice(4).map(tailLine).join('\n')}
\\midrule
\\multicolumn{2}{l}{Non-DEV total} & 652 & ${sum(2, 'full')} & ${sum(2, 'noN')} & ${sum(2, 'direct')} & ${sum(3, 'full')} & ${sum(3, 'noN')} & ${sum(3, 'direct')} \\\\
\\bottomrule
\\end{tabular*}
\\endgroup
\\end{table}`);

// ---- main-study cells (warm/cold and camera-depth)
const fresh = (bb, a, m) => (F.runs[bb + '_nostructure_texture_far'].absolute_equal_group_means[a][m] + F.runs[bb + '_teddy'].absolute_equal_group_means[a][m]) / 2;
const main = [];
for (const [bb, m] of [['map', 'MA'], ['pi3x', 'Pi3X']]) {
  main.push(['nuScenes DEV', m, (a, q) => D.cohorts['nusc_' + bb + '_dev'].absolute_equal_group_means[a][q]], ['TartanAir DEV', m, (a, q) => D.cohorts['tart_' + bb + '_dev'].absolute_equal_group_means[a][q]]);
  main.push(['nuScenes CAL', m, (a, q) => F.runs[bb + '_nusc_cal'].absolute_equal_group_means[a][q]], ['TartanAir CAL', m, (a, q) => F.runs[bb + '_tart_cal'].absolute_equal_group_means[a][q]], ['TUM observed', m, (a, q) => F.runs[bb + '_tum_observed'].absolute_equal_group_means[a][q]], ['TUM fresh', m, (a, q) => fresh(bb, a, q)]);
}
const W = 'candidate_warm_transfer', C0 = 'candidate_native_refit', CS = 'candidate_native_depth';
const wc = main.map(([c, m, g]) => [c, m, g(W, pk), g(C0, pk), rel(g(W, pk), g(C0, pk)), g(W, tk), g(C0, tk), rel(g(W, tk), g(C0, tk))]);
near(Math.max(...wc.map(r => Math.abs(r[4]))), 0.04784, 5e-6, 'warm cold P'); near(Math.max(...wc.map(r => Math.abs(r[7]))), 0.04163, 5e-6, 'warm cold ST');
save('warm_cold', `\\begin{table}[!htb]
\\centering
\\caption{Warm and cold fixed-camera refits from the same cameras, at full precision. Warm copies the Stage~1 depth coefficients; cold starts from zero coefficients. Difference is warm relative to cold, in \\%. ST is in metres. MA: MapAnything.}
\\label{tab:warm-cold}
${head()}
\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}llrrrrrr@{}}
\\toprule
Cohort & Model & P warm & P cold & Diff.\\ (\\%) & ST warm & ST cold & Diff.\\ (\\%) \\\\
\\midrule
${wc.map(r => `${r[0]} & ${r[1]} & ${r[2].toFixed(8)} & ${r[3].toFixed(8)} & ${sgn(r[4], 5)} & ${r[5].toFixed(8)} & ${r[6].toFixed(8)} & ${sgn(r[7], 5)} \\\\`).join('\n')}
\\bottomrule
\\end{tabular*}
\\endgroup
\\end{table}`);

const cd = main.map(([c, m, g]) => { const n = g('native', tk), w = g(CS, tk), f = g(W, tk); return [c, m, n * 100, w * 100, f * 100, 100 * (w - n) / (f - n), 100 * (f / w - 1)]; });
near(Math.min(...cd.map(r => r[5])), 76.75, 5e-3, 'share min'); near(Math.max(...cd.map(r => r[5])), 127.21, 5e-3, 'share max');
near(Math.min(...cd.map(r => r[6])), -4.29, 5e-3, 'depth min'); near(Math.max(...cd.map(r => r[6])), 3.97, 5e-3, 'depth max');
save('camera_depth', `\\begin{table}[!htb]
\\centering
\\caption{Camera and depth contributions to shared-scale translation (cm). Swap keeps native depth and replaces only the cameras with NativeRefine's. Share is $100(S_C-S_N)/(S_F-S_N)$ and final-depth effect is $100(S_F/S_C-1)$. MA: MapAnything.}
\\label{tab:camera-depth}
${head()}
\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}llrrrrr@{}}
\\toprule
Cohort & Model & Native $S_N$ & Swap $S_C$ & Final $S_F$ & Share (\\%) & Final-depth effect (\\%) \\\\
\\midrule
${cd.map(r => `${r[0]} & ${r[1]} & ${r[2].toFixed(2)} & ${r[3].toFixed(2)} & ${r[4].toFixed(2)} & ${r[5].toFixed(2)} & ${sgn(r[6])} \\\\`).join('\n')}
\\bottomrule
\\end{tabular*}
\\endgroup
\\end{table}`);

// ---- Table: all-view nuScenes
const ci = x => `${sgn(x.point)} [${sgn(x.lo)}, ${sgn(x.hi)}]`;
const av = [['map_DEV', 'MapAnything DEV'], ['pi3x_DEV', 'Pi3X DEV'], ['map_CAL', 'MapAnything CAL'], ['pi3x_CAL', 'Pi3X CAL']];
near(CI.all_view.map_DEV.ST_vs_native.lo, -26.77, 5e-3, 'CI lower bound');
save('allview', `\\begin{table}[t]
\\centering
\\caption{All-view nuScenes scoring. Entries are NativeRefine's relative change in \\% with exhaustively enumerated paired group-bootstrap percentile 95\\% intervals (six groups for DEV, four for CAL). Negative values favor NativeRefine.}
\\label{tab:allview}
${head()}
\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}lrrrr@{}}
\\toprule
Cell & P vs native & ST vs native & P vs no-nuisance & ST vs no-nuisance \\\\
\\midrule
${av.map(([k, n]) => { const c = CI.all_view[k]; return `${n} & ${ci(c.P_vs_native)} & ${ci(c.ST_vs_native)} & ${ci(c.P_vs_no_nuisance)} & ${ci(c.ST_vs_no_nuisance)} \\\\`; }).join('\n')}
\\bottomrule
\\end{tabular*}
\\endgroup
\\end{table}`);

// ---- external systems: parsed result tables
const num = t => +t;
const COH = ['nuScenes', 'TartanAir', 'TUM observed', 'TUM far', 'TUM teddy'], KEY = { nuScenes: 'nusc', TartanAir: 'tart', 'TUM observed': 'tum_observed', 'TUM far': 'tum_far', 'TUM teddy': 'tum_teddy' };
const off = T.official;
const sysLine = (c, name, v, first) => `${first ? c : ''} & ${name} & ${v.valid} & ${v.P.toFixed(4)} & ${v.ST.toFixed(4)} & ${v.R.toFixed(3)} & ${v.SA.toFixed(4)} \\\\`;
save('official_systems', `\\begin{table}[t]
\\centering
\\caption{Official external systems on the original 600 windows, using each system's valid windows. VGGT+BA is official BA cameras with source-aligned native depth; refit80 adds 80 depth-only updates. ST and SA-T are in metres.}
\\label{tab:official-systems}
${head()}
\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}llrrrrr@{}}
\\toprule
Cohort & System & Valid/attempted & P & ST & R (deg) & SA-T \\\\
\\midrule
${COH.map(c => [sysLine(c, 'MASt3R-SfM', off.mast[c], true), sysLine(c, 'VGGT+BA', off.ba[c]), sysLine(c, 'VGGT+BA + refit80', off.ref[c])].join('\n')).join('\n\\midrule\n')}
\\bottomrule
\\end{tabular*}
\\endgroup
\\end{table}`);

const pairs = Object.values(X.paired_comparisons), pick = (b, f, c) => pairs.find(v => v.baseline === b && v.frontend === f && v.cohort === c);
const FR = [['map', 'MapAnything'], ['pi3x', 'Pi3X'], ['vggt', 'VGGT'], ['da3', 'DA3']];
let baP = 0, baS = 0, msP = 0, msS = 0;
const prow = FR.flatMap(([f, n]) => COH.map((c, i) => { const k = KEY[c], a = pick('vggt_ba/prediction', f, k), b = pick('vggt_ba/refit80', f, k), m = pick('mast3r/prediction', f, k); const r = v => [v.relative_change_percent.P, v.relative_change_percent.ST_m]; if (r(a)[0] < 0 && r(b)[0] < 0) baP++; if (r(a)[1] < 0 && r(b)[1] < 0) baS++; if (r(m)[0] < 0) msP++; if (r(m)[1] < 0) msS++; return `${i ? '' : n} & ${c} & ${a.Full_mean.P.toFixed(4)} & ${a.Full_mean.ST_m.toFixed(4)} & ${sgn(r(a)[0], 1)} & ${sgn(r(a)[1], 1)} & ${sgn(r(b)[0], 1)} & ${sgn(r(b)[1], 1)} & ${m.paired_valid} & ${sgn(r(m)[0], 1)} & ${sgn(r(m)[1], 1)} \\\\`; }));
eq([baP, baS, msP, msS].join(','), '20,20,17,20', 'official counts');
save('official_pairs', `\\begin{table}[t]
\\centering
\\caption{NativeRefine against official systems, by frontend. Ours uses all windows of each cohort, with ST in metres. Changes are relative, in \\%; negative values favor NativeRefine. MASt3R-SfM columns restrict NativeRefine to the same valid windows and group weights; cropped pixel support still differs.}
\\label{tab:official-pairs}
${head('7.6}{8.8', '2.5pt')}
\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}llrrrrrrrrr@{}}
\\toprule
 & & \\multicolumn{2}{c}{Ours} & \\multicolumn{2}{c}{vs VGGT+BA} & \\multicolumn{2}{c}{vs +refit80} & \\multicolumn{3}{c}{vs MASt3R-SfM} \\\\
\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-11}
Frontend & Cohort & P & ST & P & ST & P & ST & $n$ & P & ST \\\\
\\midrule
${[0, 1, 2, 3].map(i => prow.slice(5 * i, 5 * i + 5).join('\n')).join('\n\\midrule\n')}
\\bottomrule
\\end{tabular*}
\\endgroup
\\end{table}`);

// ---- VGGT frontend with native rows
const vg = n => E.cohorts.find(c => c.backbone === 'vggt' && c.cohort === n);
const wavg = (a, arm, k) => { const G = a.reduce((q, c) => q + c.groups, 0); return a.reduce((q, c) => q + c.groups * c.metrics[arm][k], 0) / G; };
const vrows = [], ranges = { naP: [], naS: [], baP: [], baS: [] };
const vpush = (lab, nat, ba, ful) => { ranges.naP.push(rel(ful.P, nat.P)); ranges.naS.push(rel(ful.ST, nat.ST)); ranges.baP.push(rel(ba.P, nat.P)); ranges.baS.push(rel(ba.ST, nat.ST)); const f = v => `${v.P.toFixed(4)} & ${v.ST.toFixed(4)} & ${v.R.toFixed(3)} & ${v.SA.toFixed(4)}`; vrows.push(`${lab} & Native & ${f(nat)} \\\\`, ` & Official BA + refit80 & ${f(ba)} \\\\`, ` & NativeRefine & ${f(ful)} \\\\`); };
for (const [lab, c, ns] of [['nuScenes', 'nuScenes', ['nuScenes DEV', 'nuScenes CAL']], ['TartanAir', 'TartanAir', ['TartanAir DEV', 'TartanAir CAL']], ['TUM observed', 'TUM observed', ['TUM observed']]]) { const a = ns.map(vg), g = arm => ({ P: wavg(a, arm, pk), ST: wavg(a, arm, tk), R: wavg(a, arm, 'rotation_deg'), SA: wavg(a, arm, 'sa_translation_m') }); vpush(lab, g('native'), off.ref[c], g('native_refine')); }
{ const q = vg('TUM fresh').metrics, g = arm => ({ P: q[arm][pk], ST: q[arm][tk], R: q[arm].rotation_deg, SA: q[arm].sa_translation_m }), a = off.ref['TUM far'], b = off.ref['TUM teddy']; vpush('TUM fresh', g('native'), { P: (a.P + b.P) / 2, ST: (a.ST + b.ST) / 2, R: (a.R + b.R) / 2, SA: (a.SA + b.SA) / 2 }, g('native_refine')); }
near(Math.min(...ranges.naP), -1.4, 0.05, 'VGGT P min'); near(Math.max(...ranges.naP), 0.2, 0.05, 'VGGT P max'); near(Math.min(...ranges.naS), -4.6, 0.05, 'VGGT ST min'); near(Math.max(...ranges.naS), 9.5, 0.05, 'VGGT ST max');
near(Math.min(...ranges.baP), 1.5, 0.05, 'BA P min'); near(Math.max(...ranges.baP), 77.8, 0.05, 'BA P max'); near(Math.min(...ranges.baS), 86.8, 0.05, 'BA ST min'); near(Math.max(...ranges.baS), 589.9, 0.05, 'BA ST max');
save('vggt_frontend', `\\begin{table}[t]
\\centering
\\caption{VGGT frontend, equal physical-group means. ST and SA-T are in metres; R uses the $\\mathrm{SO}(3)$ diagnostic. Fresh TUM averages far and teddy with equal recording weights.}
\\label{tab:vggt-frontend}
${head()}
\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}llrrrr@{}}
\\toprule
Cohort & Output & P & ST & R (deg) & SA-T \\\\
\\midrule
${[0, 1, 2, 3].map(i => vrows.slice(3 * i, 3 * i + 3).join('\n')).join('\n\\midrule\n')}
\\bottomrule
\\end{tabular*}
\\endgroup
\\end{table}`);

// ---- MASt3R common windows with native rows (Known-K)
const soCase = {}; SO.cases.forEach(c => { soCase[c.backbone + '|' + c.case_id] = c.rotation_diagnostic; });
const rows = {};
for (const bb of ['map', 'pi3x']) {
  const m = rows[bb] = {};
  for (const co of ['nusc', 'tart', 'tum_observed', 'tum_far', 'tum_teddy']) for (const r of WIN[bb + '_' + co]) m[r.case_id] = { co, g: r.group_id, native: r.arms.native, full: r.arms.native_refine };
  for (const co of ['nusc', 'tart']) { const j = J(S + 'evidence/scale_runs/full_' + bb + '_' + co + '_s320_v1/per_case_scores.json'); for (const r of (j.cases || j)) { const cm = r.coherent_metrics, sc = r.scores, rd = soCase[bb + '|' + r.case_id] || {}; const g = (arm, ra) => ({ P: cm[arm][pk], ST: cm[arm][tk], SA: sc[arm].one_window_aligned[TA], R: rd[ra] ? rd[ra].mean_deg : NaN }); m[r.case_id] = { co, g: r.group_id, native: g('native', 'native'), full: g('centered_transfer', 'candidate_warm_transfer') }; } }
}
const agg = (bb, ids, arm, k) => { const G = {}; for (const id of ids) { const r = rows[bb][id]; (G[r.g] = G[r.g] || []).push(r[arm][k]); } const v = Object.values(G).map(a => a.reduce((t, x) => t + x, 0) / a.length); return v.reduce((t, x) => t + x, 0) / v.length; };
const ids = X.support_sets.MASt_common_valid479_by_cohort.ids.map(x => typeof x === 'string' ? x : x.case_id);
const tally = { nP: 0, nST: 0, fP: 0, fST: 0, nR: 0, fR: 0, nSA: 0, fSA: 0 }, mrows = [];
for (const [bb, name] of [['map', 'MapAnything'], ['pi3x', 'Pi3X']]) COH.forEach((c, i) => {
  const co = KEY[c], I = ids.filter(id => rows[bb][id] && rows[bb][id].co === co), v = (arm, k) => agg(bb, I, arm, k), b = off.mast[c];
  if (v('native', 'P') < b.P) tally.nP++; if (v('native', 'ST') < b.ST) tally.nST++; if (v('full', 'P') < b.P) tally.fP++; if (v('full', 'ST') < b.ST) tally.fST++; if (v('native', 'R') < b.R) tally.nR++; if (v('full', 'R') < b.R) tally.fR++; if (v('native', 'SA') < b.SA) tally.nSA++; if (v('full', 'SA') < b.SA) tally.fSA++;
  mrows.push(`${i ? '' : name} & ${c} & ${I.length} & ${v('native', 'P').toFixed(4)} & ${v('full', 'P').toFixed(4)} & ${b.P.toFixed(4)} & ${v('native', 'ST').toFixed(4)} & ${v('full', 'ST').toFixed(4)} & ${b.ST.toFixed(4)} & ${v('native', 'R').toFixed(3)} & ${v('full', 'R').toFixed(3)} & ${b.R.toFixed(3)} & ${v('native', 'SA').toFixed(4)} & ${v('full', 'SA').toFixed(4)} & ${b.SA.toFixed(4)} \\\\`);
});
eq(JSON.stringify(tally), '{"nP":9,"nST":9,"fP":9,"fST":10,"nR":6,"fR":7,"nSA":6,"fSA":9}', 'MASt3R tally');
save('mast3r_native', `\\begin{table}[t]
\\centering
\\caption{MASt3R-SfM's valid windows with Known-K native rows. N: native; O: NativeRefine; M: MASt3R-SfM. Native and NativeRefine come from one source per window: the non-DEV replay for CAL and TUM, and the main study for DEV. These values therefore differ slightly from Table~\\ref{tab:official-pairs}.}
\\label{tab:mast3r-native}
${head('7}{8.2', '1.8pt')}
\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}llrrrrrrrrrrrrr@{}}
\\toprule
 & & & \\multicolumn{3}{c}{P} & \\multicolumn{3}{c}{ST (m)} & \\multicolumn{3}{c}{R (deg)} & \\multicolumn{3}{c}{SA-T (m)} \\\\
\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\\cmidrule(lr){10-12}\\cmidrule(lr){13-15}
Model & Cohort & $n$ & N & O & M & N & O & M & N & O & M & N & O & M \\\\
\\midrule
${mrows.slice(0, 5).join('\n')}
\\midrule
${mrows.slice(5).join('\n')}
\\bottomrule
\\end{tabular*}
\\endgroup
\\end{table}`);

// ---- COLMAP
const col = T.colmap, fresh2 = T.colmap_fresh_same_source;
const ours = (fe, role) => { const nm = fe === 'MapAnything' ? 'map' : 'pi3x', q = o => ({ P: o[pk], ST: o[tk], R: o[R3], SA: o[TA] });
  if (role === 'nuScenes CAL') return q(F.runs[nm + '_nusc_cal'].absolute_equal_group_means[W]);
  if (role === 'TartanAir CAL') return q(F.runs[nm + '_tart_cal'].absolute_equal_group_means[W]);
  if (role === 'TUM observed TEST_NEW') return q(F.runs[nm + '_tum_observed'].absolute_equal_group_means[W]);
  if (role.endsWith('DEV')) { const d = role[0] === 'n' ? 'nusc' : 'tart', o = D.cohorts[d + '_' + nm + '_dev'].absolute_equal_group_means[W]; return { P: o[pk], ST: o[tk], SA: o[TA], R: SO.cohorts[nm + '/' + d].equal_group_means_deg[W] }; }
  return fresh2[fe + '|' + (role.includes('far') ? 'far' : 'teddy')]; };
const big = x => x >= 100 ? x.toFixed(1) : x >= 1 ? x.toFixed(2) : x.toFixed(4);
const ROLE = ['nuScenes DEV', 'TartanAir DEV', 'nuScenes CAL', 'TartanAir CAL', 'TUM observed TEST_NEW', 'TUM far TEST_NEW', 'TUM teddy TEST_NEW'];
const cc = { STn: 0, STr: 0, Pn: 0, Pr: 0, R: 0, SA: 0 }, crow = [];
for (const fe of ['MapAnything', 'Pi3X']) ROLE.forEach((role, i) => { const v = col[fe + '|' + role], o = ours(fe, role), a = v['C-N'], b = v['C-R']; if (o.ST < a.ST) cc.STn++; if (o.ST < b.ST) cc.STr++; if (o.P < a.P) cc.Pn++; if (o.P < b.P) cc.Pr++; if (o.R < a.R) cc.R++; if (o.SA < a.SA) cc.SA++; crow.push(`${i ? '' : fe} & ${role.replace(' TEST_NEW', '')} & ${a.fb} & ${big(a.P)} & ${big(b.P)} & ${o.P.toFixed(4)} & ${big(a.ST)} & ${big(b.ST)} & ${o.ST.toFixed(4)} & ${a.R.toFixed(3)} & ${o.R.toFixed(3)} & ${a.SA.toFixed(4)} & ${o.SA.toFixed(4)} \\\\`); });
eq(JSON.stringify(cc), '{"STn":14,"STr":14,"Pn":13,"Pr":14,"R":11,"SA":12}', 'COLMAP counts');
near(col['MapAnything|TartanAir DEV']['C-N'].ST, 2975.693385, 1e-6, 'COLMAP ST');
save('colmap', `\\begin{table}[t]
\\centering
\\caption{Fixed-K COLMAP with the same RoMa correspondences. C-N pairs COLMAP BA cameras with native depth; C-R adds an 80-step dense refit. Both are compositions rather than official dense reconstructions. FB counts recorded solver fallbacks. ST and SA-T are in metres. Far and teddy use regenerated sources shared by COLMAP and NativeRefine.}
\\label{tab:colmap}
${head('7.2}{8.4', '2pt')}
\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}llrrrrrrrrrrr@{}}
\\toprule
 & & & \\multicolumn{3}{c}{P} & \\multicolumn{3}{c}{ST} & \\multicolumn{2}{c}{R (deg)} & \\multicolumn{2}{c}{SA-T} \\\\
\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\\cmidrule(lr){10-11}\\cmidrule(lr){12-13}
Model & Cohort & FB & C-N & C-R & Ours & C-N & C-R & Ours & COLMAP & Ours & COLMAP & Ours \\\\
\\midrule
${crow.slice(0, 7).join('\n')}
\\midrule
${crow.slice(7).join('\n')}
\\bottomrule
\\end{tabular*}
\\endgroup
\\end{table}`);

// ---- 7-Scenes
const seven = T.seven_scenes;
eq(seven.length, 12, '7-Scenes rows');
const by = (fe, arm) => seven.find(r => r.fe === fe && r.arm === arm);
let worse = 0, stBetter = [], sevenBaST = 0, sevenBaP = 0;
for (const fe of ['MapAnything', 'Pi3X', 'VGGT', 'DA3']) { const n = by(fe, 'Native').v, o = by(fe, 'NativeRefine').v, b = by(fe, 'BA+refit').v; if (o[0] > n[0] && o[2] > n[2] && o[3] > n[3] && o[4] < n[4]) worse++; if (o[1] < n[1]) stBetter.push(fe); if (o[1] < b[1]) sevenBaST++; if (o[0] < b[0]) sevenBaP++; }
eq([worse, stBetter.join("+"), sevenBaST, sevenBaP].join(","), "4,MapAnything+Pi3X,4,2", "7-Scenes reading");
save('seven_scenes', `\\begin{table}[t]
\\centering
\\caption{Sparse 7-Scenes, equal means over 18 sequences. Accuracy (Acc) and Completion (Comp) are in metres; NC is normal consistency. FB counts native fallbacks from solver non-registration, which are retained and scored.}
\\label{tab:seven-scenes}
${head()}
\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}llrrrrrrr@{}}
\\toprule
Frontend & Output & P$\\downarrow$ & ST (m)$\\downarrow$ & Acc$\\downarrow$ & Comp$\\downarrow$ & NC$\\uparrow$ & AUC@30$\\uparrow$ & FB \\\\
\\midrule
${['MapAnything', 'Pi3X', 'VGGT', 'DA3'].map(fe => ['Native', 'BA+refit', 'NativeRefine'].map((a, i) => { const r = by(fe, a); return `${i ? '' : fe} & ${a} & ${r.v.map(x => x.toFixed(4)).join(' & ')} & ${r.fb} \\\\`; }).join('\n')).join('\n\\midrule\n')}
\\bottomrule
\\end{tabular*}
\\endgroup
\\end{table}`);

console.log('tables written:', fs.readdirSync(OUT).length, '| all assertions passed');
