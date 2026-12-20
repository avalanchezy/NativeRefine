"""Run with python -m unittest -v; standard library only."""
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import generate_table as generator

HERE = Path(__file__).resolve().parent


class TableTests(unittest.TestCase):
    def setUp(self):
        self.evidence = json.loads((HERE/'knownk_results.json').read_text(encoding='utf-8'))

    def test_complete_order_units_and_actual_minima(self):
        tex = generator.render(self.evidence)
        self.assertIn(r'\label{tab:knownk-mechanisms}',tex)
        self.assertIn('548 paired backbone--window replays on 274 DEV inputs',tex)
        self.assertIn(r'Shared T (m)$\downarrow$',tex)
        self.assertIn(r'R (deg)$\downarrow$',tex)
        self.assertIn(r'SA-T (m)$\downarrow$',tex)
        headers = ['MapAnything / nuScenes','MapAnything / TartanAir','Pi3X / nuScenes','Pi3X / TartanAir']
        self.assertEqual(sorted(headers,key=tex.index),headers)
        self.assertEqual(tex.count('DEV, $n=18$'),2)
        self.assertEqual(tex.count('DEV, $n=256$'),2)
        blocks = tex.split(r'\multicolumn{6}{l}')
        methods = ['Native','Centered joint','No-nuisance joint','No-nuisance + refit','Direct emission','NativeRefine']
        for block in blocks[1:]:
            self.assertEqual(sorted(methods,key=block.index),methods)
        # Literal independently checked Map/Tartan emitter wins point/T/depth,
        # while all three centered-camera arms tie R and independent-scale T.
        self.assertIn(r'Direct emission & \textbf{0.2487} & \textbf{0.0165} & \textbf{0.1374} & \textbf{0.0065} & \textbf{0.2020}',blocks[2])
        # Pi3/Tartan: no-nuisance wins point; rounded depth tie includes full.
        self.assertIn(r'No-nuisance + refit & \textbf{0.1735} & 0.0106 & 0.0892 & 0.0064 & \textbf{0.1410}',blocks[4])
        self.assertIn(r'NativeRefine & 0.1737 & 0.0140 & \textbf{0.0642} & \textbf{0.0032} & \textbf{0.1410}',blocks[4])

    def test_rounded_ties_are_bold_without_favoring_method(self):
        data = copy.deepcopy(self.evidence)
        group = data['cohorts']['map_nusc']['equal_group']
        for values in group.values(): values['shared_scale_point_relative_error'] = .5
        group['native']['shared_scale_point_relative_error'] = .123441
        group['native_refine']['shared_scale_point_relative_error'] = .123449
        tex = generator.render(data).split(r'\multicolumn{6}{l}')[1]
        self.assertIn(r'Native & \textbf{0.1234}',tex)
        self.assertIn(r'NativeRefine & \textbf{0.1234}',tex)
        self.assertNotIn(r'Direct emission & \textbf{0.5000}',tex)

    def test_scalar_evidence_retains_complete_paired_rosters(self):
        self.assertEqual(sum(c['windows'] for c in self.evidence['cohorts'].values()),548)
        for cell in self.evidence['cohorts'].values():
            self.assertNotIn('source',cell)
            for comparison in cell['paired_vs'].values():
                for metric in comparison.values():
                    self.assertEqual(len(metric['windows']),cell['windows'])
                    self.assertEqual(len({row['case_id'] for row in metric['windows']}),cell['windows'])
                    self.assertEqual(metric['better']+metric['equal']+metric['worse'],cell['windows'])

    def test_standalone_cli_exact_reproduction_outside_workspace(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)
            shutil.copy2(HERE/'generate_table.py',target/'generate_table.py')
            shutil.copy2(HERE/'knownk_results.json',target/'evidence.json')
            subprocess.run([sys.executable,str(target/'generate_table.py'),'--evidence',str(target/'evidence.json'),
                '--output-dir',str(target/'out')],cwd=target,check=True)
            generated = (target/'out/knownk_mechanisms.tex').read_text(encoding='utf-8')
            self.assertEqual(generated,generator.render(self.evidence))


if __name__ == '__main__': unittest.main()
