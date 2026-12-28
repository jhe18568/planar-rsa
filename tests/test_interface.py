import inspect
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import rsa


class Interface(unittest.TestCase):
    def test_public_contract(self):
        self.assertEqual(rsa.API_VERSION, 1)
        cli = subprocess.check_output([sys.executable, root / "rsa.py", "--api-version"], text=True)
        self.assertEqual(cli.strip(), str(rsa.API_VERSION))
        defaults = dict(shape="disk", L=16, boxes=4, seed=1, aspect=None, backend="cpu",
                        jobs=4, gpus=1, poses=False, times=(), strategy="standard")
        signature = inspect.signature(rsa.solve)
        signature.bind("disk")
        for name, expected in defaults.items():
            self.assertEqual(signature.parameters[name].default, expected)
        # Fixed finite boxes from the public planar-rsa tag.
        for shape, counts in [("disk", [78, 81]), ("vc8", [89, 87]),
                              (root / "geometry/arrow.json", [73, 76])]:
            with self.subTest(shape=shape):
                kwargs = dict(L=12, seed=42, boxes=2, poses=True, times=[1, 10])
                data = rsa.solve(shape, jobs=1, **kwargs)
                self.assertEqual(data, rsa.solve(shape, jobs=2, **kwargs))
                self.assertTrue({"shape", "backend", "L", "boxes", "complete", "runs",
                                 "mean_coverage", "standard_error"} <= data.keys())
                self.assertTrue(data["complete"])
                self.assertEqual([r["accepted"] for r in data["runs"]], counts)
                for seed, row in enumerate(data["runs"], start=42):
                    self.assertEqual(row["seed"], seed)
                    self.assertEqual(row["status"], "voxel_eliminated_fp64")
                    self.assertEqual(row["remaining_cells"], 0)
                    self.assertEqual(len(row["poses"]), row["accepted"])
                    self.assertTrue(all(len(p) == 3 for p in row["poses"]))
                    self.assertEqual([t for t, _ in row["curve"]], [1, 10])

    def test_examples(self):
        for shape in ['disk', 'ellipse', 'square', 'vc8',
                      root/'geometry/arrow.json', root/'geometry/dimer.json',
                      root/'geometry/triangle.json', {'kind':'continuous_c_arc','rho':3.5,'q':1.005},
                      {'id':'f8_cont','kind':'polar_fourier','a0':1.0,'modes':[[8,0.06,0.0]]}]:
            with self.subTest(shape=shape):
                out = rsa.solve(shape, L=12, boxes=2, seed=42, poses=True, times=[1,10])
                self.assertTrue(out['complete'])
                vals = []
                for row in out['runs']:
                    self.assertAlmostEqual(row['accepted']/144, row['coverage'])
                    self.assertEqual(row['accepted'],len(row['poses']))
                    self.assertEqual([x[0] for x in row['curve']],[1,10])
                    self.assertLessEqual(row['curve'][0][1],row['curve'][1][1])
                    vals.append(row['coverage'])
                self.assertAlmostEqual(out['mean_coverage'],sum(vals)/2)
                self.assertAlmostEqual(out['standard_error'],abs(vals[0]-vals[1])/2)

    def test_bad_input(self):
        bad = [{'shape':{'kind':'polygon','vertices':[[0,0],[1,1],[3,0],[0,2]]}},
               {'boxes':0},{'L':0.1},{'times':[-5]},{'shape':'ellipse','backend':'cuda'},
               {'gpus':2},{'aspect':2},{'shape':{'schema':'rsa_shape_recipe/v1'}},
               {'shape':{'kind':'disk','theta_period':math.pi}},
               {'shape':{'kind':'disk','theta_period':math.nextafter(math.tau, 0.0)}},
               {'shape':{'kind':'polar_fourier','a0':1.0,'modes':[[8,0.06,0.0]],'theta_period':0.78539816339749}},
               {'shape':{'kind':'polar_fourier','a0':1.0,'modes':[[8,0.06,0.0]]},'backend':'cuda'},
               {'shape':{'kind':'polar_fourier','a0':-1.0,'modes':[]}},
               {'shape':'disk','strategy':'global'},
               {'shape':{'id':'f8_cont','kind':'polar_fourier','a0':1.0,'modes':[[8,0.06,0.0]]},'strategy':'global'},
               {'shape':root/'geometry/arrow.json','backend':'cuda','strategy':'global'},
               {'shape':root/'geometry/arrow.json','strategy':'unknown'}]
        for kwargs in bad:
            with self.assertRaises(ValueError):
                rsa.solve(**kwargs)

    def test_partial(self):
        row = dict(seed=9,L=10,final_accepted=42,final_coverage=.42,overlap_pairs=0,
                   endpoint_status='voxel_incomplete',surviving_voxels=3)
        report = rsa._summarize([row],'test',10,1,9,'cpu',False,[])
        self.assertFalse(report['complete'])
        self.assertIsNone(report['mean_coverage'])
        row_und = dict(seed=9,L=10,final_accepted=42,final_coverage=.42,overlap_pairs=0,
                       endpoint_status='undecided_geometry',surviving_voxels=0,
                       undecided_trials=1,undecided_pairs=0)
        rep_und = rsa._summarize([row_und],'test',10,1,9,'cpu',False,[])
        self.assertFalse(rep_und['complete'])
        self.assertIsNone(rep_und['mean_coverage'])

    def test_atlas_strategies_and_fallback(self):
        leg = rsa.solve(root/'geometry/arrow.json', L=12, boxes=1, seed=42, poses=True)
        self.assertTrue(leg['complete'])
        r_leg = leg['runs'][0]
        self.assertEqual(r_leg['requested_strategy'], 'standard')
        self.assertEqual(r_leg['actual_strategy'], 'standard')
        self.assertFalse(r_leg['strategy_fallback'])

        for strat in ('global', 'indexed', 'single_owner'):
            out = rsa.solve(root/'geometry/arrow.json', L=12, boxes=1, seed=42, strategy=strat)
            self.assertTrue(out['complete'])
            r = out['runs'][0]
            self.assertEqual(r['requested_strategy'], strat)
            self.assertEqual(r['actual_strategy'], strat)
            self.assertFalse(r['strategy_fallback'])

        # Small box (L=6.0 -> nc=3 < 4 for unit-area arrow) must fall back to standard explicitly
        leg6 = rsa.solve(root/'geometry/arrow.json', L=6, boxes=1, seed=42, poses=True)
        fb6 = rsa.solve(root/'geometry/arrow.json', L=6, boxes=1, seed=42, poses=True, strategy='global')
        self.assertTrue(fb6['complete'])
        self.assertEqual(fb6['runs'][0]['requested_strategy'], 'global')
        self.assertEqual(fb6['runs'][0]['actual_strategy'], 'standard')
        self.assertTrue(fb6['runs'][0]['strategy_fallback'])
        self.assertEqual(fb6['runs'][0]['strategy_fallback_reason'], 'grid_nc_lt_4')
        self.assertEqual(fb6['runs'][0]['poses'], leg6['runs'][0]['poses'])

    def test_json(self):
        with tempfile.TemporaryDirectory() as d:
            cmd=[sys.executable, root/'rsa.py','--boxes','1','-o','result.json']
            summary=json.loads(subprocess.check_output(cmd,cwd=d))
            data=json.loads((Path(d)/'result.json').read_text())
            self.assertIsNone(data['standard_error'])
            self.assertTrue(summary['complete'])
            self.assertEqual(summary['mean_coverage'],data['runs'][0]['coverage'])
            self.assertNotEqual(subprocess.run(cmd,cwd=d,capture_output=True).returncode,0)

if __name__ == '__main__':
    unittest.main()
