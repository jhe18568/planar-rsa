import inspect
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import rsa


class Interface(unittest.TestCase):
    def test_public_contract(self):
        self.assertEqual(rsa.API_VERSION, 1)
        cli = subprocess.check_output([sys.executable, root / "rsa.py", "--api-version"], text=True)
        self.assertEqual(cli.strip(), str(rsa.API_VERSION))
        defaults = dict(shape="disk", L=16, boxes=4, seed=1, aspect=None, backend="auto",
                        jobs=4, gpus=1, poses=False, times=(), strategy="standard")
        signature = inspect.signature(rsa.solve)
        signature.bind("disk")
        for name, expected in defaults.items():
            self.assertEqual(signature.parameters[name].default, expected)
        # Expected counts for fixed seeds and box size.
        for shape, counts in [("disk", [78, 81]), ("vc8", [89, 87]),
                              (root / "geometry/arrow.json", [73, 76])]:
            with self.subTest(shape=shape):
                kwargs = dict(L=12, seed=42, boxes=2, poses=True, times=[1, 10], backend="cpu")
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

    def test_auto_selection(self):
        # Check the actual output against the chosen sampler, including
        # seed order, exact accepted poses and the clock used for the curve.
        for shape, side, chosen in [
            ("disk", 12, "rf"), ({"kind": "disk"}, 16, "rf"),
            ("square", 8, "cpu"), ("square", 16, "rf"),
            ("ellipse", 12, "cpu"), ("ellipse", 24, "rf"),
            ("vc8", 12, "cpu"), ("vc8", 32, "rf"),
            (root/"geometry/arrow.json", 12, "rf"),
            (root/"geometry/dimer.json", 8, "rf"),
            ({"kind":"disk_hull","disks":[[-.6,0,1],[.6,0,1]]}, 12, "cpu"),
            ({"kind":"continuous_c_arc","rho":3.5,"q":1.005}, 12, "cpu"),
            ({"kind":"square_c_frame","w":1.005}, 12, "cpu"),
            ({"kind":"polar_fourier","a0":1.,"modes":[[8,.06,0.]]}, 10, "rf"),
        ]:
            with self.subTest(shape=shape, L=side):
                opts = dict(L=side, boxes=1, seed=42, poses=True, times=[1,10])
                actual = rsa.solve(shape, **opts)
                self.assertEqual(actual["backend"], chosen)
                self.assertEqual(actual, rsa.solve(shape, backend=chosen, **opts))
        # The caller's label cannot influence dispatch.
        self.assertEqual(rsa.solve(dict(kind="disk", id="square"), boxes=1)["backend"], "rf")
        with tempfile.TemporaryDirectory() as where:
            with patch.object(rsa, "ROOT", Path(where)), patch.object(rsa, "_run", return_value="no"):
                disk, engine = rsa._geometry("disk", None, False)
                self.assertEqual(rsa._auto_backend(disk, engine, 32, "standard", None), "cpu")
        with patch.object(rsa, "_cpu", side_effect=RuntimeError("solver failed")) as run:
            with self.assertRaisesRegex(RuntimeError, "solver failed"):
                rsa.solve("disk")
            run.assert_called_once()

    def test_auto_limit(self):
        opts = dict(L=8, seed=42, boxes=1, max_active_cells=1)
        partial = rsa.solve("square", **opts)
        self.assertEqual(partial, rsa.solve("square", backend="rf", **opts))
        self.assertFalse(partial["complete"])
        self.assertIsNone(partial["mean_coverage"])
        with self.assertRaises(ValueError):
            rsa.solve(root/"geometry/arrow.json", strategy="global", **opts)

    def test_observation_does_not_steer_sampling(self):
        arrow = root/"geometry/arrow.json"
        cases = [("disk", "particles"), ("ellipse", "particles"),
                 ({"kind":"square_c_frame","w":1.005}, "aperture"),
                 ("disk", "general_rf"), ("square", "general_rf"), (arrow, "general_rf")]
        for shape, engine, strategy in ([(s, e, "standard") for s, e in cases] +
                                         [(arrow, "atlas", st) for st in rsa.STRATEGIES]):
            with self.subTest(shape=shape, engine=engine, strategy=strategy), tempfile.TemporaryDirectory() as d:
                obj, _ = rsa._geometry(shape, None, False)
                def observe(times):
                    return rsa._cpu(obj, engine, 12, 1, 42, 1, True, times, strategy, Path(d))[0]
                plain = observe([])
                normal = observe([1, 10, 32, 100])
                late = observe([1, 10, 32, 100, 1e6])
                fields = ["poses", "final_accepted", "final_coverage", "endpoint_status"]
                if engine == "general_rf":
                    fields += ["envelope_draws", "cell_splits", "prune_passes", "remaining_live_cells"]
                    self.assertEqual(normal["final_tau"], late["final_tau"])
                    self.assertEqual(normal["total_wait_trials"], late["total_wait_trials"])
                else:
                    fields += ["prefill_proposals", "voxel_proposals", "final_voxel_level"]
                if engine == "atlas":
                    fields += ["actual_voxel_strategy", "arrival_taus"]
                    for t, coverage in late["tau_curve"]:
                        self.assertAlmostEqual(coverage, sum(a <= t for a in late["arrival_taus"]) / 144)
                for key in fields:
                    self.assertEqual(plain[key], normal[key], key)
                    self.assertEqual(plain[key], late[key], key)
                self.assertEqual(normal["tau_curve"], late["tau_curve"][:-1])
                self.assertEqual(late["tau_curve"][-1][0], 1e6)

    def test_incomplete_does_not_extend_curve(self):
        with tempfile.TemporaryDirectory() as d:
            src, out = Path(d)/"box.json", Path(d)/"result.json"
            for shape in ["disk", root/"geometry/arrow.json", {"kind":"square_c_frame","w":1.005}]:
                obj, engine = rsa._geometry(shape, None, False)
                task = dict(shape_id=obj["id"], label="short", L=12, seed=42, tau_prefill=1,
                            tau_milestones=[0.5, 1e6], voxel_finish=True, max_voxel_levels=0,
                            max_active_voxels=1, verify_overlap=True)
                src.write_text(json.dumps(dict(shapes=[obj], tasks=[task])))
                rsa._run([root/"build"/engine, "run-batch", src, out, "--workers", 1])
                row = json.loads(out.read_text())["results" if engine == "aperture" else "runs"][0]
                self.assertEqual(row["endpoint_status"], "voxel_incomplete")
                self.assertEqual([t for t, _ in row["tau_curve"]], [0.5])
                out.unlink()
            rep = rsa.solve("square", L=32, seed=1221, boxes=1, times=[1, 1e6],
                            max_active_cells=10000)
            self.assertFalse(rep["complete"])
            self.assertNotIn(1e6, [t for t, _ in rep["runs"][0]["curve"]])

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

    def test_cuda_inspection_and_incomplete_batch(self):
        def invoke(args, **kwargs):
            if '--inspect' in args:
                return subprocess.CompletedProcess(args, 0, metrics, '')
            self.assertIn('--no-fsync', args)
            folder = Path(args[args.index('--out-dir') + 1]) / 'shards'
            folder.mkdir(parents=True)
            row = dict(seed=9, L=10, final_accepted=42, final_coverage=.42,
                       overlap_pairs=0, endpoint_status='voxel_incomplete', surviving_voxels=3)
            (folder / 'seed9.json').write_text(json.dumps(row))
            return subprocess.CompletedProcess(args, 2, '', '')

        with tempfile.TemporaryDirectory() as tmp, patch.object(subprocess, 'run', side_effect=invoke):
            name = 'area=3 r_max=17'
            args = ('voxel_strict_gpu', dict(kind='disk', id=name), 10, 1, 9, 1, Path(tmp))
            for metrics in ('  area=2 r_max=0.6', '  area=1 r_max=nan', '  area=1 r_max=3'):
                with self.assertRaises(ValueError):
                    rsa._voxel(*args)
            metrics = f'shape={name} mode=ArcSpline\n  area=1 perimeter=3.54 r_max=0.6\n'
            rows = rsa._voxel(*args)
            result = rsa._summarize(rows, name, 10, 1, 9, 'cuda', False, [])
            self.assertFalse(result['complete'])
            self.assertIsNone(result['mean_coverage'])
            self.assertIsNone(result['standard_error'])
            self.assertEqual(result['runs'][0]['remaining_cells'], 3)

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
        leg = rsa.solve(root/'geometry/arrow.json', L=12, boxes=1, seed=42, poses=True, backend="cpu")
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
        leg6 = rsa.solve(root/'geometry/arrow.json', L=6, boxes=1, seed=42, poses=True, backend="cpu")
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
            self.assertEqual(summary['backend'], 'rf')
            explicit = subprocess.check_output(
                [sys.executable, root/"rsa.py", "--backend", "auto", "--boxes", "1"], cwd=d)
            self.assertEqual(data, json.loads(explicit))
            self.assertEqual(summary['mean_coverage'],data['runs'][0]['coverage'])
            self.assertNotEqual(subprocess.run(cmd,cwd=d,capture_output=True).returncode,0)

    def test_rf_backend_contract_and_physics(self):
        # All supported geometries: presets, files, dict, continuous polar_fourier, non-convex union
        shapes = [
            ("disk", "disk_exact_arc", "exact_arc_saturated"),
            ("square", "general_adaptive_envelope", "exact_envelope_saturated"),
            ("ellipse", "general_adaptive_envelope", "exact_envelope_saturated"),
            ("vc8", "general_adaptive_envelope", "exact_envelope_saturated"),
            (root / "geometry/arrow.json", "general_adaptive_envelope", "exact_envelope_saturated"),
            (root / "geometry/dimer.json", "general_adaptive_envelope", "exact_envelope_saturated"),
            (root / "geometry/triangle.json", "general_adaptive_envelope", "exact_envelope_saturated"),
            ({"id": "f8_cont", "kind": "polar_fourier", "a0": 1.0, "modes": [[8, 0.06, 0.0]]},
             "general_adaptive_envelope", "exact_envelope_saturated"),
        ]
        for shape, exp_path, exp_status in shapes:
            with self.subTest(shape=shape):
                kw = dict(L=12, boxes=2, seed=42, backend="rf", poses=True, times=[1, 10])
                r1 = rsa.solve(shape, jobs=1, **kw)
                r2 = rsa.solve(shape, jobs=2, **kw)
                self.assertEqual(r1, r2)
                self.assertEqual(r1["backend"], "rf")
                self.assertTrue(r1["complete"])
                vals = []
                for idx, row in enumerate(r1["runs"]):
                    self.assertEqual(row["seed"], 42 + idx)
                    self.assertEqual(row["status"], exp_status)
                    self.assertEqual(row["engine_path"], exp_path)
                    self.assertEqual(row["remaining_cells"], 0)
                    self.assertAlmostEqual(row["accepted"] / 144.0, row["coverage"])
                    self.assertEqual(len(row["poses"]), row["accepted"])
                    self.assertTrue(all(len(p) == 3 for p in row["poses"]))
                    self.assertEqual([t for t, _ in row["curve"]], [1, 10])
                    self.assertLessEqual(row["curve"][0][1], row["curve"][1][1])
                    self.assertLessEqual(row["curve"][1][1], row["coverage"])
                    vals.append(row["coverage"])
                self.assertAlmostEqual(r1["mean_coverage"], sum(vals) / 2)
                self.assertAlmostEqual(r1["standard_error"], abs(vals[0] - vals[1]) / 2)

        # Clock vs no-clock must produce identical spatial trajectories for the same seed
        for shape in ("disk", "square", root / "geometry/arrow.json"):
            a = rsa.solve(shape, L=12, boxes=1, seed=77, backend="rf", poses=True, times=[])
            b = rsa.solve(shape, L=12, boxes=1, seed=77, backend="rf", poses=True, times=[1, 5, 10])
            self.assertEqual(a["runs"][0]["poses"], b["runs"][0]["poses"])

        # Independent pairwise clearance check on returned disk poses (unit area => D = 2/sqrt(pi))
        d_out = rsa.solve("disk", L=12, boxes=1, seed=42, backend="rf", poses=True)
        d_poses = d_out["runs"][0]["poses"]
        D2 = 4.0 / math.pi
        for i in range(len(d_poses)):
            x1, y1, _ = d_poses[i]
            for j in range(i + 1, len(d_poses)):
                x2, y2, _ = d_poses[j]
                dx = (x2 - x1 + 6.0) % 12.0 - 6.0
                dy = (y2 - y1 + 6.0) % 12.0 - 6.0
                self.assertGreaterEqual(dx * dx + dy * dy, D2 - 1e-13)

        # A partially completed batch has no saturation mean.
        inc = rsa.solve("square", L=32, boxes=2, seed=1220, backend="rf", jobs=2,
                        poses=True, max_active_cells=10000)
        self.assertFalse(inc["complete"])
        self.assertIsNone(inc["mean_coverage"])
        self.assertIsNone(inc["standard_error"])
        self.assertTrue(any(r["status"] == "envelope_incomplete" and r["remaining_cells"] > 0
                            and r.get("needs_fallback") is True
                            and r.get("fallback_reason") == "max_active_cells"
                            for r in inc["runs"]))
        for r in inc["runs"]:
            self.assertEqual(len(r["poses"]), r["accepted"])

        # Same forced failure via CLI must exit with code 2 and write complete=False, mean_coverage=None
        with tempfile.TemporaryDirectory() as d:
            out_path = Path(d) / "forced_cap.json"
            proc = subprocess.run(
                [sys.executable, str(root / "rsa.py"), "--shape", "square", "--L", "32",
                 "--boxes", "1", "--seed", "1221", "--jobs", "1", "--backend", "rf",
                 "--max-active-cells", "10000", "-o", str(out_path)],
                cwd=root, capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 2)
            rep = json.loads(out_path.read_text())
            self.assertFalse(rep["complete"])
            self.assertIsNone(rep["mean_coverage"])
            self.assertIsNone(rep["standard_error"])
            self.assertEqual(rep["runs"][0]["status"], "envelope_incomplete")
            self.assertGreater(rep["runs"][0]["remaining_cells"], 0)

        # Unsupported options and invalid inputs MUST be clearly rejected with ValueError
        bad_rf = [
            {"shape": "square", "backend": "unknown"},
            {"shape": {"kind": "continuous_c_arc", "rho": 3.5, "q": 1.005}, "backend": "rf"},
            {"shape": {"kind": "square_c_frame", "w": 1.005}, "backend": "rf"},
            {"shape": root / "geometry/arrow.json", "backend": "rf", "strategy": "global"},
            {"shape": "square", "backend": "rf", "gpus": 2},
            {"shape": "square", "backend": "cpu", "max_active_cells": 10000},
            {"shape": "disk", "backend": "rf", "max_active_cells": 10000},
            {"shape": {"kind": "disk_hull", "disks": [[0, 0, 1]]}, "backend": "rf", "max_active_cells": 10000},
            {"shape": "square", "backend": "rf", "max_active_cells": 0},
            {"shape": {"kind": "disk", "theta_period": math.pi}, "backend": "rf"},
            {"shape": {"kind": "polar_fourier", "a0": 1.0, "modes": [[8, 0.06, 0.0]], "theta_period": 1.0}, "backend": "rf"},
        ]
        for kwargs in bad_rf:
            with self.subTest(bad_rf=kwargs):
                with self.assertRaises(ValueError):
                    rsa.solve(**kwargs)

    def test_rf_input_and_limits(self):
        partial = rsa.solve("square", L=32, backend="rf", max_active_cells=1,
                            boxes=1, poses=True, times=[1])
        self.assertFalse(partial["complete"])
        self.assertIsNone(partial["mean_coverage"])
        self.assertFalse(partial["runs"][0]["complete"])
        self.assertEqual(partial["runs"][0]["accepted"], 0)
        self.assertEqual(partial["runs"][0]["poses"], [])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "unused.json"
            for binary in ["general_rf", "disk_rf"]:
                command = [root / "build" / binary, "run-batch",
                           root / "examples/particles.json", output]
                bad = subprocess.run([*command, "--bogus-flag"], capture_output=True)
                self.assertNotEqual(bad.returncode, 0)
                self.assertFalse(output.exists())
                if binary == "disk_rf":
                    self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
                    self.assertFalse(output.exists())

if __name__ == '__main__':
    unittest.main()
