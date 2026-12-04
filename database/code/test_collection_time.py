"""Check acquisition times with synthetic samples and no GPU commands."""

import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


CODE = Path(__file__).resolve().parent
DURATION = "measurement_duration_s"


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream, skipinitialspace=True))


class CollectionTimeTest(unittest.TestCase):
    def test_gemm_ncu_join(self):
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "nvml.csv"
            ncu = Path(tmp) / "ncu.csv"
            ncu.write_text("gemm,batch,dimM,dimN,dimK,trans,precM,precA,useTensorCore\n"
                           "gemmex,1,8,16,32,nn,bf16,bf16,True\n")
            header = ("batch,dimM,dimN,dimK,trn,precM,precA,useTensorCore,initOption,numIter,"
                      "time_per_iter,energy_per_iter,avg_freq")
            row = "1,8,16,32,nn,bf16,bf16,True,0,10,0.2,0.4,900"
            for data, expected in [
                (f"{header},{DURATION}\n{row},3.5\n{row},2.0\n", "5.5"),
                (f"{header},{DURATION}\n{row},3.5\n{row},\n", ""),
                (f"{header}\n{row}\n", ""),
            ]:
                sample.write_text(data)
                result = Path(tmp) / "lut.csv"
                subprocess.run([sys.executable, "-c", """
import sys
from generate_lut import energy_ncu_join
import pandas as pd
sample, ncu, result = sys.argv[1:]
energy_ncu_join([sample], [ncu], ['gemmex'], list(pd.read_csv(ncu))).to_csv(result, index=False)
""", sample, ncu, result], cwd=CODE / "cublas/scripts", check=True)
                self.assertEqual(rows(result)[0][DURATION], expected)
                self.assertEqual(float(rows(result)[0]["time"]), 0.2)

    def test_generated_collectors(self):
        cases = [
            ("cublas/scripts", "bf16_tensorcore_gemm", ["--transpose_options", "nn", "--num_trials", "2"]),
            ("pytorch/nn", "nonlinear", []),
            ("pytorch/flashattn", "flashattn", []),
            ("pytorch/elementwise", "elementwise", []),
            ("nccl/scripts", "nccl", ["--nccl_save_path", "raw", "--nccl_save_subpath", "gpu2"]),
        ]
        for folder, name, options in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "collection_time.py").symlink_to(CODE / "collection_time.py")
                source = CODE / folder
                cwd = root / folder if folder.startswith("pytorch") else root / folder.split("/")[0]
                cwd.mkdir(parents=True)
                fake = cwd / "sample"
                fake.write_text("""#!/usr/bin/env python3
from pathlib import Path
import sys
args = sys.argv
if '--log-file' in args:
    Path('ncu_calls').open('a').write('x')
elif '--nvml_save_to' in args:
    Path(args[args.index('--nvml_save_to')+1] + '_iter10.csv').write_text(
        'timestamp,power_0,sm_clock_0\\n0,5,1\\n1,5,1\\n')
elif '-O' in args:
    Path(args[args.index('-O')+1]).write_text(
        'timestamp, power_draw_w, utilization_gpu, temperature_gpu, clocks_current_sm_mhz\\n'
        '0, 10, 1, 25, 900\\n1000000000, 10, 1, 25, 900\\n')
else:
    Path(args[args.index('-F')+1]).write_text(
        'timestamp_0,power_draw_w_0,timestamp_1,power_draw_w_1\\n0,5,0,6\\n100,5,100,6\\n')
""")
                fake.chmod(0o755)
                for binary in ("bin/gemm_bench", "build/all_reduce_perf"):
                    (cwd / binary).parent.mkdir()
                    (cwd / binary).symlink_to(fake)
                workload = next((source / "workloads").glob(name + "_workload*.csv"))
                with workload.open() as src:
                    (cwd / "input.csv").write_text(next(src) + next(src))
                if name != "nccl":
                    options += ["--profile_nvml", "--nvml_save_path", "raw",
                                "--profile_ncu", "--ncu_save_path", "ncu", "--ncu_bin_path", str(fake)]
                if folder.startswith("pytorch"):
                    options += ["--python_bin" if name == "flashattn" else "--python_bin_path", str(fake)]
                script = cwd / "run.sh"
                subprocess.run([sys.executable, next(source.glob("generate_bash_script*.py")),
                                "--cuda_device", "3", "--workload_csv_path", "input.csv",
                                "--bash_save_path", script, *options], cwd=cwd, check=True)
                subprocess.run(["bash", "-e", script], cwd=cwd, check=True)
                samples = list((cwd / "raw").rglob("*.csv"))
                self.assertEqual(len(samples), 2 if name == "bf16_tensorcore_gemm" else 1)
                seconds = sum(float(rows(path)[0][DURATION]) for path in samples)
                self.assertGreater(seconds, 0)
                self.assertFalse(list(cwd.rglob("*.timing.csv")))
                if name != "nccl":
                    self.assertEqual((cwd / "ncu_calls").read_text(), "x")
                if folder.startswith("pytorch"):
                    subprocess.run([sys.executable, CODE / "pytorch/parse_folder.py",
                                    "--path_to_folder", "raw", "--save_to", "parsed"], cwd=cwd, check=True)
                    result = cwd / "parsed/nvml/nvml_parsed.csv"
                elif name == "nccl":
                    result = cwd / "db.csv"
                    subprocess.run([sys.executable, source / "parse_folder.py", "--path_to_folder",
                                    "raw", "--save_to", result], cwd=cwd, check=True)
                else:
                    subprocess.run([sys.executable, "generate_lut.py", "--nvml_path", cwd / "raw",
                                    "--save_to", cwd / "parsed"], cwd=source, check=True)
                    result = cwd / "parsed/lut.csv"
                    self.assertAlmostEqual(float(rows(result)[0]["energy"]), 10 / 38955)
                self.assertAlmostEqual(float(rows(result)[0][DURATION]), seconds)
