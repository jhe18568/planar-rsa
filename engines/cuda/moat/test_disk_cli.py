"""Exercise the disk CLI's checkpoint identity, endpoint decimals and telemetry."""
import json
import struct
import subprocess
import tempfile
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent


def check_run(root):
    output = root / 'result.json'
    args = [str(HERE / 'moat_r2_cpu'), '--checkpoint-dir', str(root), '--out', str(output),
            '--n-realizations', '1', '--shards', '1']

    def run(*extra):
        subprocess.run([*args, *extra], check=True, capture_output=True)
        result = json.loads(output.read_text(), parse_float=Decimal)
        assert result['telemetry']['sum_single_gpu_kernel_ms'] == 0
        manifest = (root / 'manifest.jsonl').read_text().splitlines()
        return result, manifest

    initial, manifest = run()
    assert initial['params']['seed_id_offset'] == 0
    assert initial['stats']['n_rng_overflow_samples'] == 0
    assert initial['telemetry']['n_slow_fallback_samples_this_run'] == 0
    blob = (root / 'shards' / 'shard_00000.bin').read_bytes()
    # Three uint64 and two uint32 header fields occupy 32 bytes, followed by the record's seed_id.
    lower, upper = struct.unpack_from('=dd', blob, 40)
    for value, key in [(lower, 'mean_lb_iv'), (upper, 'mean_ub_geom_iv')]:
        lo, hi = initial['stats'][key]
        assert lo <= Decimal.from_float(value) <= hi
    resumed, current = run()
    assert current == manifest and resumed['records_sha256'] == initial['records_sha256']
    assert resumed['telemetry']['realizations_per_sec_wall'] == 0
    assert resumed['telemetry']['n_slow_fallback_samples_this_run'] == 0

    digests = {json.loads(manifest[-1])['spec_sha256']}
    for flag, value in [('--r-in', '3.0000000000000004'), ('--r-out', '9.500000000000002'),
                        ('--t1', '24.000000000000004'), ('--h-coarse', '0.05000000000000001'),
                        ('--h-fine', '0.020000000000000004'), ('--seed-base', '5'),
                        ('--seed-id-offset', '1'), ('--n-realizations', '2')]:
        _, current = run(flag, value)
        digest = json.loads(current[-1])['spec_sha256']
        assert digest not in digests
        digests.add(digest)

    for flag, value in [('--r-in', '0.49'), ('--r-out', '0.1'), ('--r-out', '30'),
                        ('--t1', '0'), ('--t1', '1024.1'),
                        ('--h-fine', '0'), ('--mode', 'shape'), ('--out', str(root / 'manifest.jsonl')),
                        ('--seed-id-offset', '-1'), ('--seed-id-offset', ' -1'),
                        ('--seed-id-offset', '+1'), ('--seed-id-offset', ' 1'),
                        ('--seed-id-offset', '1 '), ('--seed-id-offset', '0x10'),
                        ('--n-realizations', ' -1'), ('--n-realizations', '0x10'),
                        ('--seed-base', ' -1'), ('--seed-base', '0x')]:
        assert subprocess.run([*args, flag, value], capture_output=True).returncode != 0

    # Strict decimal (no octal!) for --seed-id-offset / --n-realizations; dec-or-hex for --seed-base.
    dec_dir = root / 'dec010'
    dec_out = dec_dir / 'result.json'
    subprocess.run([str(HERE / 'moat_r2_cpu'), '--checkpoint-dir', str(dec_dir), '--out', str(dec_out),
                    '--n-realizations', '010', '--shards', '1', '--seed-id-offset', '010',
                    '--seed-base', '010'], check=True, capture_output=True)
    dec_res = json.loads(dec_out.read_text(), parse_float=Decimal)
    assert dec_res['params']['n_realizations'] == 10
    assert dec_res['params']['seed_id_offset'] == 10
    assert dec_res['params']['seed_base'] == 10
    assert dec_res['stats']['n'] == 10
    dec_blob = (dec_dir / 'shards' / 'shard_00000.bin').read_bytes()
    dec_start, dec_count = struct.unpack_from('=QQ', dec_blob, 8)
    assert dec_start == 10 and dec_count == 10

    hex_dir = root / 'hex10'
    hex_out = hex_dir / 'result.json'
    subprocess.run([str(HERE / 'moat_r2_cpu'), '--checkpoint-dir', str(hex_dir), '--out', str(hex_out),
                    '--n-realizations', '1', '--shards', '1', '--seed-base', '0x10'],
                   check=True, capture_output=True)
    hex_res = json.loads(hex_out.read_text(), parse_float=Decimal)
    assert hex_res['params']['seed_base'] == 16

    # Overflow guard: UINT64_MAX with N=2 must fail, while N=1 must succeed with seed_id=UINT64_MAX.
    u64_max = str((1 << 64) - 1)
    assert subprocess.run([*args, '--n-realizations', '2', '--seed-id-offset', u64_max],
                          capture_output=True).returncode != 0
    max_dir = root / 'u64max'
    max_out = max_dir / 'result.json'
    subprocess.run([str(HERE / 'moat_r2_cpu'), '--checkpoint-dir', str(max_dir), '--out', str(max_out),
                    '--n-realizations', '1', '--shards', '1', '--seed-id-offset', u64_max],
                   check=True, capture_output=True)
    max_res = json.loads(max_out.read_text(), parse_float=Decimal)
    assert max_res['params']['seed_id_offset'] == (1 << 64) - 1
    assert max_res['stats']['n_rng_overflow_samples'] == 0
    max_blob = (max_dir / 'shards' / 'shard_00000.bin').read_bytes()
    hdr_start, hdr_count = struct.unpack_from('=QQ', max_blob, 8)
    rec_seed_id, = struct.unpack_from('=Q', max_blob, 32)
    assert hdr_start == (1 << 64) - 1 and hdr_count == 1 and rec_seed_id == (1 << 64) - 1

    # Disjoint slicing: --seed-id-offset 5, N=3 (2 shards) must match slice [5:8] of N=8 run bit-for-bit.
    def collect_records(ckpt_dir, n_shards):
        recs = []
        for s in range(n_shards):
            data = (ckpt_dir / 'shards' / f'shard_{s:05d}.bin').read_bytes()
            _, start_id, count, rec_size, _ = struct.unpack_from('=QQQII', data, 0)
            assert rec_size == 88 and len(data) == 32 + count * 88
            for k in range(count):
                rec = data[32 + k * 88:32 + (k + 1) * 88]
                sid, = struct.unpack_from('=Q', rec, 0)
                assert sid == start_id + k
                recs.append(rec)
        return recs

    full_dir = root / 'full8'
    full_out = full_dir / 'result.json'
    subprocess.run([str(HERE / 'moat_r2_cpu'), '--checkpoint-dir', str(full_dir), '--out', str(full_out),
                    '--n-realizations', '8', '--shards', '2'], check=True, capture_output=True)
    full_recs = collect_records(full_dir, 2)

    off_dir = root / 'off5'
    off_out = off_dir / 'result.json'
    off_cmd = [str(HERE / 'moat_r2_cpu'), '--checkpoint-dir', str(off_dir), '--out', str(off_out),
               '--n-realizations', '3', '--shards', '2', '--seed-id-offset', '5']
    subprocess.run(off_cmd, check=True, capture_output=True)
    off_res = json.loads(off_out.read_text(), parse_float=Decimal)
    assert off_res['params']['seed_id_offset'] == 5
    assert off_res['stats']['n_rng_overflow_samples'] == 0
    off_recs = collect_records(off_dir, 2)
    assert off_recs == full_recs[5:8]
    # Resuming a multi-shard offset run must preserve manifest and records_sha256.
    off_manifest = (off_dir / 'manifest.jsonl').read_text().splitlines()
    subprocess.run(off_cmd, check=True, capture_output=True)
    off_resumed = json.loads(off_out.read_text(), parse_float=Decimal)
    assert (off_dir / 'manifest.jsonl').read_text().splitlines() == off_manifest
    assert off_resumed['records_sha256'] == off_res['records_sha256']
    assert off_resumed['telemetry']['n_slow_fallback_samples_this_run'] == 0

    # Slow fallback telemetry: seed 22 triggers NEEDS_SLOW_PATH under Philox-4x32-10.
    slow_dir = root / 'slow22'
    slow_out = slow_dir / 'result.json'
    slow_cmd = [str(HERE / 'moat_r2_cpu'), '--checkpoint-dir', str(slow_dir), '--out', str(slow_out),
                '--n-realizations', '1', '--shards', '1', '--seed-id-offset', '22']
    subprocess.run(slow_cmd, check=True, capture_output=True)
    slow_res = json.loads(slow_out.read_text(), parse_float=Decimal)
    assert slow_res['telemetry']['n_slow_fallback_samples_this_run'] == 1
    subprocess.run(slow_cmd, check=True, capture_output=True)
    slow_resumed = json.loads(slow_out.read_text(), parse_float=Decimal)
    assert slow_resumed['telemetry']['n_slow_fallback_samples_this_run'] == 0


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(dir=HERE) as directory:
        check_run(Path(directory))
    print('[PASS] disk CLI parameter digests, resume, CPU telemetry, outward JSON and domain rejection')
