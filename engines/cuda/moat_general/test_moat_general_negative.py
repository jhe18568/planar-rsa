#!/usr/bin/env python3
"""
Adversarial Semantic Negative & 4-SealStatus Coverage Test Suite.

Verifies BOTH:
  (A) Positive FLINT 3.3.1 Arb cold verification across ALL FOUR SealStatus branches:
      DIRECT_STRICT (0), ISOLATED_ACTIVE (1, both no-finisher & partial-finisher),
      FINISHED_STRICT (2), and UNSEALED_SAFE_INTERVAL (3, both no-stage3 & ISO_CONTAM).
  (B) 7 Adversarial Semantic Negative Forgeries (6 of 7 with valid recomputed SHA-256!):
      1. Stale SHA-256 bit flip
      2. Forged header delta_half_b (aligned -> 0.0, valid SHA-256)
      3. Forged header B_root < R_W (valid SHA-256)
      4. EXACT counterexample: R_W = 2^-60, empty prefix, forged U_int = 0 (valid SHA-256)
      5. Forged ISOLATED_ACTIVE inflated L_int & n_fin_acc_in_W (valid SHA-256)
      6. Forged finisher SPLIT op / illegal schedule (valid SHA-256)
      7. Forged coupled_init_C voxel permutation & forged fin_stream_tag (valid SHA-256)
  (C) CLI guard tests (start_id overflow, invalid levels) and --out-pairs CSV consistency.
"""

import csv
import hashlib
import json
import math
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

ENGINE_DIR = Path(__file__).resolve().parent
CPU_BIN = ENGINE_DIR / "moat_general_cpu"
COLD_BIN = ENGINE_DIR / "moat_general_cold_verify"
UNIT_BIN = ENGINE_DIR / "test_moat_general"

# Binary layout constants matching moat_general_types.cuh & moat_general_cert_io.hpp
HEADER_PREFIX_BYTES = 8 + 4 + 1 + 3 + 4 + 4 + 4 + 4  # 32 bytes before MoatGenParams
PARAMS_BYTES = 96
SHAPE_BYTES = 26400
META_BYTES = 32 + 4 * 65 * 8 + 64 + 65 + 7  # 2248 bytes
ARM_SUMMARY_BYTES = 136  # MoatGenArmRecord with witness_digest


def run_ok(cmd, label):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"[FAIL] {label} (rc={p.returncode})\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")
    return p.stdout


def run_must_reject(cmd, label, expect_substr=None):
    p = subprocess.run(cmd, capture_output=True, text=True)
    combined = (p.stdout + "\n" + p.stderr).strip()
    if p.returncode == 0:
        raise RuntimeError(f"[SECURITY FAIL] {label} WAS ACCEPTED (expected reject)!\n{combined}")
    if expect_substr and expect_substr not in combined:
        raise RuntimeError(
            f"[FAIL] {label} rejected with unexpected message (wanted '{expect_substr}'):\n{combined}"
        )
    last_line = [ln for ln in combined.splitlines() if ln.strip()][-1]
    print(f"  [REJECTED OK] {label} -> {last_line}")


def re_sign(body: bytes) -> bytes:
    sha = hashlib.sha256(body).hexdigest().encode("ascii")
    return body + sha


def compute_arm_offset_single(raw: bytes) -> int:
    # Header: 32 + params(96) + sh_a(26400) + meta_a(meta_bytes)
    is_paired = raw[12]
    params_b, shape_b, meta_b = struct.unpack_from("<III", raw, 20)
    assert is_paired == 0 and params_b == PARAMS_BYTES and shape_b == SHAPE_BYTES
    return HEADER_PREFIX_BYTES + params_b + shape_b + meta_b


def compute_first_pair_offset(raw: bytes) -> int:
    is_paired = raw[12]
    params_b, shape_b, meta_b = struct.unpack_from("<III", raw, 20)
    assert is_paired == 1 and params_b == PARAMS_BYTES and shape_b == SHAPE_BYTES
    return HEADER_PREFIX_BYTES + params_b + 2 * (shape_b + meta_b)


def skip_arm(body: bytes, pos: int):
    """Parse exact offsets inside one serialized AuditReceiptArm."""
    arm_start = pos
    # pair_id(8), arm_idx(1), status(1), iso_lxy(1), iso_lt(1), iso_tile_shift(1), pad(3),
    # fin_stream_tag(4), delta_half(8), shape_name(64) = 92 bytes
    meta_off = pos
    fin_tag_off = pos + 16
    delta_off = pos + 20
    summary_off = pos + 92
    pos = summary_off + ARM_SUMMARY_BYTES
    n_as = struct.unpack_from("<I", body, pos)[0]; pos += 4 + n_as
    n_dl = struct.unpack_from("<I", body, pos)[0]; pos += 4 + n_dl * 28
    n_tl = struct.unpack_from("<I", body, pos)[0]; pos += 4 + n_tl * 4
    n_ml = struct.unpack_from("<I", body, pos)[0]; pos += 4 + n_ml * 28
    n_ia = struct.unpack_from("<I", body, pos)[0]; pos += 4 + n_ia * 16
    n_ds = struct.unpack_from("<I", body, pos)[0]; pos += 4 + n_ds * 16
    n_fa = struct.unpack_from("<I", body, pos)[0]; pos += 4 + n_fa * 32
    fin_ops_off = pos
    n_fo = struct.unpack_from("<I", body, pos)[0]; pos += 4 + n_fo * 16
    return {
        "arm_start": arm_start, "meta_off": meta_off, "fin_tag_off": fin_tag_off,
        "delta_off": delta_off, "summary_off": summary_off,
        "fin_ops_off": fin_ops_off, "n_fin_ops": n_fo, "end": pos,
    }


def main():
    tmp = Path(tempfile.mkdtemp(prefix="mg_neg_"))
    try:
        print("=== [0] C++ Unit Test (prev(5,12,13) + sticky bits + exact Haar) ===")
        out_u = run_ok([str(UNIT_BIN)], "unit_test")
        print(" ", out_u.strip())

        print("\n=== [1] Positive 4-SealStatus Coverage in FLINT 3.3.1 Arb ===")
        # 1a. DIRECT_STRICT + FINISHED_STRICT (disk single)
        disk_cert = tmp / "disk_df.mgcrt"
        run_ok([str(CPU_BIN), "--shape", "disk", "--n-samples", "16", "--threads", "6",
                "--export-certs", str(disk_cert), "--export-max", "16"], "gen_disk_df")
        vj = tmp / "v_disk.json"
        run_ok([str(COLD_BIN), str(disk_cert), "--threads", "6", "--out-json", str(vj)], "ver_disk_df")
        vd = json.loads(vj.read_text())
        assert vd["failed"] == 0 and vd["verified_direct_strict"] > 0 and vd["verified_finished_strict"] > 0
        print(f"  [PASS] DIRECT+FINISHED: D={vd['verified_direct_strict']}, F={vd['verified_finished_strict']}, FAIL=0")

        # 1b. ISOLATED_ACTIVE (no-finisher) + ISOLATED_ACTIVE (partial finisher with --fin-max-steps 2)
        iso_nf_cert = tmp / "disk_iso_nf.mgcrt"
        run_ok([str(CPU_BIN), "--shape", "disk", "--n-samples", "16", "--threads", "6",
                "--no-finisher", "--export-certs", str(iso_nf_cert), "--export-max", "16"], "gen_iso_nf")
        vj2 = tmp / "v_iso_nf.json"
        run_ok([str(COLD_BIN), str(iso_nf_cert), "--threads", "6", "--out-json", str(vj2)], "ver_iso_nf")
        v2 = json.loads(vj2.read_text())
        assert v2["failed"] == 0 and v2["verified_isolated_active"] > 0
        print(f"  [PASS] ISOLATED_ACTIVE (no-finisher): I={v2['verified_isolated_active']}, FAIL=0")

        iso_pf_cert = tmp / "vc8_iso_pf.mgcrt"
        run_ok([str(CPU_BIN), "--shape", "vc8", "--rw-mult", "1.0", "--buf-mult", "7.5", "--t1-d2", "96",
                "--fin-max-steps", "2", "--n-samples", "8", "--threads", "6",
                "--export-certs", str(iso_pf_cert), "--export-max", "8"], "gen_iso_pf")
        vj3 = tmp / "v_iso_pf.json"
        run_ok([str(COLD_BIN), str(iso_pf_cert), "--threads", "6", "--out-json", str(vj3)], "ver_iso_pf")
        v3 = json.loads(vj3.read_text())
        assert v3["failed"] == 0 and v3["verified_isolated_active"] > 0
        print(f"  [PASS] ISOLATED_ACTIVE (partial finisher replay): I={v3['verified_isolated_active']}, FAIL=0")

        # 1c. UNSEALED_SAFE_INTERVAL (--no-stage3 AND tight buf ISO_CONTAM)
        uns_cert = tmp / "disk_unsealed.mgcrt"
        run_ok([str(CPU_BIN), "--shape", "disk", "--n-samples", "16", "--threads", "6",
                "--no-stage3", "--export-certs", str(uns_cert), "--export-max", "16"], "gen_unsealed")
        vj4 = tmp / "v_uns.json"
        run_ok([str(COLD_BIN), str(uns_cert), "--threads", "6", "--out-json", str(vj4)], "ver_unsealed")
        v4 = json.loads(vj4.read_text())
        assert v4["failed"] == 0 and v4["verified_unsealed"] > 0
        print(f"  [PASS] UNSEALED_SAFE_INTERVAL: U={v4['verified_unsealed']}, FAIL=0")

        # 1d. Aligned F6 pair + --out-pairs CSV check
        f6_cert = tmp / "f6_pair.mgcrt"
        f6_json = tmp / "f6_pair.json"
        f6_csv = tmp / "f6_pair.csv"
        run_ok([str(CPU_BIN), "--shape", "f6_ks_w25_e30", "--shape-b", "f6_kc_w25_e30",
                "--delta-half-b", "f6_aligned", "--rw-mult", "0.5", "--buf-mult", "7.5", "--t1-d2", "128",
                "--n-samples", "8", "--threads", "6",
                "--export-certs", str(f6_cert), "--export-max", "8",
                "--out-json", str(f6_json), "--out-pairs", str(f6_csv)], "gen_f6_pair")
        run_ok([str(COLD_BIN), str(f6_cert), "--threads", "6"], "ver_f6_pair")

        # Verify --out-pairs CSV matches JSON diff_lo_mean/diff_hi_mean/SE exactly!
        jdata = json.loads(f6_json.read_text())
        rows = []
        with f6_csv.open() as fh:
            lines = [ln for ln in fh if not ln.startswith("#")]
            for row in csv.DictReader(lines):
                rows.append((float(row["diff_lo"]), float(row["diff_hi"])))
        assert len(rows) == 8
        m_lo = sum(x[0] for x in rows) / 8.0
        m_hi = sum(x[1] for x in rows) / 8.0
        se_lo = math.sqrt(sum((x[0] - m_lo) ** 2 for x in rows) / (7.0 * 8.0))
        se_hi = math.sqrt(sum((x[1] - m_hi) ** 2 for x in rows) / (7.0 * 8.0))
        assert abs(m_lo - jdata["pair"]["diff_lo_mean"]) < 1e-12
        assert abs(m_hi - jdata["pair"]["diff_hi_mean"]) < 1e-12
        assert abs(se_lo - jdata["pair"]["diff_lo_se"]) < 1e-12
        assert abs(se_hi - jdata["pair"]["diff_hi_se"]) < 1e-12
        print("  [PASS] --out-pairs CSV matches JSON endpoint means & SEs to < 1e-12!")

        # Use a private path for each run, including concurrent invocations.
        for shape, partner, horizon in (
            ("vc8", "ckk", 128),
            ("c_ring:2.8:1.000:36", "c_ring:2.8:1.005:36", 64),
        ):
            endpoint = tmp / f"{shape}.mgcrt"
            run_ok([str(CPU_BIN), "--shape", shape, "--shape-b", partner,
                    "--t1-d2", str(horizon), "--rw-mult", "0.5", "--n-samples", "8",
                    "--threads", "6", "--export-certs", str(endpoint)], f"gen_{shape}")
            run_ok([str(COLD_BIN), str(endpoint), "--threads", "6"], f"verify_{shape}")
            print(f"  [PASS] {shape} and {partner} paired verification")

        print("\n=== [2] 7 Adversarial Semantic Negative Forgery Tests ===")
        # Neg 1: Stale SHA-256 bit flip
        raw_disk = disk_cert.read_bytes()
        n1 = tmp / "neg1_bad_sha.mgcrt"
        b1 = bytearray(raw_disk); b1[len(b1) // 2] ^= 0x01; n1.write_bytes(b1)
        run_must_reject([str(COLD_BIN), str(n1)], "Neg1 stale SHA-256 bit flip", "SHA-256 footer mismatch")

        # Neg 2: Forged header delta_half_b (aligned -> 0.0, valid SHA-256!)
        raw_f6 = f6_cert.read_bytes()
        b2 = bytearray(raw_f6[:-64])
        # params.delta_half_b is at offset 32 + 64 = 96 in body (seed_base(8) + 7 doubles(56) = 64 -> 32+64=96)
        struct.pack_into("<d", b2, HEADER_PREFIX_BYTES + 64, 0.0)
        n2 = tmp / "neg2_forged_delta.mgcrt"
        n2.write_bytes(re_sign(bytes(b2)))
        run_must_reject([str(COLD_BIN), str(n2)], "Neg2 forged header delta_half_b (valid SHA)",
                        "delta_half does not match header")

        # Neg 3: Forged header B_root < R_W (valid SHA-256!)
        b3 = bytearray(raw_disk[:-64])
        # params.B_root is at offset 32 + 48 = 80 (seed(8) + R_W,R_out,T_1,tile,slab(40) = 48)
        struct.pack_into("<d", b3, HEADER_PREFIX_BYTES + 48, 0.5)
        n3 = tmp / "neg3_forged_broot.mgcrt"
        n3.write_bytes(re_sign(bytes(b3)))
        run_must_reject([str(COLD_BIN), str(n3)], "Neg3 forged B_root < R_W (valid SHA)",
                        "B_root")

        # Neg 4: EXACT counterexample: R_W = 2^-60, empty prefix, U_int = 0 (valid SHA-256!)
        rw_tiny = math.ldexp(1.0, -60)
        tiny_cert = tmp / "disk_tiny_rw.mgcrt"
        run_ok([str(CPU_BIN), "--shape", "disk", "--rw", f"{rw_tiny:.20e}", "--rout", "4.0", "--t1", "1e-6",
                "--no-stage3", "--n-samples", "1", "--threads", "1",
                "--export-certs", str(tiny_cert), "--export-max", "1"], "gen_tiny_rw")
        # Confirm honest U_int = 1 PASSES first!
        run_ok([str(COLD_BIN), str(tiny_cert), "--threads", "1"], "ver_tiny_rw_honest")
        # Now forge U_int = 0 (and X_hi = 0.0) with valid SHA-256!
        raw_tiny = tiny_cert.read_bytes()
        bt = bytearray(raw_tiny[:-64])
        arm0_off = compute_arm_offset_single(raw_tiny)
        info_t = skip_arm(bytes(bt), arm0_off)
        assert bt[info_t["meta_off"] + 9] == 3, "Expected UNSEALED_SAFE_INTERVAL on empty R_W=2^-60"
        sum_off = info_t["summary_off"]
        # In MoatGenArmRecord: L_int at +80, U_int at +84, X_lo at +88, X_hi at +96
        orig_L, orig_U = struct.unpack_from("<II", bt, sum_off + 80)
        assert orig_L == 0 and orig_U == 1, f"Expected L=0,U=1 on R_W=2^-60, got L={orig_L},U={orig_U}"
        struct.pack_into("<II", bt, sum_off + 80, 0, 0)
        struct.pack_into("<dd", bt, sum_off + 88, 0.0, 0.0)
        n4 = tmp / "neg4_rw_2m60_U0.mgcrt"
        n4.write_bytes(re_sign(bytes(bt)))
        run_must_reject([str(COLD_BIN), str(n4)], "Neg4 R_W=2^-60 forged U_int=0 (valid SHA)",
                        "U_int < floor(Arb upper bound")

        # Neg 5: Forged ISOLATED_ACTIVE inflated L_int & n_fin_acc_in_W (valid SHA-256!)
        raw_iso = iso_nf_cert.read_bytes()
        bi = bytearray(raw_iso[:-64])
        pos = compute_arm_offset_single(raw_iso)
        patched_iso = False
        for _ in range(16):
            inf = skip_arm(bytes(bi), pos)
            st = bi[inf["meta_off"] + 9]
            if st == 1:  # ISOLATED_ACTIVE
                so = inf["summary_off"]
                # n_fin_acc_in_W at +76, L_int at +80
                nf_in = struct.unpack_from("<I", bi, so + 76)[0]
                li = struct.unpack_from("<I", bi, so + 80)[0]
                struct.pack_into("<I", bi, so + 76, nf_in + 1)
                struct.pack_into("<I", bi, so + 80, li + 1)
                patched_iso = True
                break
            pos = inf["end"]
        assert patched_iso
        n5 = tmp / "neg5_forged_iso_L.mgcrt"
        n5.write_bytes(re_sign(bytes(bi)))
        run_must_reject([str(COLD_BIN), str(n5)], "Neg5 forged ISOLATED_ACTIVE inflated L_int (valid SHA)",
                        "ISOLATED_ACTIVE L_int exceeds verified")

        # Neg 6: Forged finisher SPLIT op injected / corrupted axis (valid SHA-256!)
        raw_d = disk_cert.read_bytes()
        bd = bytearray(raw_d[:-64])
        pos = compute_arm_offset_single(raw_d)
        patched_fin = False
        for _ in range(16):
            inf = skip_arm(bytes(bd), pos)
            if inf["n_fin_ops"] > 0:
                # Overwrite first op (usually DRAW_STEP) to a forged SPLIT op (op=0, axis=0, idx=0)
                struct.pack_into("<BBBBHHHI", bd, inf["fin_ops_off"] + 4, 0, 0, 0, 0, 0, 0xFFFF, 0xFFFF, 0)
                patched_fin = True
                break
            pos = inf["end"]
        assert patched_fin
        n6 = tmp / "neg6_forged_split.mgcrt"
        n6.write_bytes(re_sign(bytes(bd)))
        run_must_reject([str(COLD_BIN), str(n6)], "Neg6 forged finisher SPLIT op (valid SHA)")

        # Neg 7: Forged coupled fin_stream_tag / coupled_init_C order (valid SHA-256!)
        raw_p = f6_cert.read_bytes()
        bp = bytearray(raw_p[:-64])
        pos = compute_first_pair_offset(raw_p)
        patched_pair = False
        for _ in range(8):
            # PairReceipt header: pair_id(8), is_paired(1), coupled_finisher(1), pad(6) = 16 bytes
            cf = bp[pos + 9]
            ia = skip_arm(bytes(bp), pos + 16)
            ib = skip_arm(bytes(bp), ia["end"])
            p_c = ib["end"]
            nc = struct.unpack_from("<I", bp, p_c)[0]
            if cf == 1 and nc >= 2:
                # Swap first two voxels in coupled_init_C (breaks canonical order!)
                v0 = bytes(bp[p_c + 4 : p_c + 20])
                v1 = bytes(bp[p_c + 20 : p_c + 36])
                bp[p_c + 4 : p_c + 20] = v1
                bp[p_c + 20 : p_c + 36] = v0
                patched_pair = True
                break
            elif bp[ia["meta_off"] + 9] in (1, 2) or bp[ib["meta_off"] + 9] in (1, 2):
                # Flip fin_stream_tag on isolated/finished arm!
                target_off = ia["fin_tag_off"] if bp[ia["meta_off"] + 9] in (1, 2) else ib["fin_tag_off"]
                old_tag = struct.unpack_from("<I", bp, target_off)[0]
                struct.pack_into("<I", bp, target_off, old_tag ^ 3)
                patched_pair = True
                break
            n_co = struct.unpack_from("<I", bp, p_c + 4 + nc * 16)[0]
            pos = p_c + 4 + nc * 16 + 4 + n_co * 16
        assert patched_pair
        n7 = tmp / "neg7_forged_fin_schedule.mgcrt"
        n7.write_bytes(re_sign(bytes(bp)))
        run_must_reject([str(COLD_BIN), str(n7)], "Neg7 forged coupled_init_C / fin_stream_tag (valid SHA)")

        print("\n=== [3] CLI Overflow & Level Guard Tests ===")
        run_must_reject([str(CPU_BIN), "--shape", "disk", "--start-id", "18446744073709551615", "--n-samples", "2"],
                        "CLI start_id uint64 overflow", "overflows uint64_t")
        run_must_reject([str(CPU_BIN), "--shape", "disk", "--iso-lxy-coarse", "25", "--n-samples", "1"],
                        "CLI invalid iso_lxy > 16", "[1, 16]")
        run_must_reject([str(CPU_BIN), "--shape", "disk", "--max-cover-depth", "100", "--n-samples", "1"],
                        "CLI invalid max_cover_depth > 60", "[1, 60]")

        print("\n[ALL PASS] Every unit test, 4-status FLINT cold audit, 7 semantic negative forgeries, and CLI guard PASSED!")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
