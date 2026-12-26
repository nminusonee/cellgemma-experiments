"""Unit tests for benchmarks/stage_io.py hardened Stage-A/B IO & provenance utilities."""
from __future__ import annotations

import gzip
import io
import json
import os
import subprocess
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import numpy as np

from benchmarks.stage_io import (
    atomic_savez_compressed,
    atomic_write_text,
    build_stage_a_provenance,
    fetch_with_retry,
    load_tx2gene,
    parse_delimited_sum_duplicates,
    sha256_file,
    validate_tx2gene_mapping,
    verify_stage_b_envelope,
)


class _DummyHTTPResp(io.BytesIO):
    def __enter__(self) -> _DummyHTTPResp:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class TestStageIO(unittest.TestCase):
    def test_atomic_write_text_and_cleanup_on_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "sub" / "manifest.json"
            out = atomic_write_text(target, '{"ok": true}\n')
            self.assertEqual(out, target)
            self.assertEqual(target.read_text(encoding="utf-8"), '{"ok": true}\n')
            self.assertEqual([p.name for p in target.parent.iterdir()], ["manifest.json"])

            with mock.patch("benchmarks.stage_io.os.replace", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    atomic_write_text(target, "corrupted")
            self.assertEqual(target.read_text(encoding="utf-8"), '{"ok": true}\n')
            self.assertEqual([p.name for p in target.parent.iterdir()], ["manifest.json"])

    def test_atomic_savez_compressed_and_cleanup_on_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "bundle.npz"
            arr = np.array([1.0, 2.5, 3.0], dtype=np.float64)
            atomic_savez_compressed(target, vec=arr)
            with np.load(target, allow_pickle=False) as z:
                np.testing.assert_allclose(z["vec"], arr)
            self.assertEqual([p.name for p in target.parent.iterdir()], ["bundle.npz"])

            with mock.patch("benchmarks.stage_io.os.replace", side_effect=OSError("replace fail")):
                with self.assertRaises(OSError):
                    atomic_savez_compressed(target, vec=np.array([9.0]))
            self.assertEqual([p.name for p in target.parent.iterdir()], ["bundle.npz"])

    def test_fetch_with_retry_backoff_sha_and_part_cleanup(self) -> None:
        payload = b"GENE\tS1\nIFNG\t10\n"
        import hashlib

        good_sha = hashlib.sha256(payload).hexdigest()

        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "raw.tsv"
            sleeps: list[float] = []
            attempts = {"n": 0}

            def fake_urlopen(req: object, timeout: int = 90) -> _DummyHTTPResp:
                attempts["n"] += 1
                if attempts["n"] < 3:
                    raise urllib.error.URLError("transient")
                return _DummyHTTPResp(payload)

            with (
                mock.patch("benchmarks.stage_io.urllib.request.urlopen", side_effect=fake_urlopen),
                mock.patch("benchmarks.stage_io.time.sleep", side_effect=lambda s: sleeps.append(s)),
            ):
                got_path, got_sha = fetch_with_retry(
                    "https://example.org/raw.tsv",
                    dest,
                    expected_sha256=good_sha,
                    max_retries=3,
                )

            self.assertEqual(got_path, dest)
            self.assertEqual(got_sha, good_sha)
            self.assertEqual(sleeps, [1.0, 2.0])
            self.assertEqual([p.name for p in dest.parent.iterdir()], ["raw.tsv"])

            # Cache hit skips network
            with mock.patch("benchmarks.stage_io.urllib.request.urlopen", side_effect=AssertionError("should not fetch")):
                p2, s2 = fetch_with_retry("https://example.org/raw.tsv", dest, expected_sha256=good_sha)
                self.assertEqual((p2, s2), (dest, good_sha))

            # Existing file hash mismatch fails closed
            with self.assertRaises(RuntimeError):
                fetch_with_retry("https://example.org/raw.tsv", dest, expected_sha256="0" * 64)

            # Downloaded SHA mismatch fails closed and cleans up .part
            bad_dest = Path(td) / "bad.tsv"
            with mock.patch(
                "benchmarks.stage_io.urllib.request.urlopen",
                return_value=_DummyHTTPResp(b"tampered"),
            ):
                with self.assertRaises(RuntimeError):
                    fetch_with_retry("https://example.org/bad.tsv", bad_dest, expected_sha256=good_sha)
            self.assertFalse(bad_dest.exists())
            self.assertFalse((Path(td) / "bad.tsv.part").exists())

            # Exhausted retries cleans up .part
            fail_dest = Path(td) / "fail.tsv"
            with (
                mock.patch(
                    "benchmarks.stage_io.urllib.request.urlopen",
                    side_effect=urllib.error.URLError("down"),
                ),
                mock.patch("benchmarks.stage_io.time.sleep"),
            ):
                with self.assertRaises(urllib.error.URLError):
                    fetch_with_retry("https://example.org/fail.tsv", fail_dest, max_retries=2)
            self.assertFalse((Path(td) / "fail.tsv.part").exists())

    def test_load_tx2gene_dual_keys_precedence_and_empty_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "tx2gene.tsv"
            p.write_text(
                "# comment\n"
                "enst000001.2\tcd247\n"
                "ENST000002.1\tIL3\n"
                "ENST000002.2\tIL3\n"
                "ENST000003\tEXACT_UNVER\n"
                "ENST000003.4\tVER_OVERRIDE\n",
                encoding="utf-8",
            )
            m = load_tx2gene(p)
            self.assertEqual(m["ENST000001.2"], "CD247")
            self.assertEqual(m["ENST000001"], "CD247")
            self.assertEqual(m["ENST000002.1"], "IL3")
            self.assertEqual(m["ENST000002.2"], "IL3")
            self.assertEqual(m["ENST000002"], "IL3")
            # Explicit unversioned entry preserved, versioned entry exact-matched
            self.assertEqual(m["ENST000003"], "EXACT_UNVER")
            self.assertEqual(m["ENST000003.4"], "VER_OVERRIDE")

            # Gzipped support
            gz = Path(td) / "tx2gene.tsv.gz"
            with gzip.open(gz, "wt", encoding="utf-8") as fh:
                fh.write("ENST000009.1\tIFNG\n")
            m_gz = load_tx2gene(gz)
            self.assertEqual(m_gz["ENST000009.1"], "IFNG")
            self.assertEqual(m_gz["ENST000009"], "IFNG")

            # Empty mapping raises ValueError
            empty = Path(td) / "empty.tsv"
            empty.write_text("# header only\nENST000001\tNA\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_tx2gene(empty)

    def test_validate_tx2gene_mapping_fail_closed(self) -> None:
        markers = ["cd3d", "CD3E", "CD3G", "CD247", "B2M", "ICAM1", "IFNG"]
        frac = validate_tx2gene_mapping(91.0, 100.0, markers)
        self.assertAlmostEqual(frac, 0.91)

        with self.assertRaises(ValueError):
            validate_tx2gene_mapping(89.9, 100.0, markers)
        with self.assertRaises(ValueError):
            validate_tx2gene_mapping(10.0, 0.0, markers)
        with self.assertRaises(ValueError):
            validate_tx2gene_mapping(95.0, 100.0, ["CD3D", "CD3E", "CD3G", "B2M", "ICAM1"])

    def test_build_stage_a_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            script = root / "stage_a.py"
            script.write_text("print('hi')\n", encoding="utf-8")
            prior = root / "nested" / "p16_human.npz"
            prior.parent.mkdir()
            prior.write_bytes(b"npzdata")
            tx2g = root / "tx2gene.tsv"
            tx2g.write_text("ENST1.1\tIFNG\n", encoding="utf-8")

            def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                if cmd[:2] == ["git", "rev-parse"]:
                    return subprocess.CompletedProcess(cmd, 0, stdout="deadbeef1234\n", stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with mock.patch("benchmarks.stage_io.subprocess.run", side_effect=fake_run):
                prov = build_stage_a_provenance(
                    root,
                    script,
                    {"abs_key_should_not_leak": prior},
                    tx2gene_path=tx2g,
                )

            self.assertEqual(prov["git_commit"], "deadbeef1234")
            self.assertFalse(prov["git_dirty"])
            self.assertEqual(prov["code_sha256"], sha256_file(script))
            self.assertEqual(prov["prior_sha256"], {"p16_human.npz": sha256_file(prior)})
            self.assertEqual(prov["tx2gene_sha256"], sha256_file(tx2g))

            def fake_dirty(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                if cmd[:2] == ["git", "rev-parse"]:
                    return subprocess.CompletedProcess(cmd, 0, stdout="deadbeef1234\n", stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout=" M dirty.py\n", stderr="")

            with mock.patch("benchmarks.stage_io.subprocess.run", side_effect=fake_dirty):
                with self.assertRaises(RuntimeError):
                    build_stage_a_provenance(root, script, {"p": prior})
                prov_dirty = build_stage_a_provenance(root, script, {"p": prior}, allow_dirty=True)
                self.assertTrue(prov_dirty["git_dirty"])

    def test_verify_stage_b_envelope_and_path_traversal_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bdir = root / "bundles"
            bdir.mkdir()
            raw = root / "raw.txt.gz"
            raw.write_bytes(b"rawbytes")
            npz = bdir / "arm1.npz"
            atomic_savez_compressed(npz, pred=np.array([1.0, 2.0]))

            manifest_data = {
                "raw_sha256": sha256_file(raw),
                "bundles": {
                    "arm1": {
                        "npz": "arm1.npz",
                        "sha256": sha256_file(npz),
                    }
                },
            }
            mpath = root / "manifest.json"
            atomic_write_text(mpath, json.dumps(manifest_data))
            msha = sha256_file(mpath)

            manifest, bundles = verify_stage_b_envelope(mpath, msha, bdir, raw)
            self.assertEqual(manifest["raw_sha256"], sha256_file(raw))
            np.testing.assert_allclose(bundles["arm1"]["pred"], [1.0, 2.0])

            # Multi-raw mapping support
            raw2 = root / "raw2.txt.gz"
            raw2.write_bytes(b"raw2bytes")
            mpath_multi = root / "manifest_multi.json"
            atomic_write_text(
                mpath_multi,
                json.dumps(
                    {
                        "raw_sha256": {"r1": sha256_file(raw), "r2": sha256_file(raw2)},
                        "bundles": manifest_data["bundles"],
                    }
                ),
            )
            _, b_multi = verify_stage_b_envelope(
                mpath_multi, sha256_file(mpath_multi), bdir, {"r1": raw, "r2": raw2}
            )
            self.assertIn("arm1", b_multi)

            # Wrong manifest SHA-256
            with self.assertRaises(RuntimeError):
                verify_stage_b_envelope(mpath, "f" * 64, bdir, raw)

            # Wrong raw SHA-256
            bad_raw = root / "bad_raw.txt.gz"
            bad_raw.write_bytes(b"tampered")
            with self.assertRaises(RuntimeError):
                verify_stage_b_envelope(mpath, msha, bdir, bad_raw)

            # Wrong bundle SHA-256
            bad_m = root / "bad_bsha.json"
            atomic_write_text(
                bad_m,
                json.dumps(
                    {
                        "raw_sha256": sha256_file(raw),
                        "bundles": {"arm1": {"npz": "arm1.npz", "sha256": "0" * 64}},
                    }
                ),
            )
            with self.assertRaises(RuntimeError):
                verify_stage_b_envelope(bad_m, sha256_file(bad_m), bdir, raw)

            # Path traversal attempts must raise ValueError
            evil_npz = root / "evil.npz"
            atomic_savez_compressed(evil_npz, pred=np.array([9.0]))
            for bad_name in ("../evil.npz", "..\\evil.npz", "sub/arm1.npz", "C:arm1.npz", os.path.abspath(str(evil_npz))):
                with self.subTest(bad_name=bad_name):
                    trav_m = root / "trav.json"
                    atomic_write_text(
                        trav_m,
                        json.dumps(
                            {
                                "raw_sha256": sha256_file(raw),
                                "bundles": {"arm1": {"npz": bad_name, "sha256": sha256_file(evil_npz)}},
                            }
                        ),
                    )
                    with self.assertRaises(ValueError):
                        verify_stage_b_envelope(trav_m, sha256_file(trav_m), bdir, raw)

    def test_parse_delimited_sum_duplicates_and_fail_closed_checks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "counts.csv"
            csv_path.write_text(
                "Gene,S1,S2,Outcome\n"
                "tp53,10.0,20.0,999.0\n"
                "TP53,5.5,2.5,888.0\n"
                "ifng,3.0,4.0,777.0\n",
                encoding="utf-8",
            )
            genes, mat = parse_delimited_sum_duplicates(
                csv_path,
                gene_col_name="Gene",
                selected_cols=["S2", "S1"],
            )
            self.assertEqual(genes, ["IFNG", "TP53"])
            self.assertEqual(mat.shape, (2, 2))
            # S2 is row 0, S1 is row 1; TP53 summed: S2=22.5, S1=15.5 (NOT averaged!)
            np.testing.assert_allclose(mat[:, 0], [4.0, 3.0])
            np.testing.assert_allclose(mat[:, 1], [22.5, 15.5])

            # Gzipped R write.table format (header has N cols, rows have N+1 with rowname at col 0)
            r_gz = Path(td) / "r_table.tsv.gz"
            with gzip.open(r_gz, "wt", encoding="utf-8") as fh:
                fh.write("S1\tS2\n")
                fh.write("cd3d\t1.0\t2.0\n")
                fh.write("CD3D\t3.0\t4.0\n")
            g_r, m_r = parse_delimited_sum_duplicates(
                r_gz, gene_col_name=None, selected_cols=["S1", "S2"], delimiter="\t"
            )
            self.assertEqual(g_r, ["CD3D"])
            np.testing.assert_allclose(m_r[:, 0], [4.0, 6.0])

            # Missing or duplicate selected_cols
            with self.assertRaises(ValueError):
                parse_delimited_sum_duplicates(csv_path, gene_col_name="Gene", selected_cols=["S1", "MISSING"])
            with self.assertRaises(ValueError):
                parse_delimited_sum_duplicates(csv_path, gene_col_name="Gene", selected_cols=["S1", "S1"])

            dup_hdr = Path(td) / "dup_hdr.csv"
            dup_hdr.write_text("Gene,S1,S1\nA,1,2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                parse_delimited_sum_duplicates(dup_hdr, gene_col_name="Gene", selected_cols=["S1"])

            # Column count mismatch on data row
            bad_cols = Path(td) / "bad_cols.csv"
            bad_cols.write_text("Gene,S1,S2\nA,1,2\nB,3\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                parse_delimited_sum_duplicates(bad_cols, gene_col_name="Gene", selected_cols=["S1", "S2"])

            # Non-finite values rejected
            for bad_val in ("NaN", "inf", "-inf", "NA", "abc"):
                bad_num = Path(td) / "bad_num.csv"
                bad_num.write_text(f"Gene,S1\nIFNG,{bad_val}\n", encoding="utf-8")
                with self.subTest(bad_val=bad_val):
                    with self.assertRaises(ValueError):
                        parse_delimited_sum_duplicates(bad_num, gene_col_name="Gene", selected_cols=["S1"])


if __name__ == "__main__":
    unittest.main()
