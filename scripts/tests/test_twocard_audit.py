import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

AUDIT = Path(__file__).resolve().parents[1] / "twocard_audit.py"

def run_audit(kind, text):
    return subprocess.run(
        [sys.executable, str(AUDIT), "--kind", kind],
        input=text, text=True, capture_output=True)

def run_cli(args, text):
    return subprocess.run(
        [sys.executable, str(AUDIT), *args],
        input=text, text=True, capture_output=True)

class AuditTest(unittest.TestCase):
    def test_llama_both_cards(self):
        text = ("load_tensors: layer   0 assigned to device CUDA0, is_swa = 0\n"
                "load_tensors: layer  15 assigned to device CUDA1, is_swa = 0\n")
        self.assertEqual(run_audit("llama", text).returncode, 0)

    def test_llama_one_card_fails(self):
        text = "load_tensors: layer   0 assigned to device CUDA0, is_swa = 0\n"
        self.assertNotEqual(run_audit("llama", text).returncode, 0)

    def test_qwen4_forward_complete_passes(self):
        text = "[qwen4] two-card forward complete: 2 cards\n"
        self.assertEqual(run_audit("tinycoder", text).returncode, 0)

    def test_muse_forward_complete_passes(self):
        text = "[musegpu] two-card forward complete: card 0 layers [0,26), card 1 layers [26,52)\n"
        self.assertEqual(run_audit("tinycoder", text).returncode, 0)

    def test_placement_without_completed_forward_fails(self):
        text = ("[qwen4] ep: 2-card split active (card 0 = device 0, cards 1..1 = devices 1..1)\n"
                "[qwen4] token layer split active: 2 cards, card 0 layers [0,22)\n"
                "[musegpu] two-card split active: card 0 layers [0,26), card 1 layers [26,52)\n")
        self.assertNotEqual(run_audit("tinycoder", text).returncode, 0)

    def test_single_card_fallback_fails(self):
        text = "[qwen4] ep: TINYCODER_GPUS=2 needs 2 devices, found 1; staying single-card\n"
        self.assertNotEqual(run_audit("tinycoder", text).returncode, 0)

    def test_success_then_fallback_fails(self):
        text = ("[musegpu] two-card forward complete: card 0 layers [0,26), card 1 layers [26,52)\n"
                "[musegpu] split failed, single-card fallback: test\n")
        self.assertNotEqual(run_audit("tinycoder", text).returncode, 0)

    def test_pipeline_forward_complete_passes(self):
        text = ("[pipeline] two-card forward complete: 2 cards, "
                "card 0 layers [0,14), card 1 layers [14,28)\n")
        self.assertEqual(run_audit("tinycoder", text).returncode, 0)

    def test_pipeline_forward_line_requires_two_cards(self):
        text = ("[pipeline] two-card forward complete: 1 cards, "
                "card 0 layers [0,14), card 1 layers [14,28)\n")
        self.assertNotEqual(run_audit("tinycoder", text).returncode, 0)

    def test_pipeline_empty_card0_range_fails(self):
        text = ("[pipeline] two-card forward complete: 2 cards, "
                "card 0 layers [0,0), card 1 layers [0,28)\n")
        self.assertNotEqual(run_audit("tinycoder", text).returncode, 0)

    def test_pipeline_empty_card1_range_fails(self):
        text = ("[pipeline] two-card forward complete: 2 cards, "
                "card 0 layers [0,14), card 1 layers [14,14)\n")
        self.assertNotEqual(run_audit("tinycoder", text).returncode, 0)

    def test_pipeline_non_contiguous_ranges_fail(self):
        text = ("[pipeline] two-card forward complete: 2 cards, "
                "card 0 layers [0,14), card 1 layers [15,28)\n")
        self.assertNotEqual(run_audit("tinycoder", text).returncode, 0)

    def test_pipeline_card0_must_start_at_zero(self):
        text = ("[pipeline] two-card forward complete: 2 cards, "
                "card 0 layers [1,14), card 1 layers [14,28)\n")
        self.assertNotEqual(run_audit("tinycoder", text).returncode, 0)

    def test_pipeline_success_then_fallback_fails(self):
        text = ("[pipeline] two-card forward complete: 2 cards, "
                "card 0 layers [0,14), card 1 layers [14,28)\n"
                "[pipeline] split failed, single-card fallback: test\n")
        self.assertNotEqual(run_audit("tinycoder", text).returncode, 0)

    def test_pipeline_setup_without_completed_forward_fails(self):
        text = ("[pipeline] two-card stage build: cards=2, "
                "card 0 layers [0,14), card 1 layers [14,28)\n")
        self.assertNotEqual(run_audit("tinycoder", text).returncode, 0)

    def test_exl3_both_cards(self):
        text = "TWOCARD exl3 device=0 bytes=4000000000\nTWOCARD exl3 device=1 bytes=4000000000\n"
        self.assertEqual(run_audit("exl3", text).returncode, 0)

    def test_exl3_one_card_fails(self):
        text = "TWOCARD exl3 device=0 bytes=4000000000\nTWOCARD exl3 device=1 bytes=0\n"
        self.assertNotEqual(run_audit("exl3", text).returncode, 0)

    def test_log_file_is_read_instead_of_stdin(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "process.log"
            log.write_text("[qwen4] two-card forward complete: 2 cards\n",
                           encoding="utf-8")
            result = run_cli(["--kind", "tinycoder", "--log", str(log)],
                             "single-card text\n")
            self.assertEqual(result.returncode, 0)

    def test_missing_kind_is_usage_error(self):
        self.assertEqual(run_cli([], "").returncode, 2)

    def test_unknown_kind_is_usage_error(self):
        self.assertEqual(run_cli(["--kind", "nope"], "").returncode, 2)

    def test_missing_log_file_is_usage_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.log"
            result = run_cli(["--kind", "llama", "--log", str(missing)], "")
            self.assertEqual(result.returncode, 2)

    def test_passing_summary_names_kind(self):
        text = ("load_tensors: layer   0 assigned to device CUDA0, is_swa = 0\n"
                "load_tensors: layer  15 assigned to device CUDA1, is_swa = 0\n")
        result = run_audit("llama", text)
        self.assertIn("twocard audit", result.stdout)
        self.assertIn("kind=llama", result.stdout)

    def test_success_prints_proof_lines(self):
        text = ("load_tensors: layer   0 assigned to device CUDA0, is_swa = 0\n"
                "load_tensors: layer  15 assigned to device CUDA1, is_swa = 0\n")
        result = run_audit("llama", text)
        self.assertIn("load_tensors: layer   0 assigned to device CUDA0, is_swa = 0",
                      result.stdout)
        self.assertIn("load_tensors: layer  15 assigned to device CUDA1, is_swa = 0",
                      result.stdout)

    def test_failure_prints_reason(self):
        text = "load_tensors: layer   0 assigned to device CUDA0, is_swa = 0\n"
        result = run_audit("llama", text)
        self.assertIn("reason:", result.stdout)

    def test_llama_two_layers_on_one_device_fails(self):
        text = ("load_tensors: layer   0 assigned to device CUDA0, is_swa = 0\n"
                "load_tensors: layer  15 assigned to device CUDA0, is_swa = 0\n")
        self.assertNotEqual(run_audit("llama", text).returncode, 0)

    def test_qwen4_forward_line_requires_two_cards(self):
        text = "[qwen4] two-card forward complete: 1 cards\n"
        self.assertNotEqual(run_audit("tinycoder", text).returncode, 0)

    def test_exl3_missing_device_fails(self):
        text = "TWOCARD exl3 device=0 bytes=4000000000\n"
        self.assertNotEqual(run_audit("exl3", text).returncode, 0)

    def test_exl3_trailing_zero_fails(self):
        text = ("TWOCARD exl3 device=0 bytes=4000000000\n"
                "TWOCARD exl3 device=1 bytes=4000000000\n"
                "TWOCARD exl3 device=1 bytes=0\n")
        self.assertNotEqual(run_audit("exl3", text).returncode, 0)

    def test_llama_missing_proof_exits_one(self):
        text = "load_tensors: layer   0 assigned to device CUDA0, is_swa = 0\n"
        self.assertEqual(run_audit("llama", text).returncode, 1)

    def test_tinycoder_fallback_exits_one(self):
        text = "[qwen4] ep: TINYCODER_GPUS=2 needs 2 devices, found 1; staying single-card\n"
        self.assertEqual(run_audit("tinycoder", text).returncode, 1)

    def test_exl3_missing_proof_exits_one(self):
        text = "TWOCARD exl3 device=0 bytes=4000000000\nTWOCARD exl3 device=1 bytes=0\n"
        self.assertEqual(run_audit("exl3", text).returncode, 1)

if __name__ == "__main__":
    unittest.main()
