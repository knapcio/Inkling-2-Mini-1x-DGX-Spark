"""Exercise launcher profile isolation using a fake Docker and drafter checksum tool."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[3]


@unittest.skipUnless(Path('/proc/meminfo').exists(), 'launcher requires Linux')
class Launcher(unittest.TestCase):
    def launch(self, **settings):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ('bin', 'model', 'draft'):
                (root / name).mkdir()
            for name in ('config.json', 'mtp.safetensors'):
                (root / 'model' / name).touch()
            (root / 'draft/.revision').write_text('4f9088ea66c21f2b99ed657d1941c306b03e84d2')
            capture = root / 'argv'
            scripts = {
                'docker': f'#!/bin/sh\n[ "$1" = run ] && printf "%s\\n" "$@" > "{capture}"\nexit 0\n',
                'nohup': '#!/bin/sh\nexit 0\n',
                'sha256sum': '#!/bin/sh\ncat >/dev/null\nexit 0\n',
            }
            for name, body in scripts.items():
                path = root / 'bin' / name
                path.write_text(body)
                path.chmod(0o755)
            env = dict(PATH=str(root / 'bin') + ':' + os.environ['PATH'], HOME=temporary,
                       MODEL_DIR=str(root / 'model'), DFLASH2_DIR=str(root / 'draft'),
                       CACHE_DIR=temporary, MIN_AVAIL_GIB='-100', **settings)
            result = subprocess.run(['bash', str(REPO / 'scripts/launch.sh'), 'up'],
                                    env=env, capture_output=True, text=True, timeout=30)
            return result, capture.read_text().splitlines() if capture.exists() else []

    def test_dflash_default_and_explicit_switches(self):
        for settings, value in (({}, '0'), ({'REHIT': '0'}, '0'), ({'REHIT': '1'}, '1')):
            result, argv = self.launch(**settings)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('INKLING_REHIT=' + value, argv)
            self.assertIn('DFLASH', argv)

    def test_dspark_keeps_rehit_inactive(self):
        result, argv = self.launch(SPEC='dspark', REHIT='1')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('INKLING_REHIT=0', argv)
        self.assertIn('DSPARK', argv)

    def test_multimodal_profile_is_retained(self):
        result, argv = self.launch(MM='1')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--enable-multimodal', argv)
        self.assertIn('INKLING_MM_MAX_IMAGE_TOKENS=16384', argv)

    def test_overlay_off_does_not_pass_rehit(self):
        result, argv = self.launch(OVERLAY='0')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any(arg.startswith('INKLING_REHIT=') for arg in argv))

    def test_invalid_or_raw_switch_is_refused(self):
        for settings in ({'REHIT': '2'}, {'SGLANG_ENV': '-e INKLING_REHIT=1'}):
            result, argv = self.launch(**settings)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(argv, [])


if __name__ == '__main__':
    unittest.main()
