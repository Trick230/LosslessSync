"""launcher/ and the packaged layout."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from launcher import common, gpu, stems, venv, window
from losslesssync.stretch import native

from . import ROOT


class Setup(unittest.TestCase):
    def test_here_unless_asked(self):
        with mock.patch.object(common, "LOCAL", os.path.join(tempfile.gettempdir(), "lls-none")):
            self.assertEqual(common.mode(), "pc")

    def test_compiled_files_kept(self):
        """A terminal that turns them off would make every separation start 3 s later."""
        with mock.patch.dict(os.environ, {"PYTHONDONTWRITEBYTECODE": "1"}):
            self.assertNotIn("PYTHONDONTWRITEBYTECODE", common.run_env())

    def test_torch_named(self):
        with mock.patch.dict(os.environ, {"LLS_TORCH": "cu130"}):
            self.assertEqual(gpu.torch_variant()[0], "cu130")

    def test_torch_without_nvidia_smi(self):
        with tempfile.TemporaryDirectory() as d:
            version = os.path.join(d, "version")
            with open(version, "w") as f:
                f.write("NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  595.45.04  Release Build\n")
            with mock.patch.dict(os.environ, {"LLS_TORCH": ""}), mock.patch.object(gpu, "PLAT", "linux-x64"), \
                    mock.patch.object(gpu.shutil, "which", return_value=None), \
                    mock.patch.object(gpu, "NVIDIA_VERSION", (version,)):
                for dev, want in (("2882", "cu132"), ("1b80", "cu126")):
                    self.assertEqual(gpu.torch_variant([("nvidia", dev, "")])[0], want)

    def test_macos_stems(self):
        with mock.patch.dict(os.environ, {"LLS_TORCH": ""}), mock.patch.object(gpu, "PLAT", "macos-arm64"):
            self.assertEqual(gpu.torch_variant()[0], "mps")
        with mock.patch.object(stems, "PLAT", "macos-x64"), mock.patch.object(stems, "uv") as uv:
            with self.assertRaisesRegex(common.Fail, "Intel Macs"):
                stems.setup_stems(False)
        uv.assert_not_called()

    def test_release_file(self):
        import io
        with mock.patch.object(common.urllib.request, "urlopen", return_value=io.BytesIO(b"abc  x\n")), \
                mock.patch.object(common, "fetch", return_value=b"data") as fetch:
            self.assertEqual(common.release_file("tag", "x"), b"data")
        fetch.assert_called_once_with(common.RELEASES + "/tag/x", "abc")
        with mock.patch.object(common.urllib.request, "urlopen", side_effect=common.urllib.error.URLError("404")):
            self.assertIsNone(common.release_file("tag", "x"))


class NoSetup(unittest.TestCase):
    """LLS_NO_SETUP: launcher/venv.py ensure() reports what needs repair and never repairs it."""

    def run_ensure(self, env, stale):
        repairs = []
        with mock.patch.dict(os.environ, env), \
                mock.patch.object(venv, "root_stamp", return_value="elsewhere" if stale else venv.LOCAL), \
                mock.patch.object(venv, "venv_fresh", return_value=not stale), \
                mock.patch.object(venv, "has_rubberband", return_value=not stale), \
                mock.patch.object(venv, "relocate", side_effect=lambda: repairs.append("relocate")), \
                mock.patch.object(venv, "setup_venv", side_effect=lambda: repairs.append("venv")), \
                mock.patch.object(venv, "setup_ffmpeg", side_effect=lambda: repairs.append("ffmpeg")), \
                mock.patch("sys.stderr", new_callable=__import__("io").StringIO) as err:
            code = None
            try:
                venv.ensure()
            except SystemExit as e:
                code = e.code
        return code, repairs, err.getvalue()

    def test_passive_probe_never_repairs(self):
        code, repairs, err = self.run_ensure({"LLS_NO_SETUP": "1"}, stale=True)
        self.assertEqual((code, repairs), (1, []))
        self.assertEqual(len(err.strip().splitlines()), 1)
        code, repairs, _ = self.run_ensure({"LLS_NO_SETUP": "1"}, stale=False)
        self.assertEqual((code, repairs), (None, []))

    def test_without_it_the_repair_happens(self):
        env = {k: v for k, v in os.environ.items() if k != "LLS_NO_SETUP"}
        with mock.patch.dict(os.environ, env, clear=True):
            code, repairs, _ = self.run_ensure({}, stale=True)
        self.assertEqual((code, repairs), (None, ["relocate", "venv", "ffmpeg"]))


class Packaged(unittest.TestCase):
    def test_a_package_keeps_its_data_outside(self):
        code = "import losslesssync as s; print(s.PACKAGED, s.LLS, s.BIN, s.venv_python('venv'), sep='\\n')"
        with tempfile.TemporaryDirectory() as d:
            d = os.path.realpath(d)   # macOS: /var is a link to /private/var
            os.makedirs(os.path.join(d, "src", "losslesssync"))
            shutil.copy(os.path.join(ROOT, "src", "losslesssync", "__init__.py"),
                        os.path.join(d, "src", "losslesssync"))

            def ask(**env):
                base = {k: v for k, v in os.environ.items() if k not in ("LLS_HOME", "XDG_DATA_HOME")}
                r = subprocess.run([sys.executable, "-B", "-c", code], cwd=d,
                                   env={**base, "PYTHONPATH": os.path.join(d, "src"), **env},
                                   capture_output=True, text=True, check=True)
                return r.stdout.splitlines()

            self.assertEqual(ask()[:2], ["False", os.path.join(d, ".lls")])
            os.mkdir(os.path.join(d, "bundle"))
            home, shared = os.path.join(d, "home"), os.path.join(d, "xdg")
            packaged, data, bin_, py = ask(LLS_HOME=home, XDG_DATA_HOME=shared)
            self.assertEqual((packaged, data, bin_), ("True", home, os.path.join(d, "bundle", "bin")))
            self.assertEqual(py, os.path.join(d, "bundle", "python", "bin", "python3.14"))
            self.assertEqual(ask(XDG_DATA_HOME=shared)[1], os.path.join(shared, "losslesssync"))
            fallback = os.path.join(os.path.expanduser("~/.local/share"), "losslesssync")
            self.assertEqual(ask(XDG_DATA_HOME="relative")[1], fallback)

    def test_old_software_vulkan_is_left_out(self):
        with tempfile.TemporaryDirectory() as d:
            def driver(name, version):
                with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                    json.dump({"ICD": {"api_version": version, "library_path": "x.so"}}, f)
                return os.path.join(d, name)
            self.assertIsNone(window.vulkan_drivers([d, os.path.join(d, "missing")]))
            driver("lvp_icd.x86_64.json", "1.3.255")
            self.assertEqual(window.vulkan_drivers([d]), "/nonexistent")
            radeon = driver("radeon_icd.x86_64.json", "1.3.255")
            self.assertEqual(window.vulkan_drivers([d]), radeon)
            driver("lvp_icd.x86_64.json", "1.4.305")
            self.assertIsNone(window.vulkan_drivers([d]))

    def test_native_v3_only_where_the_cpu_runs_it(self):
        with tempfile.TemporaryDirectory() as d:
            base, v3 = os.path.join(d, native._EXE), os.path.join(d, "lls-dsp-v3")
            for p in (base, v3):
                open(p, "wb").close()
            with mock.patch.object(native, "PACKAGED", True), mock.patch.object(native, "BIN", d), \
                    mock.patch.dict(os.environ, {"LOSSLESSSYNC_DSP": ""}):
                for level, want in (("x86-64-v3", v3), ("generic", base)):
                    with mock.patch.object(native, "_cpu_level", return_value=level), \
                            mock.patch.object(native, "LOCAL", d), mock.patch.object(native, "ROOT", d):
                        self.assertEqual(native.dsp.__wrapped__(), want)
