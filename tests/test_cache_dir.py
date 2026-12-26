import os
import unittest
from unittest.mock import patch

from common import DEFAULT_LOCAL_CACHE_DIR, resolve_cache_dir


class CacheDirTests(unittest.TestCase):
    def setUp(self):
        self.home = os.path.join("user", ".cache", "huggingface")
        self.hub = os.path.join(self.home, "hub")
        self.dirs = {self.home, self.hub, DEFAULT_LOCAL_CACHE_DIR}
        for mock in (
            patch.dict(os.environ, {"HOME": "user", "USERPROFILE": "user"}, clear=True),
            patch("os.path.isdir", side_effect=self.dirs.__contains__),
        ):
            mock.start()
            self.addCleanup(mock.stop)

    def test_explicit_path_wins_even_if_new(self):
        os.environ["HF_HOME"] = "configured"
        self.assertEqual(resolve_cache_dir("new-cache"), "new-cache")

    def test_hf_home_with_and_without_hub(self):
        os.environ["HF_HOME"] = "configured"
        self.assertEqual(resolve_cache_dir(), "configured")
        hub = os.path.join("configured", "hub")
        self.dirs.add(hub)
        self.assertEqual(resolve_cache_dir(), hub)

    def test_hub_environment_overrides_defaults(self):
        os.environ["HUGGINGFACE_HUB_CACHE"] = "custom"
        self.dirs.add("custom")
        self.assertEqual(resolve_cache_dir(), "custom")

    @patch("os.name", "nt")
    def test_windows_keeps_drive_cache_before_user_cache(self):
        self.assertEqual(resolve_cache_dir(), DEFAULT_LOCAL_CACHE_DIR)
        self.dirs.remove(DEFAULT_LOCAL_CACHE_DIR)
        self.assertEqual(resolve_cache_dir(), self.hub)

    @patch("os.name", "posix")
    def test_linux_uses_home_and_never_the_windows_drive(self):
        self.assertEqual(resolve_cache_dir(), self.hub)
        self.dirs.remove(self.hub)
        self.assertEqual(resolve_cache_dir(), self.home)
        self.dirs.remove(self.home)
        self.assertIsNone(resolve_cache_dir())
