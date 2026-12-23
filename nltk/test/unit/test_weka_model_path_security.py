# Natural Language Toolkit: WekaClassifier model-path containment tests
#
# Copyright (C) 2001-2026 NLTK Project
# URL: <https://www.nltk.org/>
# For license information, see LICENSE.TXT

"""GHSA-j456-xh4h-cpf2: WekaClassifier passed a caller-controlled model path to
the weka JVM (``-d`` write on train, ``-l`` read on classify) with no pathsec
validation, a variant of the GHSA-8mgp-746c-j5xp / CVE-2026-81726 model-artifact
containment class weka.py was left out of. These tests drive the real code paths:
the validation runs before any weka/config lookup, so an out-of-root path is
refused with PermissionError even without weka installed, while a legitimate
in-root staged path still passes.

``config_weka`` is replaced by a sentinel so the outcome never depends on
whether the runner happens to have java/weka installed: reaching it means the
model path was handed on towards the JVM, i.e. it was *not* refused."""

import os
from pathlib import Path

import pytest

import nltk.classify.weka as weka
import nltk.pathsec as ps
from nltk.classify.weka import WekaClassifier

OUT_OF_ROOT = [
    "/tmp/outside_sandbox/evil.model",  # absolute, outside any data root
    "/etc/cron.d/evil",  # absolute write to a sensitive dir
    "../../../home/victim/.ssh/authorized_keys",  # relative traversal
    "/home/victim/secret.model",  # absolute read oracle
    "/etc/passwd",  # absolute read of a sensitive file
    "..\\..\\windows\\system32\\x",  # backslash traversal
]

FEATS = [({"a": 1}, "pos"), ({"a": 0}, "neg")]


class _WekaReached(Exception):
    """Raised by the stubbed config_weka: the model path got past validation."""


@pytest.fixture(autouse=True)
def _enforce():
    old = ps.ENFORCE
    ps.ENFORCE = True
    try:
        yield
    finally:
        ps.ENFORCE = old


@pytest.fixture(autouse=True)
def _stub_config_weka(monkeypatch):
    def _reached(*args, **kwargs):
        raise _WekaReached("model path reached the weka/java lookup")

    monkeypatch.setattr(weka, "config_weka", _reached)


@pytest.fixture
def only_root(tmp_path, monkeypatch):
    """A staging dir that is the *only* pathsec data root.

    Everything else under ``tmp_path`` is then genuinely outside the sandbox on
    every platform (macOS/Windows trust the system temp dir, and the test
    conftest trusts pytest's base temp), so escape tests never depend on where
    the OS puts its temp directory.
    """
    root = tmp_path / "root"
    root.mkdir()
    resolved = Path(os.path.realpath(str(root)))
    monkeypatch.setattr(ps, "_get_allowed_roots", lambda: {resolved})
    return root


def _symlink_or_skip(target, link):
    try:
        os.symlink(str(target), str(link))
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")


class TestWekaWriteContainment:
    @pytest.mark.parametrize("path", OUT_OF_ROOT)
    def test_train_refuses_out_of_root_model(self, path):
        # -d write target: refused before config_weka() / java() is reached.
        with pytest.raises((PermissionError, ValueError)):
            WekaClassifier.train(path, FEATS)


class TestWekaReadContainment:
    @pytest.mark.parametrize("path", OUT_OF_ROOT)
    def test_construct_refuses_out_of_root_model(self, path):
        # -l read target is bounded at construction.
        with pytest.raises((PermissionError, ValueError)):
            WekaClassifier(None, path)

    @pytest.mark.parametrize("path", OUT_OF_ROOT)
    def test_classify_rechecks_reassigned_model(self, path):
        # even if _model is swapped after construction, classify re-validates.
        clf = object.__new__(WekaClassifier)
        clf._formatter = None
        clf._model = path
        with pytest.raises((PermissionError, ValueError)):
            clf.classify_many([{"a": 1}])

    @pytest.mark.parametrize("path", OUT_OF_ROOT)
    def test_prob_classify_rechecks_reassigned_model(self, path):
        clf = object.__new__(WekaClassifier)
        clf._formatter = None
        clf._model = path
        with pytest.raises((PermissionError, ValueError)):
            clf.prob_classify_many([{"a": 1}])


class TestWekaSymlinkEscape:
    def test_construct_refuses_symlink_escaping_the_root(self, tmp_path, only_root):
        # a symlink that lives inside a data root but points outside must not be
        # a bypass; the link is resolved before the containment check.
        outside = tmp_path / "secret.model"
        outside.write_bytes(b"")
        link = only_root / "escape.model"
        _symlink_or_skip(outside, link)
        # control: a plain file in the same root is accepted.
        WekaClassifier(None, str(only_root / "plain.model"))
        with pytest.raises((PermissionError, ValueError)):
            WekaClassifier(None, str(link))


class TestWekaWriteSymlinkEscape:
    def test_train_refuses_symlink_write_target_escaping_the_root(
        self, tmp_path, only_root
    ):
        # A -d WRITE target that is an in-root symlink to an outside file must be
        # refused, so weka cannot be steered into overwriting an outside file.
        outside = tmp_path / "outside.model"
        outside.write_bytes(b"")
        link = only_root / "out.model"
        _symlink_or_skip(outside, link)
        with pytest.raises((PermissionError, ValueError)):
            WekaClassifier.train(str(link), FEATS)
        assert outside.read_bytes() == b""


@pytest.mark.skipif(
    os.name != "posix", reason="hardlink hardening is POSIX-only, as in pathsec.open"
)
class TestWekaHardlinkEscape:
    def _hardlink(self, tmp_path, only_root):
        outside = tmp_path / "outside.model"
        outside.write_bytes(b"secret")
        link = only_root / "linked.model"
        try:
            os.link(str(outside), str(link))
        except (OSError, NotImplementedError):
            pytest.skip("hardlinks unavailable")
        return link

    def test_train_refuses_hardlink_write_target(self, tmp_path, only_root):
        # an in-root hardlink has no symlink to resolve, but writing through it
        # would overwrite the outside inode.
        link = self._hardlink(tmp_path, only_root)
        with pytest.raises(PermissionError):
            WekaClassifier.train(str(link), FEATS)

    def test_construct_refuses_hardlink_read_target(self, tmp_path, only_root):
        link = self._hardlink(tmp_path, only_root)
        with pytest.raises(PermissionError):
            WekaClassifier(None, str(link))


SYNTACTICALLY_HOSTILE = [
    "model\x00.bin",  # NUL truncates the path in the JVM's native layer
    "-loadModel",  # option-shaped: would smuggle a second weka flag
    "--outputFormat",  # option-shaped (long form)
    "http://evil.example/model",  # URL, not a local path
    "file:///etc/passwd",  # file URL
]


class TestWekaSyntacticallyHostileModel:
    @pytest.mark.parametrize("path", SYNTACTICALLY_HOSTILE)
    def test_construct_refuses_syntactically_hostile_model(self, path):
        # A NUL/option-shaped/URL model is refused at construction (-l read), by
        # the name checks, before any weka/config lookup.
        with pytest.raises((PermissionError, ValueError)):
            WekaClassifier(None, path)

    @pytest.mark.parametrize("path", SYNTACTICALLY_HOSTILE)
    def test_train_refuses_syntactically_hostile_model(self, path):
        # Same value as a -d write target: refused before config_weka()/java().
        with pytest.raises((PermissionError, ValueError)):
            WekaClassifier.train(path, FEATS)

    @pytest.mark.parametrize(
        "name", ["-loadModel", "--outputFormat", "http://evil.example/model"]
    )
    def test_refused_even_when_cwd_is_a_data_root(self, tmp_path, monkeypatch, name):
        # With the CWD inside a trusted root, the containment check alone would
        # accept an option-shaped name (it resolves to <cwd>/-loadModel) and it
        # never bounds an http URL; the name checks must still refuse both.
        monkeypatch.chdir(tmp_path)
        with pytest.raises(PermissionError):
            WekaClassifier(None, name)
        with pytest.raises(PermissionError):
            WekaClassifier.train(name, FEATS)

    def test_in_root_path_with_nul_is_refused(self, tmp_path):
        with pytest.raises((PermissionError, ValueError)):
            WekaClassifier(None, str(tmp_path / "model\x00.bin"))


class TestWekaLegitimatePathsPass:
    def test_in_root_model_passes_at_construction(self, tmp_path):
        model = tmp_path / "name.model"
        model.write_bytes(b"")
        clf = WekaClassifier(None, str(model))  # in-root -> validation passes
        assert clf._model == str(model)

    def test_in_root_model_that_does_not_exist_yet_is_accepted(self, tmp_path):
        # containment, not existence, is the property, so a fresh train
        # destination is allowed.
        model = str(tmp_path / "fresh.model")
        assert not os.path.exists(model)
        clf = WekaClassifier(None, model)
        assert clf._model == model

    def test_in_root_pathlike_model_is_accepted(self, tmp_path):
        model = tmp_path / "pathlike.model"
        clf = WekaClassifier(None, model)
        assert clf._model == model

    def test_in_root_train_path_is_not_refused_by_containment(self, tmp_path):
        model = str(tmp_path / "name.model")
        # validation passes for an in-root path and train proceeds to the
        # weka/java lookup (stubbed here), i.e. it is NOT a containment refusal.
        with pytest.raises(_WekaReached):
            WekaClassifier.train(model, FEATS)

    def test_in_root_classify_reaches_weka(self, tmp_path):
        model = tmp_path / "name.model"
        model.write_bytes(b"")
        clf = WekaClassifier(None, str(model))
        with pytest.raises(_WekaReached):
            clf.classify_many([{"a": 1}])
