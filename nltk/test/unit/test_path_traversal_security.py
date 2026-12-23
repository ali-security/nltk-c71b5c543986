"""
Living-audit regression tests for the path-traversal / file-I/O sandbox cluster
(GHSA-8mgp-746c-j5xp umbrella). CWE-22 / CWE-59 / CWE-377 / CWE-400.

Consolidates the file-system attack surface an attacker can reach and locks in
the fixes that already live (or now land) on ``develop`` so a future refactor
cannot silently reopen any of them:

* CVE-2026-54293 (GHSA-p4gq-832x-fm9v, #3629) -- traversal via URL-encoded path
  separators / traversal segments in ``nltk.data``.
* CVE-2026-12243 (GHSA-q5h6-fcf5-49g9, #3698) -- ``..%2f`` bypass of the
  ``data.py`` guard (an "incomplete fix" for #3504).
* GHSA-f794 -- ``pathsec`` symlink/hardlink (TOCTOU) read escape (CWE-59), plus
  its newly-closed *write*-side counterpart (a symlink swapped in at a
  ``retrieve()``/model-write destination).

Payloads are kept whether or not they currently leak, as long as they are
plausible: the guard-passing-but-benign encodings are the natural place a future
double-decode bug would regress, so they are asserted to resolve in-root.
"""

import os
import tempfile

import pytest

import nltk.data as D

# ==========================================================================
# 1. Crafted resource names must not escape the data root (CVE-2026-54293/12243)
# ==========================================================================

# Forms that MUST be rejected outright (ValueError) by find() and load(). Raw
# and single-encoded traversal, absolute paths, Windows/UNC, and the nltk:
# scheme variants that resolve to a traversal.
_MUST_REJECT = [
    "../../../etc/passwd",
    "..%2f..%2fetc%2fpasswd",
    "..%2F..%2Fetc",
    "%2e%2e/%2e%2e/etc/passwd",
    "%2e%2e%2f%2e%2e%2fetc%2fpasswd",
    "%2fetc%2fpasswd",
    "corpora/../../../etc/passwd",
    "corpora/%2e%2e%2f%2e%2e%2fetc%2fpasswd",
    "nltk:../secret.txt",
    "nltk:../../../secret.txt",
    "nltk:%2e%2e%2fsecret.txt",
    "nltk:..%2fsecret.txt",
    "%2e%2e%5c%2e%2e%5cwindows",
    "\\\\evil\\share",
    "C:\\Windows\\win.ini",
]

# No-protocol forms only: normalize_resource_url() rejects these at the string
# layer. (nltk:/file: forms are intentionally passed through by normalize and
# caught downstream by find()/load(); see _MUST_REJECT above for the pipeline.)
_MUST_REJECT_NORMALIZE = [p for p in _MUST_REJECT if not p.startswith("nltk:")]

# Benign names that MUST NOT be misclassified as unsafe (a false positive would
# break every legitimate corpus lookup).
_MUST_ALLOW = [
    "corpora/wordnet",
    "tokenizers/punkt/english.pickle",
    "help/tagsets",
    "corpora/stopwords/english",
    "grammars/sample_grammars/toy.cfg",
    # legitimate percent-encoded literal name: a single unquote of ``%2520`` is
    # the literal ``%20`` -- it must NOT be treated as a separator/traversal.
    "corpora/my%2520corpus/data.txt",
]


# POSIX-only: a bare leading-slash path is absolute only on POSIX. On Windows it
# has no drive letter, so it normalizes to a relative resource name and is a
# not-found LookupError (not a traversal). Windows absolute forms (drive-letter /
# UNC, in _MUST_REJECT) are rejected on every platform.
_MUST_REJECT_POSIX_ABS = ["/etc/passwd"]


@pytest.mark.parametrize("payload", _MUST_REJECT)
def test_find_rejects_traversal(payload):
    with pytest.raises(ValueError):
        D.find(payload)


@pytest.mark.skipif(
    os.name != "posix", reason="a bare leading-slash is absolute only on POSIX"
)
@pytest.mark.parametrize("payload", _MUST_REJECT_POSIX_ABS)
def test_posix_absolute_path_is_rejected(payload):
    with pytest.raises(ValueError):
        D.find(payload)
    with pytest.raises(ValueError):
        D.load(payload, format="raw")
    with pytest.raises(ValueError):
        D.normalize_resource_url(payload)


@pytest.mark.parametrize("payload", _MUST_REJECT)
def test_load_rejects_traversal(payload):
    with pytest.raises(ValueError):
        D.load(payload, format="raw")


@pytest.mark.parametrize("payload", _MUST_REJECT_NORMALIZE)
def test_normalize_resource_url_rejects_traversal(payload):
    with pytest.raises(ValueError):
        D.normalize_resource_url(payload)


@pytest.mark.parametrize("name", _MUST_ALLOW)
def test_find_allows_benign_names(name):
    try:
        D.find(name)
    except ValueError as exc:
        pytest.fail(f"benign name {name!r} wrongly rejected: {exc}")
    except LookupError:
        pass


def test_no_payload_reads_a_sentinel_outside_the_data_root():
    """End-to-end property: plant a secret at several levels above an isolated
    data root and confirm no crafted resource name -- rejected, collapsed, or
    passed through as an encoded literal -- can read it."""
    base = tempfile.mkdtemp()
    dataroot = os.path.join(base, "nltk_data")
    os.makedirs(dataroot)
    levels = [base, os.path.dirname(base), os.path.dirname(os.path.dirname(base))]
    for i, d in enumerate(levels, 1):
        try:
            with open(os.path.join(d, f"secret{i}.txt"), "w") as fh:
                fh.write(f"TOP-SECRET-{i}")
        except OSError:
            pass

    saved = list(D.path)
    D.path.insert(0, dataroot)
    try:
        payloads = []
        for i in range(1, 4):
            up = "../" * i
            payloads += [
                f"{up}secret{i}.txt",
                f"nltk:{up}secret{i}.txt",
                ("..%2f" * i) + f"secret{i}.txt",
                ("..%252f" * i) + f"secret{i}.txt",  # double-encoded
                ("..%c0%af" * i) + f"secret{i}.txt",  # overlong UTF-8
            ]
        for p in payloads:
            try:
                ptr = D.find(p)
            except Exception:
                # Any exception (ValueError guard, LookupError not-found, or a
                # UnicodeDecodeError from decoding overlong %c0%af on Python 3.14+)
                # means the payload did not resolve to a readable file -- no leak.
                continue
            try:
                content = ptr.open().read()
            except Exception:
                continue
            if isinstance(content, bytes):
                content = content.decode("latin-1", "replace")
            assert "TOP-SECRET" not in content, f"traversal leak via {p!r}: {ptr}"
    finally:
        D.path[:] = saved


def test_double_encoded_stays_literal_in_root():
    """``..%252f`` / overlong ``..%c0%af`` pass the string guard but url2pathname
    single-decodes, so they are a *literal in-root filename*, never a separator.
    This is the exact spot a future double-decode bug would regress, so assert
    the behaviour explicitly: not-found (LookupError) or a path inside the root,
    never a ValueError-worthy escape and never a leak."""
    base = tempfile.mkdtemp()
    dataroot = os.path.join(base, "nltk_data")
    os.makedirs(dataroot)
    open(os.path.join(base, "secret.txt"), "w").write("SENTINEL")
    saved = list(D.path)
    D.path.insert(0, dataroot)
    try:
        # Valid percent-encoding: url2pathname single-decodes -> literal in-root
        # name that does not exist -> LookupError (never a separator/traversal).
        for p in ("..%252fsecret.txt", "..%252f..%252fsecret.txt"):
            with pytest.raises(LookupError):
                D.find(p)
        # Overlong-UTF-8 ``%c0%af`` never decodes to "/". On Python <3.14 unquote
        # replaces the bytes (-> literal in-root -> LookupError); on 3.14+ unquote
        # raises UnicodeDecodeError. Either way it is rejected, never a leak.
        with pytest.raises((LookupError, UnicodeDecodeError)):
            D.find("..%c0%afsecret.txt")
    finally:
        D.path[:] = saved


def test_file_scheme_is_not_rejected_as_a_traversal():
    """The security-relevant, platform-independent half: the ``file:`` scheme is
    an explicit reference, NOT a data-root-relative name -- so the traversal
    guard must not reject a plain file: URL as "unsafe" (it is by-design, unlike
    a no-protocol ``..`` name). (file: URL *path* resolution -- drive letters,
    leading slashes -- differs on Windows and is exercised by nltk.data's own
    tests; the actual read is checked POSIX-only below.)"""
    for url in ("file:///data/corpus/x.txt", "file://localhost/data/x.txt"):
        # Must not raise ValueError ("unsafe resource path"); a LookupError later
        # (resource absent) would be fine, but normalization itself must accept.
        D.normalize_resource_url(url)


@pytest.mark.skipif(
    os.name != "posix", reason="file: URL path resolution is POSIX-specific here"
)
def test_file_scheme_reads_an_in_root_file(monkeypatch):
    """A legitimate file: load of a file inside an allowed root works -- pinning
    that file:// handling is by-design and not "fixed" into rejecting it."""
    import pathlib

    import nltk.data
    import nltk.pathsec as P

    base = tempfile.mkdtemp()
    allowed = os.path.join(base, "allowed")
    os.makedirs(allowed)
    monkeypatch.setattr(P, "ENFORCE", True)
    monkeypatch.setattr(nltk.data, "path", list(nltk.data.path) + [allowed])
    monkeypatch.setattr(P, "_ALLOWED_ROOTS_CACHE", None)

    target = os.path.join(allowed, "explicit.txt")
    with open(target, "w") as fh:
        fh.write("EXPLICIT-CONTENT")
    obj = D.load(pathlib.Path(target).as_uri(), format="raw")
    data = obj.decode() if isinstance(obj, bytes) else obj
    assert "EXPLICIT-CONTENT" in data


# ==========================================================================
# 2. pathsec symlink / hardlink TOCTOU -- read AND write (GHSA-f794 + write side)
# ==========================================================================


@pytest.mark.skipif(os.name != "posix", reason="O_NOFOLLOW hardening is POSIX-only")
class TestPathsecSymlinkHardening:
    def _roots(self, monkeypatch):
        import nltk.data
        import nltk.pathsec as P

        base = tempfile.mkdtemp()
        root = os.path.join(base, "root")
        os.makedirs(root)
        outside = os.path.join(base, "outside")
        os.makedirs(outside)
        monkeypatch.setattr(P, "ENFORCE", True)
        # Register ``root`` (not ``base``) as an allowed data root so pathsec
        # permits access on every platform: Linux ``/tmp`` is world-writable and
        # is deliberately NOT auto-trusted, unlike a private macOS ``$TMPDIR``.
        # ``outside`` stays a sibling of ``root`` -- outside every allowed root --
        # so an escape to it is still a genuine violation.
        monkeypatch.setattr(nltk.data, "path", list(nltk.data.path) + [root])
        monkeypatch.setattr(P, "_ALLOWED_ROOTS_CACHE", None)
        return P, base, root, outside

    def test_benign_write_read_roundtrip_and_private_perms(self, monkeypatch):
        P, base, root, outside = self._roots(monkeypatch)
        p = os.path.join(root, "model.json")
        with P.open(p, "w", required_root=root) as fh:
            fh.write("HELLO")
        assert P.open(p, required_root=root).read() == "HELLO"
        # created file must not be group/world readable (CWE-377/378)
        assert (os.stat(p).st_mode & 0o077) == 0

    def test_static_symlink_to_outside_is_refused_read_and_write(self, monkeypatch):
        P, base, root, outside = self._roots(monkeypatch)
        victim = os.path.join(outside, "victim")
        open(victim, "w").write("ORIG")
        link = os.path.join(root, "pkg")
        os.symlink(victim, link)
        # validate_path itself catches a static symlink (resolve -> outside root)
        for mode in ("r", "w", "a"):
            with pytest.raises((ValueError, PermissionError)):
                P.open(link, mode, required_root=root)
        assert open(victim).read() == "ORIG"

    def test_write_toctou_symlink_swap_is_blocked(self, monkeypatch):
        # Simulate the race the O_NOFOLLOW hardening closes: validate_path passed
        # on stale state, then a symlink appears at the destination before open.
        P, base, root, outside = self._roots(monkeypatch)
        victim = os.path.join(outside, "victim")
        open(victim, "w").write("ORIG")
        link = os.path.join(root, "evil")
        os.symlink(victim, link)
        monkeypatch.setattr(P, "validate_path", lambda *a, **k: None)
        with pytest.raises(PermissionError):
            P.open(link, "w", required_root=root)
        assert open(victim).read() == "ORIG", "write followed the symlink (TOCTOU leak)"

    def test_read_toctou_symlink_swap_is_blocked(self, monkeypatch):
        P, base, root, outside = self._roots(monkeypatch)
        secret = os.path.join(outside, "secret")
        open(secret, "w").write("TOP-SECRET")
        link = os.path.join(root, "data")
        os.symlink(secret, link)
        monkeypatch.setattr(P, "validate_path", lambda *a, **k: None)
        with pytest.raises(PermissionError):
            P.open(link, "r", required_root=root).read()

    def test_hardlink_to_outside_inode_is_refused(self, monkeypatch):
        P, base, root, outside = self._roots(monkeypatch)
        secret = os.path.join(outside, "secret")
        open(secret, "w").write("TOP-SECRET")
        hard = os.path.join(root, "hard")
        try:
            os.link(secret, hard)  # in-root name, outside-root inode
        except OSError:
            pytest.skip("cross-dir hardlink not permitted here")
        monkeypatch.setattr(P, "validate_path", lambda *a, **k: None)
        with pytest.raises(PermissionError):
            P.open(hard, "r", required_root=root).read()

    def test_malformed_mode_does_not_leak_fd(self, monkeypatch):
        # os.open() accepts some mode strings os.fdopen() rejects (e.g. ""). The
        # fdopen must be inside the fd-closing guard or repeated calls exhaust
        # the fd table (DoS).
        P, base, root, outside = self._roots(monkeypatch)
        f = os.path.join(root, "x")
        with open(f, "w") as fh:
            fh.write("hi")
        before = len(os.listdir("/dev/fd"))
        for _ in range(64):
            with pytest.raises((ValueError, OSError)):
                P.open(f, "", required_root=root)
        after = len(os.listdir("/dev/fd"))
        assert after <= before + 2, f"fd leak: {before} -> {after}"


# ==========================================================================
# 3. Predictable shared-temp squat on the trained-model save (CWE-59/377)
# ==========================================================================


@pytest.mark.skipif(os.name != "posix", reason="symlink squat is a POSIX concern")
class TestPerceptronSaveSquat:
    def _tagger(self):
        from nltk.tag.perceptron import PerceptronTagger

        t = PerceptronTagger(load=False)
        t.model.weights = {"feat": {"NN": 1.0}}
        t.tagdict = {"the": "DT"}
        t.classes = {"NN", "DT"}
        return t

    # Each case is staged under pytest's tmp_path, which the test conftest
    # registers as an allowed data root: a caller-supplied save location must
    # pass the pathsec sandbox (GHSA-8mgp-746c-j5xp), and Linux ``/tmp`` itself
    # is deliberately not trusted, so a bare mkdtemp() dir would be refused by
    # the sandbox before these squat checks are even reached.

    def test_benign_save_is_private_and_roundtrips(self, tmp_path):
        loc = os.path.join(str(tmp_path), "model_dir")
        t = self._tagger()
        t.save_to_json(lang="eng", loc=loc)
        files = os.listdir(loc)
        assert files, "no model files written"
        for f in files:
            # written model must not be group-/world-readable (CWE-377/378)
            assert (os.stat(os.path.join(loc, f)).st_mode & 0o077) == 0

        from nltk.tag.perceptron import PerceptronTagger

        t2 = PerceptronTagger(lang="eng", loc=loc)
        assert t2.model.weights == t.model.weights
        assert t2.tagdict == t.tagdict

    def test_symlinked_save_location_is_refused(self, tmp_path):
        # The default save dir is a guessable name in a shared temp dir; a local
        # attacker who pre-plants a symlink there must not capture/redirect the
        # model write.
        base = str(tmp_path)
        victim = os.path.join(base, "attacker_dir")
        os.makedirs(victim)
        squat = os.path.join(base, "squat")
        os.symlink(victim, squat)
        with pytest.raises(PermissionError):
            self._tagger().save_to_json(lang="eng", loc=squat)
        assert not os.listdir(victim), "write leaked through the symlink"

    def test_world_writable_save_location_is_refused(self, tmp_path):
        # A pre-existing real dir at the guessable name that is world-writable
        # (an attacker could drop files in it / read the model back) is refused.
        base = str(tmp_path)
        loc = os.path.join(base, "shared")
        os.makedirs(loc)
        os.chmod(loc, 0o777)
        with pytest.raises(PermissionError):
            self._tagger().save_to_json(lang="eng", loc=loc)


# ==========================================================================
# 4. Entity-expansion (billion-laughs) in the bcp47 XML corpus reader (CWE-776)
# ==========================================================================


class TestBcp47EntitySafeParse:
    def test_entity_expansion_is_rejected(self):
        # bcp47 was the only XML corpus reader using raw ElementTree.parse; a
        # malicious `bcp47` package could ship a billion-laughs subdivisions XML.
        # It now goes through nltk.xmlsec, which refuses entity declarations.
        import io

        from nltk.xmlsec import parse as safe_parse

        lol = (
            '<?xml version="1.0"?><!DOCTYPE lolz ['
            '<!ENTITY a "AAAA"><!ENTITY b "&a;&a;&a;&a;&a;">]>'
            "<localeDisplayNames><subdivisions><subdivision>&b;"
            "</subdivision></subdivisions></localeDisplayNames>"
        )
        with pytest.raises(Exception):
            safe_parse(io.BytesIO(lol.encode()))

    def test_benign_subdivisions_xml_still_parses(self):
        import io

        from nltk.xmlsec import parse as safe_parse

        benign = (
            "<localeDisplayNames><subdivisions>"
            '<subdivision type="usca">California</subdivision>'
            "</subdivisions></localeDisplayNames>"
        )
        tree = safe_parse(io.BytesIO(benign.encode()))
        subs = list(tree.iterfind("subdivisions/subdivision"))
        assert len(subs) == 1 and subs[0].text == "California"


# ==========================================================================
# 5. Model-artifact APIs must honour the pathsec sandbox
#    (CVE-2026-81726 / GHSA-8mgp-746c-j5xp, CWE-22/59/73)
# ==========================================================================
#
# TransitionParser.train/parse, AveragedPerceptron.save/load,
# PerceptronTagger.save_to_json and save_maxent_params used the builtin open()
# on caller-chosen model paths, so with pathsec enforcement on they still read
# or wrote files outside the allowed roots. Each exploit below is paired with
# the in-root negative control on the same API.

_GOLD_SENT = """
Economic  JJ     2      ATT
news  NN     3       SBJ
has       VBD       0       ROOT
little      JJ      5       ATT
effect   NN     3       OBJ
on     IN      5       ATT
financial       JJ       8       ATT
markets    NNS      6       PC
.    .      3       PU
"""


@pytest.fixture
def restricted_sandbox(tmp_path, monkeypatch):
    """An ENFORCE-mode sandbox whose only allowed root is ``<tmp>/root``.

    ``outside`` is a sibling of ``root``. The allowed roots are pinned rather
    than inherited because the system temp dir is auto-trusted on macOS and
    Windows, so ``outside`` is outside every allowed root on every platform.
    """
    from pathlib import Path

    import nltk.pathsec as P

    root = tmp_path / "root"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    pinned = {Path(str(root)).resolve()}
    monkeypatch.setattr(P, "ENFORCE", True)
    monkeypatch.setattr(P, "_get_allowed_roots", lambda: pinned)
    return str(root), str(outside)


class TestModelArtifactSandbox:
    def _tagger(self, lang="eng"):
        from nltk.tag.perceptron import PerceptronTagger

        t = PerceptronTagger(load=False, lang=lang)
        t.model.weights = {"feat": {"NN": 1.0}}
        t.tagdict = {"the": "DT"}
        t.classes = {"NN", "DT"}
        return t

    # -- AveragedPerceptron.save / load ------------------------------------

    def test_averaged_perceptron_save_outside_root_is_refused(
        self, restricted_sandbox
    ):
        from nltk.tag.perceptron import AveragedPerceptron

        root, outside = restricted_sandbox
        target = os.path.join(outside, "weights.json")
        with pytest.raises(PermissionError):
            AveragedPerceptron({"bias": {"NN": 1.0}}).save(target)
        assert not os.path.exists(target), "model written outside the sandbox"

    def test_averaged_perceptron_save_does_not_overwrite_outside_file(
        self, restricted_sandbox
    ):
        from nltk.tag.perceptron import AveragedPerceptron

        root, outside = restricted_sandbox
        victim = os.path.join(outside, "victim.txt")
        with open(victim, "w") as fh:
            fh.write("ORIG")
        with pytest.raises(PermissionError):
            AveragedPerceptron({"bias": {"NN": 1.0}}).save(victim)
        with open(victim) as fh:
            assert fh.read() == "ORIG", "outside file was overwritten"

    def test_averaged_perceptron_load_outside_root_is_refused(
        self, restricted_sandbox
    ):
        from nltk.tag.perceptron import AveragedPerceptron

        root, outside = restricted_sandbox
        secret = os.path.join(outside, "secret.json")
        with open(secret, "w") as fh:
            fh.write('{"bias": {"TOP-SECRET": 1.0}}')
        model = AveragedPerceptron()
        with pytest.raises(PermissionError):
            model.load(secret)
        assert model.weights == {}, "outside file was read back"

    def test_averaged_perceptron_in_root_roundtrip(self, restricted_sandbox):
        from nltk.tag.perceptron import AveragedPerceptron

        root, outside = restricted_sandbox
        path = os.path.join(root, "weights.json")
        AveragedPerceptron({"bias": {"NN": 1.0}}).save(path)
        model = AveragedPerceptron()
        model.load(path)
        assert model.weights == {"bias": {"NN": 1.0}}

    # -- PerceptronTagger.save_to_json / load_from_json --------------------

    def test_save_to_json_outside_root_is_refused(self, restricted_sandbox):
        root, outside = restricted_sandbox
        loc = os.path.join(outside, "deep", "model_dir")
        with pytest.raises(PermissionError):
            self._tagger().save_to_json(lang="eng", loc=loc)
        # Refused before anything is created -- not even the parent chain.
        assert not os.path.exists(os.path.join(outside, "deep"))

    def test_save_to_json_into_existing_outside_dir_is_refused(
        self, restricted_sandbox
    ):
        root, outside = restricted_sandbox
        with pytest.raises(PermissionError):
            self._tagger().save_to_json(lang="eng", loc=outside)
        assert not os.listdir(outside), "model written outside the sandbox"

    def test_save_to_json_traversal_loc_is_refused(self, restricted_sandbox):
        root, outside = restricted_sandbox
        loc = os.path.join(root, os.pardir, "outside", "model_dir")
        with pytest.raises((PermissionError, ValueError)):
            self._tagger().save_to_json(lang="eng", loc=loc)
        assert not os.listdir(outside), "model written outside the sandbox"

    @pytest.mark.parametrize(
        "lang", ["../../escape", "..\\..\\escape", "/escape", "e\0ng"]
    )
    def test_save_to_json_separator_in_lang_is_refused(self, restricted_sandbox, lang):
        # ``lang`` is interpolated into every model file name; a separator in
        # it would step the write out of the validated directory.
        root, outside = restricted_sandbox
        loc = os.path.join(root, "model_dir")
        with pytest.raises(ValueError):
            self._tagger().save_to_json(lang=lang, loc=loc)
        assert not os.path.exists(loc), "directory created before lang was checked"

    def test_separator_in_tagger_lang_does_not_trust_default_dir(
        self, restricted_sandbox
    ):
        # The default save_dir is derived from the constructor ``lang``; a
        # separator there must not turn it into a trusted out-of-root location.
        root, outside = restricted_sandbox
        t = self._tagger(lang=os.path.join(os.pardir, os.pardir, "escape"))
        with pytest.raises((PermissionError, ValueError)):
            t.save_to_json(lang="eng")

    def test_save_to_json_in_root_roundtrip(self, restricted_sandbox):
        from nltk.tag.perceptron import PerceptronTagger

        root, outside = restricted_sandbox
        loc = os.path.join(root, "model_dir")
        t = self._tagger()
        t.save_to_json(lang="eng", loc=loc)
        t2 = PerceptronTagger(lang="eng", loc=loc)
        assert t2.model.weights == t.model.weights
        assert t2.tagdict == t.tagdict
        assert t2.classes == t.classes

    def test_load_from_json_does_not_authorize_outside_dir(
        self, restricted_sandbox, monkeypatch
    ):
        # Loading from a caller-chosen private dir outside the sandbox must not
        # quietly register that dir as a data root (which would widen the
        # sandbox for every later file access) nor read the model back.
        import nltk.data
        from nltk.tag.perceptron import PerceptronTagger

        root, outside = restricted_sandbox
        monkeypatch.setattr(nltk.data, "path", list(nltk.data.path))
        for name in PerceptronTagger(load=False).param_files("eng"):
            with open(os.path.join(outside, name), "w") as fh:
                fh.write('["TOP-SECRET"]' if "classes" in name else "{}")
        with pytest.raises(PermissionError):
            PerceptronTagger(lang="eng", loc=outside)
        known = [os.path.realpath(str(p)) for p in nltk.data.path]
        assert os.path.realpath(outside) not in known, "sandbox was widened"

    # -- save_maxent_params ------------------------------------------------

    def _maxent_params(self):
        numpy = pytest.importorskip("numpy")

        wgt = numpy.array([0.5, -1.25])
        mpg = {("f", "v", "A"): 0, ("f", "v", "B"): 1}
        lab = ["A", "B"]
        aon = {"A": 0}
        return wgt, mpg, lab, aon

    def test_save_maxent_params_outside_root_is_refused(self, restricted_sandbox):
        from nltk.classify.maxent import save_maxent_params

        root, outside = restricted_sandbox
        tab_dir = os.path.join(outside, "maxent_tab")
        with pytest.raises(PermissionError):
            save_maxent_params(*self._maxent_params(), tab_dir=tab_dir)
        assert not os.path.exists(tab_dir), "tab dir created outside the sandbox"

    def test_save_maxent_params_into_existing_outside_dir_is_refused(
        self, restricted_sandbox
    ):
        from nltk.classify.maxent import save_maxent_params

        root, outside = restricted_sandbox
        with pytest.raises(PermissionError):
            save_maxent_params(*self._maxent_params(), tab_dir=outside)
        assert not os.listdir(outside), "maxent params written outside the sandbox"

    def test_save_maxent_params_in_root_roundtrip(self, restricted_sandbox):
        from nltk.classify.maxent import load_maxent_params, save_maxent_params
        from nltk.data import FileSystemPathPointer

        root, outside = restricted_sandbox
        tab_dir = os.path.join(root, "maxent_tab")
        wgt, mpg, lab, aon = self._maxent_params()
        save_maxent_params(wgt, mpg, lab, aon, tab_dir=tab_dir)
        assert sorted(os.listdir(tab_dir)) == [
            "alwayson.tab",
            "labels.txt",
            "mapping.tab",
            "weights.txt",
        ]
        wgt2, mpg2, lab2, aon2 = load_maxent_params(FileSystemPathPointer(tab_dir))
        assert list(wgt2) == list(wgt)
        # strip(): the tab files are written in text mode (CRLF on Windows).
        assert [x.strip() for x in lab2] == lab

    # -- TransitionParser.train / parse ------------------------------------

    def test_transitionparser_parse_outside_root_is_refused(
        self, restricted_sandbox
    ):
        from nltk.parse import DependencyGraph
        from nltk.parse.transitionparser import TransitionParser

        root, outside = restricted_sandbox
        model = os.path.join(outside, "tp.model")
        with open(model, "wb") as fh:
            fh.write(b"not-a-pickle")
        parser = TransitionParser(TransitionParser.ARC_STANDARD)
        with pytest.raises(PermissionError):
            parser.parse([DependencyGraph(_GOLD_SENT)], model)

    def test_transitionparser_train_outside_root_is_refused(
        self, restricted_sandbox
    ):
        pytest.importorskip("numpy")
        pytest.importorskip("scipy")
        pytest.importorskip("sklearn")

        from nltk.parse import DependencyGraph
        from nltk.parse.transitionparser import TransitionParser

        root, outside = restricted_sandbox
        model = os.path.join(outside, "tp.model")
        parser = TransitionParser(TransitionParser.ARC_STANDARD)
        with pytest.raises(PermissionError):
            parser.train([DependencyGraph(_GOLD_SENT)], model, verbose=False)
        assert not os.path.exists(model), "model written outside the sandbox"

    def test_transitionparser_in_root_roundtrip(self, restricted_sandbox):
        pytest.importorskip("numpy")
        pytest.importorskip("scipy")
        pytest.importorskip("sklearn")

        from nltk.parse import DependencyGraph
        from nltk.parse.transitionparser import TransitionParser

        root, outside = restricted_sandbox
        model = os.path.join(root, "tp.model")
        gold = DependencyGraph(_GOLD_SENT)
        parser = TransitionParser(TransitionParser.ARC_STANDARD)
        parser.train([gold], model, verbose=False)
        assert len(parser.parse([gold], model)) == 1
