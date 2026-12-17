"""Opt-in, single-process pytest evidence for trusted historical regression tests."""
import hashlib
import json
import os
import platform
from pathlib import Path
import sys
import threading

import pytest

# `-p pytest_evidence` imports this before conftests run: keep the launch environment.
_LAUNCH_ENVIRONMENT = dict(os.environ)


def pytest_addoption(parser):
    parser.addoption('--evidence-source', type=Path, help='Python source to observe')
    parser.addoption('--evidence-input', action='append', default=[], type=Path,
                     help='Frozen file relative to invocation directory (repeatable)')
    parser.addoption('--evidence-out', type=Path, help='Fresh local JSON report path')
    parser.addoption('--evidence-co-source', action='append', default=[], type=Path,
                     help='Another file the change edits, relative to invocation directory (repeatable); '
                          'bound into source_sha256 instead of the import digests')


def pytest_configure(config):
    src = config.getoption('evidence_source')
    out = config.getoption('evidence_out')
    inputs = config.getoption('evidence_input')
    if src is None and out is None and not inputs:
        return
    if not (src and out and src.is_file() and not out.exists()):
        raise pytest.UsageError('provide an existing --evidence-source and fresh --evidence-out')
    if not hasattr(sys, 'monitoring') or getattr(config.option, 'numprocesses', None):
        raise pytest.UsageError('evidence requires single-process CPython 3.12+')
    root = Path.cwd().resolve()
    files, co = {}, {}
    for group, paths in ((files, inputs), (co, config.getoption('evidence_co_source'))):
        for path in paths:
            if path.is_absolute() or '..' in path.parts or not path.is_file() or not path.resolve().is_relative_to(root):
                raise pytest.UsageError('expected existing relative evidence input inside working directory')
            group[path.as_posix()] = root / path
    if src.resolve() in {p.resolve() for p in co.values()} or co.keys() & files.keys():
        raise pytest.UsageError('a co-source must differ from the source and every evidence input')
    observer = Observer(src.resolve(), out.resolve(), files, config, co)
    config.pluginmanager.register(observer)
    config.add_cleanup(observer.close)


def _failure_site(excinfo):
    # Omit exception text, locals and absolute paths. Keep the caller chain:
    # different assertions can route through the same failing helper.
    exc = excinfo.type
    frames = [(entry.frame.raw.f_globals.get('__name__'), entry.frame.raw.f_code.co_qualname,
               entry.lineno) for entry in excinfo.traceback]
    if not frames:
        return None
    payload = [exc.__module__, exc.__qualname__, frames]
    return hashlib.sha256(json.dumps(payload).encode()).hexdigest()


def _inputs_digest(files):
    pairs = [(name, hashlib.sha256(path.read_bytes()).hexdigest()) for name, path in sorted(files.items())]
    return hashlib.sha256(json.dumps(pairs).encode()).hexdigest()


def _local_imports(root, excluded):
    # Inspect module dictionaries, not module-level __getattr__ hooks. Do not
    # follow files outside the invocation tree or try to open virtual origins.
    from types import ModuleType

    files = {}
    for name, module in sys.modules.copy().items():
        if type(module) is not ModuleType:
            continue
        origin = vars(module).get('__file__')
        if not isinstance(origin, str) or not origin.endswith('.py'):
            continue
        path = Path(origin)
        if not path.is_absolute() or not path.is_relative_to(root):
            continue
        path = path.resolve()
        if path.is_relative_to(root) and path not in excluded and path.is_file():
            files[json.dumps([name, str(path.relative_to(root))])] = path
    return files


def _plugin_set(manager):
    # Out-of-tree plugins (PYTEST_PLUGINS, entry points) can rewrite reports.
    # Hash module plugin source; unnamed objects get id-based names, so use their type.
    from types import ModuleType

    rows = set()
    for _, plugin in manager.list_name_plugin():
        if isinstance(plugin, ModuleType):
            origin = vars(plugin).get('__file__')
            if isinstance(origin, str) and Path(origin).name == 'conftest.py':
                continue
            digest = (hashlib.sha256(Path(origin).read_bytes()).hexdigest()
                      if isinstance(origin, str) and origin.endswith('.py') and Path(origin).is_file() else None)
            rows.add((plugin.__name__, digest))
        elif plugin is not None:
            rows.add((type(plugin).__module__, type(plugin).__qualname__))
    dists = {(d.project_name, d.version) for _, d in manager.list_plugin_distinfo()}
    return [sorted(rows, key=str), sorted(dists)]


class _EnvironmentReads:
    """Record launch-environment variables read after configure, as hashed name -> hashed value.

    Values that fixtures or conftests set during the session (random temp homes,
    tmp_path-based dirs) are skipped: they differ on every run and say nothing
    about the environment the candidate was launched with.
    """

    def __init__(self):
        self.reads = {}
        self.original = type(os.environ).__getitem__
        self.launch = _LAUNCH_ENVIRONMENT

    def start(self):
        reads, original, launch = self.reads, self.original, self.launch

        def record(environ, key, value):
            if environ is os.environ and isinstance(key, str) and key != 'PYTEST_CURRENT_TEST' \
                    and launch.get(key) == value:
                name = hashlib.sha256(key.encode()).hexdigest()
                reads.setdefault(name, hashlib.sha256(json.dumps([key, value]).encode()).hexdigest())

        # Observe only: every exception the real lookup raises must reach the caller unchanged.
        def getitem(environ, key):
            try:
                value = original(environ, key)
            except KeyError:
                record(environ, key, None)
                raise
            record(environ, key, value)
            return value

        setattr(type(os.environ), '__getitem__', getitem)

    def stop(self):
        setattr(type(os.environ), '__getitem__', self.original)


class Observer:
    active = None

    def __init__(self, src, out, files, config, co=None):
        self.files = files
        self.inputs_digest = _inputs_digest(files) if files else None
        self.src, self.out = src, out
        self.preexisting = None
        self.co = co or {}
        self.watched = {str(src), *(str(p.resolve()) for p in self.co.values())}
        self.digest = self._source_digest()
        # Capture before collection: tests may temporarily patch platform attributes.
        self.runtime = dict(implementation=sys.implementation.name, python=platform.python_version(),
                            platform=sys.platform, machine=platform.machine(), pytest=pytest.__version__)
        self.covered = set()
        self.reports = {}
        self.test_files = {}
        self.collection_order = []
        self.excluded = set()
        self.imports = {}
        self.imports_digest = _inputs_digest({})
        self.conftests = {}
        # Warning policy can turn a red test green without changing its node or source.
        if config.inipath is not None:
            self.conftests[str(config.inipath)] = config.inipath
        # -O / PYTHONOPTIMIZE strip assert guards in the code under test.
        self.policy = (sys.flags.optimize, sys.flags.dev_mode, os.environ.get('PYTEST_ADDOPTS', ''), tuple(getattr(config.option, 'pythonwarnings', None) or ()),
                       tuple(config.getini('filterwarnings') or ()) if config.pluginmanager.hasplugin('warnings') else None)
        self.plugins = _plugin_set(config.pluginmanager)
        self.conftest_digest = self._fixture_digest()
        self.failure_sites = {}
        m = sys.monitoring
        self.slot = next((i for i in (3, 4) if m.get_tool(i) is None), None)
        if self.slot is None:
            raise pytest.UsageError('no free monitoring slot')
        # Code under test can read a variable whose value differs between runs.
        self.environment = _EnvironmentReads()
        self.environment.start()
        m.use_tool_id(self.slot, 'pytest-evidence')
        m.register_callback(self.slot, m.events.PY_START, self.observe)
        m.set_events(self.slot, m.events.PY_START)

    def _source_digest(self):
        # Without co-sources this stays the plain file digest older reports carry.
        digest = hashlib.sha256(self.src.read_bytes()).hexdigest()
        if not self.co:
            return digest
        return hashlib.sha256(json.dumps([digest, _inputs_digest(self.co)]).encode()).hexdigest()

    def _fixture_digest(self):
        payload = json.dumps([self.policy, self.plugins, _inputs_digest(self.conftests)])
        return hashlib.sha256(payload.encode()).hexdigest()

    def pytest_collection_finish(self, session):
        if self._fixture_digest() != self.conftest_digest:
            raise pytest.UsageError('pytest configuration changed during collection')
        # Pytest registers loaded conftests by their absolute filenames.
        for name, plugin in session.config.pluginmanager.list_name_plugin():
            if plugin is not None and Path(name).name == 'conftest.py' and Path(name).is_absolute():
                self.conftests[name] = Path(name)
        self.plugins = _plugin_set(session.config.pluginmanager)
        self.conftest_digest = self._fixture_digest()
        # Bind each node to its test module, without exporting checkout paths.
        digests = {}
        self.collection_order = [item.nodeid for item in session.items]
        for item in session.items:
            if item.path not in digests:
                digests[item.path] = hashlib.sha256(item.path.read_bytes()).hexdigest()
            self.test_files[item.nodeid] = digests[item.path]
        self.excluded = {self.src, *(p.resolve() for p in digests),
                         *(p.resolve() for p in self.conftests.values()), *(p.resolve() for p in self.files.values()),
                         *(p.resolve() for p in self.co.values())}
        self.imports = _local_imports(session.config.invocation_params.dir.resolve(), self.excluded)
        self.imports_digest = _inputs_digest(self.imports)

    def observe(self, code, offset):
        # Calls into any file the change edits count: the fix is the union of them.
        if code.co_filename not in self.watched or code.co_name == '<module>':
            return sys.monitoring.DISABLE
        # Main-thread calls, or calls on a thread this test started (a web test client's
        # server thread). Threads alive before its setup began belong to earlier tests.
        if self.active is not None and (threading.current_thread() is threading.main_thread()
                                        or (self.preexisting is not None
                                            and threading.get_ident() not in self.preexisting)):
            self.covered.add(self.active)

    def close(self):
        self.environment.stop()
        m = sys.monitoring
        m.set_events(self.slot, 0)
        m.register_callback(self.slot, m.events.PY_START, None)
        m.free_tool_id(self.slot)

    @pytest.hookimpl(hookwrapper=True, tryfirst=True)
    def pytest_runtest_setup(self, item):
        self.preexisting = {t.ident for t in threading.enumerate()}
        yield

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_call(self, item):
        self.active = item.nodeid
        try:
            yield
        finally:
            self.active = None

    @pytest.hookimpl(hookwrapper=True, tryfirst=True)
    def pytest_runtest_makereport(self, item, call):
        report = (yield).get_result()
        if report.when == 'call' or not report.passed:
            outcome = report.outcome
            if hasattr(report, 'wasxfail') or (report.failed and call.excinfo is None):
                # Strict XPASS has no wasxfail attribute and no call exception.
                outcome = 'nonstandard'
            if report.when == 'call' and outcome == 'failed':
                self.failure_sites[report.nodeid] = _failure_site(call.excinfo)
            self.reports.setdefault(report.nodeid, []).append([report.when, outcome])

    def pytest_sessionfinish(self, session, exitstatus):
        unchanged = (self.src.is_file() and all(p.is_file() for p in self.co.values())
                     and self._source_digest() == self.digest)
        failed = sorted(n for n in self.covered if self.reports.get(n) == [['call', 'failed']])
        if self._fixture_digest() != self.conftest_digest:
            raise pytest.UsageError('pytest configuration or conftest changed during run')
        if _inputs_digest(self.imports) != self.imports_digest:
            raise pytest.UsageError('local import changed during run')
        params = session.config.invocation_params
        args = iter(params.args)
        flags = []
        for arg in args:
            if arg == '--evidence-out':
                next(args, None)
            elif arg != '--collect-only' and not arg.startswith('--evidence-out='):
                flags.append(arg)
        invocation = json.dumps([str(params.dir), str(session.config.rootpath), flags])
        observed = _local_imports(params.dir.resolve(), self.excluded)
        late = {k: observed[k] for k in observed.keys() - self.imports.keys()}
        extra = dict(unbound_runtime_imports=len(late), runtime_imports_sha256=_inputs_digest(late),
                     runtime_imports={hashlib.sha256(str(k).encode()).hexdigest(): hashlib.sha256(p.read_bytes()).hexdigest()
                                      for k, p in late.items()},
                     imports_sha256=self.imports_digest, conftest_sha256=self.conftest_digest,
                     imports={hashlib.sha256(str(k).encode()).hexdigest(): hashlib.sha256(p.read_bytes()).hexdigest()
                              for k, p in self.imports.items()},
                     invocation_sha256=hashlib.sha256(invocation.encode()).hexdigest(),
                     environment_reads=dict(self.environment.reads),
                     collection_order=self.collection_order, collect_only=bool(session.config.option.collectonly),
                     source_path_sha256=hashlib.sha256(str(self.src).encode()).hexdigest(), co_sources=len(self.co))
        if self.files:
            if not all(p.is_file() for p in self.files.values()) or _inputs_digest(self.files) != self.inputs_digest:
                raise pytest.UsageError('evidence input changed during run')
            extra['inputs_sha256'] = self.inputs_digest
        with self.out.open('x', encoding='utf-8') as f:
            json.dump(dict(**extra, runtime=self.runtime, exit=int(exitstatus), source_sha256=self.digest, source_unchanged=unchanged,
                           test_files=self.test_files, execution_order=list(self.reports), nodes=self.reports,
                           failure_sites=self.failure_sites, covered=sorted(self.covered),
                           failed=failed if unchanged and exitstatus == 1 else []), f, sort_keys=True)