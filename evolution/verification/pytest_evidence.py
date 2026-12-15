"""Opt-in, single-process pytest evidence for trusted historical regression tests."""
import hashlib
import json
import platform
from pathlib import Path
import sys
import threading

import pytest


def pytest_addoption(parser):
    parser.addoption('--evidence-source', type=Path, help='Python source to observe')
    parser.addoption('--evidence-out', type=Path, help='Fresh local JSON report path')


def pytest_configure(config):
    src = config.getoption('evidence_source')
    out = config.getoption('evidence_out')
    if src is None and out is None:
        return
    if not (src and out and src.is_file() and not out.exists()):
        raise pytest.UsageError('provide an existing --evidence-source and fresh --evidence-out')
    if not hasattr(sys, 'monitoring') or getattr(config.option, 'numprocesses', None):
        raise pytest.UsageError('evidence requires single-process CPython 3.12+')
    observer = Observer(src.resolve(), out.resolve())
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


class Observer:
    active = None

    def __init__(self, src, out):
        self.src, self.out = src, out
        self.digest = hashlib.sha256(src.read_bytes()).hexdigest()
        # Capture before collection: tests may temporarily patch platform attributes.
        self.runtime = dict(implementation=sys.implementation.name, python=platform.python_version(),
                            platform=sys.platform, machine=platform.machine(), pytest=pytest.__version__)
        self.covered = set()
        self.reports = {}
        self.test_files = {}
        self.failure_sites = {}
        m = sys.monitoring
        self.slot = next((i for i in (3, 4) if m.get_tool(i) is None), None)
        if self.slot is None:
            raise pytest.UsageError('no free monitoring slot')
        m.use_tool_id(self.slot, 'pytest-evidence')
        m.register_callback(self.slot, m.events.PY_START, self.observe)
        m.set_events(self.slot, m.events.PY_START)

    def pytest_collection_finish(self, session):
        # Bind each node to its test module, without exporting checkout paths.
        digests = {}
        for item in session.items:
            if item.path not in digests:
                digests[item.path] = hashlib.sha256(item.path.read_bytes()).hexdigest()
            self.test_files[item.nodeid] = digests[item.path]

    def observe(self, code, offset):
        if code.co_filename != str(self.src) or code.co_name == '<module>':
            return sys.monitoring.DISABLE
        if self.active is not None and threading.current_thread() is threading.main_thread():
            self.covered.add(self.active)

    def close(self):
        m = sys.monitoring
        m.set_events(self.slot, 0)
        m.register_callback(self.slot, m.events.PY_START, None)
        m.free_tool_id(self.slot)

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
        unchanged = self.src.is_file() and hashlib.sha256(self.src.read_bytes()).hexdigest() == self.digest
        failed = sorted(n for n in self.covered if self.reports.get(n) == [['call', 'failed']])
        with self.out.open('x', encoding='utf-8') as f:
            json.dump(dict(runtime=self.runtime, exit=int(exitstatus), source_sha256=self.digest, source_unchanged=unchanged,
                           test_files=self.test_files, execution_order=list(self.reports), nodes=self.reports,
                           failure_sites=self.failure_sites, covered=sorted(self.covered),
                           failed=failed if unchanged and exitstatus == 1 else []), f, sort_keys=True)