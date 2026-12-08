#!/usr/bin/env python3
"""Cross-platform CPU pipeline. Python 3.10+ launches automatic isolated setup.

python scripts/reproduce_results.py                # full pipeline (hours)
python scripts/reproduce_results.py --verify-only  # inspect saved evidence, no installs
python scripts/reproduce_results.py --smoke        # small wiring run, not headline results

Exit: 0 checks/comparisons passed, 1 execution failure, 2 evidence/numeric differences.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import zipfile
import urllib.request
import urllib.error
import socket
import ssl
import statistics
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
AGENTS = 'random,heuristic,bandit_context_free,bandit_contextual,bandit_discounted,q_learning,ppo,lagrangian_ppo'
METRICS = ('quality_compliance', 'budget_compliance', 'sla_compliance', 'meets_all',
           'mean_reward', 'mean_cost_usd', 'avg_quality', 'quality_attainment')
UV_VERSION = '0.11.2'
RUNTIME_VERSION = '3.13.12'
CORE = ('numpy', 'gymnasium', 'matplotlib', 'seaborn', 'pytest', 'torch', 'pandas', 'scipy')
REFERENCES = {
    'placeholder': ROOT / 'results_frozen_v2_test',
    'calibrated': ROOT / 'results/recalibrated_20261127/main_test',
}


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def guard():
    host = socket.gethostname().lower()
    cluster = (host.startswith('login') or host.endswith('.zaratan.umd.edu')
               or os.environ.get('INFRARL_ON_CLUSTER') == '1')
    if cluster and not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Use a local terminal or an allocated compute node, never a login node.')
    if any(os.environ.get(k) not in (None, '', '0') for k in
           ('SLURM_JOB_GPUS', 'SLURM_STEP_GPUS', 'SLURM_GPUS_ON_NODE', 'SLURM_GPUS')):
        raise RuntimeError('This reproduction requires CPU-only allocation.')


def fingerprints():
    files = set()
    for folder in ('infrarl', 'scripts', 'tests', 'data/benchmarks'):
        files.update(p for p in (ROOT / folder).rglob('*')
                     if p.is_file() and '__pycache__' not in p.parts
                     and p.suffix in ('.py', '.sh', '.sbatch', '.json', '.csv', '.txt', '.md'))
    files.add(ROOT / 'requirements.txt')
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(files)}


def assert_source_unchanged(expected):
    if fingerprints() != expected:
        raise RuntimeError('Source changed during reproduction; outputs are incomplete. Start a fresh run.')


def finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError('Nonfinite metric')
    return number


def validate_experiment(folder):
    """Reconstruct metrics/coverage from recorded episodes, not a success banner."""
    folder = Path(folder)
    config = json.loads((folder / 'experiment.json').read_text())
    agents = config['agents'].split(',')
    n = config['n_test'] if config['evaluation_split'] == 'test' else config['n_validation']
    expected = {(a, s) for a in agents for s in range(config['seeds'])}
    raw = read_csv(folder / 'summary_per_seed.csv')
    keys = [(r['agent'], int(r['seed'])) for r in raw]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError('Summary seed/inventory mismatch: ' + str(folder))
    if (config['validation_seed'], config['test_seed'], config['curve_split']) != (3000, 1000, 'validation'):
        raise ValueError('Invalid split provenance: ' + str(folder))
    if config['train_profile_seeds'] != list(range(2000, 2000 + config['seeds'])):
        raise ValueError('Invalid training seeds')
    episodes = read_csv(folder / 'episodes.csv')
    seen, grouped = set(), {key: [] for key in expected}
    for row in episodes:
        key = (row['agent'], int(row['seed']))
        triple = (*key, int(row['profile_idx']))
        if key not in expected or triple in seen or not 0 <= triple[2] < n:
            raise ValueError('Unexpected or duplicate episode')
        seen.add(triple)
        for col in ('quality', 'latency_ms', 'cost_usd', 'reward'):
            v = finite(row[col])
            if v < 0 or (col == 'quality' and v > 1) or (col == 'reward' and v > 1.1801):
                raise ValueError('Episode metric outside canonical bounds')
        flags = [row[k] for k in ('meets_quality', 'within_budget', 'meets_sla')]
        if any(v not in ('0', '1') for v in flags):
            raise ValueError('Invalid compliance flag')
        grouped[key].append(row)
    for row in raw:
        key = row['agent'], int(row['seed'])
        group = grouped[key]
        if len(group) != n:
            raise ValueError('Episode coverage mismatch')
        for metric in METRICS:
            finite(row[metric])
        for metric, flag in [('quality_compliance', 'meets_quality'),
                             ('budget_compliance', 'within_budget'), ('sla_compliance', 'meets_sla')]:
            if not math.isclose(float(row[metric]), sum(int(r[flag]) for r in group) / n, abs_tol=1e-10):
                raise ValueError('Episode/summary compliance mismatch')
        joint = sum(all(r[k] == '1' for k in ('meets_quality', 'within_budget', 'meets_sla')) for r in group) / n
        if not math.isclose(joint, float(row['meets_all']), abs_tol=1e-10):
            raise ValueError('Episode/summary joint compliance mismatch')
        # Episode serialization rounds reward to 4 dp, quality to 4 dp, cost to 1 dp.
        for metric, field, tolerance in [('mean_reward', 'reward', 5.1e-5),
                                          ('mean_cost_usd', 'cost_usd', .051),
                                          ('avg_quality', 'quality', 5.1e-5)]:
            if abs(statistics.mean(float(r[field]) for r in group) - float(row[metric])) > tolerance:
                raise ValueError('Episode/summary numeric mismatch: ' + metric)
    discrepancies = []
    aggregates = read_csv(folder / 'summary.csv')
    if len(aggregates) != len(agents) or {r['agent'] for r in aggregates} != set(agents):
        raise ValueError('Aggregate inventory mismatch')
    for row in aggregates:
        group = [r for r in raw if r['agent'] == row['agent']]
        for metric in METRICS:
            values = [finite(r[metric]) for r in group]
            for stat, value in [('mean', statistics.mean(values)),
                                ('std', statistics.stdev(values) if len(values) > 1 else None)]:
                if value is None:
                    continue
                actual = finite(row[f'{metric}_{stat}'])
                if abs(actual - value) > 1e-8:
                    discrepancies.append({'agent': row['agent'], 'metric': f'{metric}_{stat}',
                                          'recorded': actual, 'recomputed': value})
    curves = read_csv(folder / 'curves.csv')
    curve_keys = [(r['agent'], int(r['seed']), int(r['epoch'])) for r in curves]
    expected_curves = {(a, s, ep) for a, s in expected
                       for ep in range(1, config['budgets'][a]['epochs'] + 1)}
    if len(curve_keys) != len(expected_curves) or set(curve_keys) != expected_curves:
        raise ValueError('Curve coverage mismatch')
    for r in curves:
        finite(r['train_reward']); finite(r['eval_reward'])
    for name in ('stats.csv', 'figures/pareto_quality_vs_cost.png',
                 'figures/heatmap_meets_all_by_use_case.png', 'figures/compliance.png'):
        if not (folder / name).is_file() or not (folder / name).stat().st_size:
            raise ValueError('Missing/empty result: ' + name)
    if curves and not (folder / 'figures/learning_curves.png').is_file():
        raise ValueError('Missing learning curves')
    if config.get('ablate'):
        abl = read_csv(folder / 'ablations.csv')
        variants = {'full', 'no_hardware_awareness', 'no_precision_tuning', 'no_multitier', 'no_scaling_policy'}
        actual = [(r['variant'], int(r['seed'])) for r in abl]
        required = {(v, s) for v in variants for s in range(config['seeds'])}
        if len(actual) != len(required) or set(actual) != required:
            discrepancies.append({'artifact': 'ablations.csv', 'problem': 'Seed/variant coverage differs from experiment.json'})
        for r in abl:
            for metric in METRICS:
                finite(r[metric])
    return {'path': str(folder.relative_to(ROOT)) if folder.is_relative_to(ROOT) else str(folder),
            'episodes': len(episodes), 'per_seed_rows': len(raw),
            'aggregate_discrepancies': discrepancies}


def compare_runs(fresh, reference):
    """Compare per-seed metrics, avoiding the known inconsistent old aggregate."""
    a = {(r['agent'], r['seed']): r for r in read_csv(Path(fresh) / 'summary_per_seed.csv')}
    b = {(r['agent'], r['seed']): r for r in read_csv(Path(reference) / 'summary_per_seed.csv')}
    if a.keys() != b.keys():
        raise ValueError('Fresh/reference inventory mismatch')
    return [{'agent': key[0], 'seed': int(key[1]), 'metric': metric,
             'fresh': float(a[key][metric]), 'recorded': float(b[key][metric]),
             'absolute_difference': abs(float(a[key][metric]) - float(b[key][metric])),
             'numerically_equal_1e_9': abs(float(a[key][metric]) - float(b[key][metric])) <= 1e-9,
             'same_rounded_3dp': round(float(a[key][metric]), 3) == round(float(b[key][metric]), 3)}
            for key in sorted(a) for metric in METRICS]


def validate_aux(folder, kind, seeds=3):
    folder = Path(folder)
    if kind == 'sensitivity':
        rows = read_csv(folder / 'sensitivity.csv')
        labels = {'nominal', *(f'{axis}{factor}' for axis in ('q', 'l', 'c') for factor in (.8, .9, 1.1, 1.2))}
        required = {(a, s, label) for a in ('heuristic', 'bandit_contextual', 'ppo', 'lagrangian_ppo')
                    for s in range(seeds) for label in labels}
        keys = [(r['agent'], int(r['seed']), r['perturbation']) for r in rows]
        cols = METRICS
    elif kind == 'drift':
        rows = read_csv(folder / 'drift.csv')
        required = {(s, i) for s in range(seeds) for i in range(1000)}
        keys = [(int(r['seed']), int(r['step'])) for r in rows]
        cols = ('reward_static', 'reward_online')
    else:
        rows = read_csv(folder / 'online_dual_trace.csv')
        required = {(s, i) for s in range(seeds) for i in range(40)}
        keys = [(int(r['seed']), int(r['epoch'])) for r in rows]
        cols = ('lambda', 'measured_compliance', 'mean_reward', 'target')
    if len(keys) != len(required) or set(keys) != required:
        raise ValueError(kind + ' row coverage mismatch')
    for row in rows:
        for col in cols:
            finite(row[col])
    return {'kind': kind, 'rows': len(rows)}


def compare_csv(fresh, reference, keys, columns):
    """Report exact-with-tolerance and displayed rounding, never substitute old values."""
    def indexed(path):
        rows = read_csv(path)
        index = {tuple(r[k] for k in keys): r for r in rows}
        if len(index) != len(rows):
            raise ValueError('Duplicate comparison keys: ' + str(path))
        return index
    a, b = indexed(fresh), indexed(reference)
    if a.keys() != b.keys():
        return {'comparable': False, 'reason': 'Different row/key coverage',
                'fresh_rows': len(a), 'recorded_rows': len(b)}
    differences = []
    for key in sorted(a):
        for metric in columns:
            fresh_value, old_value = finite(a[key][metric]), finite(b[key][metric])
            if abs(fresh_value - old_value) > 1e-9:
                differences.append({'key': list(key), 'metric': metric,
                                    'fresh': fresh_value, 'recorded': old_value,
                                    'absolute_difference': abs(fresh_value - old_value)})
    return {'comparable': True, 'rows': len(a), 'different_1e_9': len(differences),
            'differences': differences}


def run_logged(command, log, env, accepted=(0,)):
    """Stream output while preserving nonzero status (no shell pipeline)."""
    print('+', ' '.join(map(str, command)), flush=True)
    start = time.monotonic()
    with Path(log).open('x', encoding='utf-8') as handle:
        process = subprocess.Popen(list(map(str, command)), cwd=ROOT, env=env,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        try:
            for line in process.stdout:
                print(line, end='', flush=True); handle.write(line)
            code = process.wait()
        except BaseException:
            process.terminate(); process.wait(); raise
        finally:
            process.stdout.close()
    result = {'command': list(map(str, command)), 'exit_code': code,
              'elapsed_seconds': time.monotonic() - start, 'log': str(log)}
    try:
        import resource
        result['cumulative_child_peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)
    except ImportError:
        pass
    if code not in accepted:
        error = RuntimeError(f'Command exited {code}; see {log}')
        error.command_result = result
        raise error
    return result


def environment_executable(folder, system=None):
    """A venv's interpreter location differs on native Windows."""
    return Path(folder) / ('Scripts/python.exe' if (system or platform.system()) == 'Windows' else 'bin/python')


def uv_wheel_matches(filename, system, machine, libc='glibc'):
    machine = machine.lower()
    arch = {'amd64': 'x86_64', 'x64': 'x86_64', 'arm64': 'aarch64'}.get(machine, machine)
    if system == 'Windows':
        suffix = {'x86_64': 'win_amd64.whl', 'aarch64': 'win_arm64.whl'}.get(arch)
        return bool(suffix and filename.endswith(suffix))
    if system == 'Darwin':
        suffix = {'x86_64': '_x86_64.whl', 'aarch64': '_arm64.whl'}.get(arch)
        return bool(suffix and 'macosx_' in filename and filename.endswith(suffix))
    if system == 'Linux':
        family = 'musllinux_' if libc == 'musl' else 'manylinux_'
        return family in filename and filename.endswith('_' + arch + '.whl')
    return False


def certificate_contexts():
    """Additional verified trust stores; never turn off certificate/hostname checks."""
    paths = []
    if os.environ.get('SSL_CERT_FILE'):
        paths.append(Path(os.environ['SSL_CERT_FILE']))
    if platform.system() == 'Darwin':
        paths.append(Path('/etc/ssl/cert.pem'))
    try:
        import certifi
        paths.append(Path(certifi.where()))
    except ImportError:
        pass
    seen = set()
    for path in paths:
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        try:
            context = ssl.create_default_context(cafile=str(path))
        except (OSError, ssl.SSLError):
            continue
        yield str(path), context


def certificate_failure(error):
    reason = error.reason if isinstance(error, urllib.error.URLError) else error
    return isinstance(reason, (ssl.SSLCertVerificationError, ssl.CertificateError))


def download(url, path):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    request = urllib.request.Request(url, headers={'User-Agent': 'InfraRL-reproduction'})
    def attempt(context=None):
        options = {} if context is None else {'context': context}
        with urllib.request.urlopen(request, timeout=60, **options) as response, path.open('xb') as output:
            shutil.copyfileobj(response, output)
    try:
        attempt()
        return
    except (urllib.error.URLError, ssl.SSLError) as error:
        if not certificate_failure(error):
            raise
        last_error = error
    # python.org macOS installations may not have populated their default CA store.
    for trust_source, context in certificate_contexts():
        if context.verify_mode != ssl.CERT_REQUIRED or not context.check_hostname:
            raise RuntimeError('Refusing an insecure certificate context')
        try:
            attempt(context)
            print('HTTPS verified using CA bundle:', trust_source, flush=True)
            return
        except (urllib.error.URLError, ssl.SSLError) as error:
            if not certificate_failure(error):
                raise
            last_error = error
    raise RuntimeError('HTTPS certificate verification failed with all available trusted CA bundles. '
                       'Set SSL_CERT_FILE to a trusted CA file or configure your Python certificates; '
                       'certificate verification was not disabled.') from last_error


def bootstrap_uv(out):
    """Get the pinned official PyPI binary wheel without pip, shell or administrator rights."""
    folder = out / 'bootstrap'; folder.mkdir()
    metadata_path = folder / 'uv-pypi.json'
    download(f'https://pypi.org/pypi/uv/{UV_VERSION}/json', metadata_path)
    release = json.loads(metadata_path.read_text(encoding='utf-8'))
    system, machine = platform.system(), platform.machine()
    libc = platform.libc_ver()[0] or 'musl'
    wheels = [r for r in release['urls'] if r['packagetype'] == 'bdist_wheel'
              and uv_wheel_matches(r['filename'], system, machine, libc)]
    if not wheels:
        raise RuntimeError(f'No uv {UV_VERSION} binary for {system}/{machine}; no system environment was changed.')
    selected = sorted(wheels, key=lambda r: r['filename'])[0]
    archive = folder / selected['filename']
    download(selected['url'], archive)
    if sha(archive) != selected['digests']['sha256']:
        raise RuntimeError('Bootstrap wheel checksum mismatch; refusing to execute it.')
    executable = folder / ('uv.exe' if system == 'Windows' else 'uv')
    # Extract only the binary, never arbitrary paths from a downloaded archive.
    with zipfile.ZipFile(archive) as z:
        names = [name for name in z.namelist() if name.rsplit('/', 1)[-1] == executable.name]
        if len(names) != 1:
            raise RuntimeError('Unexpected uv wheel binary layout')
        with executable.open('xb') as output:
            output.write(z.read(names[0]))
    if system != 'Windows':
        executable.chmod(0o755)
    save(folder / 'bootstrap.json', {'version': UV_VERSION, 'url': selected['url'],
                                    'wheel_sha256': sha(archive), 'binary_sha256': sha(executable),
                                    'system': system, 'machine': machine})
    return str(executable)


def core_pins():
    pins = {}
    for line in (ROOT / 'requirements.txt').read_text(encoding='utf-8').splitlines():
        line = line.split('#')[0].strip()
        if '==' in line:
            name = line.split('==')[0]
            if name in CORE:
                pins[name] = line
    if set(pins) != set(CORE):
        raise RuntimeError('Core requirements need exact pins; refusing guessed dependency versions.')
    return pins


def environment_python(out, env, requested=None, no_install=False):
    probe = '; '.join(['import importlib,sys', 'assert sys.version_info >= (3,10)',
                       *[f'importlib.import_module({name!r})' for name in CORE]])
    # Default is a clean managed environment, independent of the caller's .venv.
    if requested or no_install:
        candidate = requested or sys.executable
        if Path(candidate).is_file():
            check = subprocess.run([candidate, '-c', probe], cwd=ROOT, env=env,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if check.returncode == 0:
                return str(Path(candidate).absolute()), []
        raise RuntimeError('Selected environment lacks required imports; it was not changed. '
                           'Omit --no-install/--python for automatic isolated setup.')
    pins = core_pins()
    print('Creating an isolated Python runtime and dependencies for this run.', flush=True)
    uv = bootstrap_uv(out)
    env.update(UV_CACHE_DIR=str(out / 'package-cache'),
               UV_PYTHON_INSTALL_DIR=str(out / 'python-runtime'), UV_NO_CONFIG='1')
    target = out / 'environment'
    commands = [run_logged([uv, 'venv', '--managed-python', '--python', RUNTIME_VERSION, str(target)],
                           out / 'environment-create.log', env)]
    interpreter = str(environment_executable(target))
    command = [uv, 'pip', 'install', '--python', interpreter, '--no-build', pins['torch']]
    # macOS CPU wheels use PyPI; Linux and Windows use the CPU wheel index.
    if platform.system() != 'Darwin':
        command += ['--index-url', 'https://download.pytorch.org/whl/cpu']
    commands.append(run_logged(command, out / 'environment-torch.log', env))
    commands.append(run_logged([uv, 'pip', 'install', '--python', interpreter, '--no-build',
                                *[pins[name] for name in CORE if name != 'torch']],
                               out / 'environment-packages.log', env))
    subprocess.run([interpreter, '-c', probe], cwd=ROOT, env=env, check=True)
    version_check = ('import importlib.metadata as m,json;print(json.dumps({' +
                     ','.join(repr(name) + ':m.version(' + repr(name) + ')' for name in CORE) + '}))')
    versions = json.loads(subprocess.check_output([interpreter, '-c', version_check], env=env, text=True))
    if any(versions[name].split('+')[0] != pins[name].split('==')[1] for name in CORE):
        raise RuntimeError('Installed dependencies differ from repository pins; refusing silent substitutions.')
    return interpreter, commands


def test_arguments(interpreter, out, system=None):
    command = [interpreter, '-m', 'pytest', '-ra', 'tests', '-p', 'no:cacheprovider',
               '--junitxml=' + str(out / 'tests.xml')]
    excluded = []
    if ((system or platform.system()) in ('Windows', 'Darwin') or not shutil.which('bash')
            or not shutil.which('git') or not shutil.which('sha256sum')):
        excluded = [{'path': 'tests/test_zaratan_workflow.py',
                     'reason': 'Linux/Bash cluster tests require GNU tools such as sha256sum; excluded from this platform, not from the scientific pipeline.'}]
        command += ['--ignore=tests/test_zaratan_workflow.py']
    return command, excluded


def create_profiles(folder, settings):
    """Export fresh seeded inputs used by the existing deterministic generators."""
    from dataclasses import asdict
    from infrarl.simulator.profiles import generate_profiles
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=False)
    datasets = [(f'train_{2000+s}', settings['n_train'], 2000+s) for s in range(settings['seeds'])]
    datasets.append(('validation_3000', settings['n_validation'], 3000))
    if settings['include_test']:
        datasets.append(('test_1000', settings['n_test'], 1000))
    manifest = {'method': 'generate_profiles(n, seed)',
                'usage': 'Worker processes load these exported profiles when seed/count match; auxiliary scenarios use the existing seeded generators.',
                'datasets': []}
    for name, n, seed in datasets:
        rows = [{'profile_idx': i, **asdict(p)} for i, p in enumerate(generate_profiles(n, seed))]
        path = folder / (name + '.csv')
        with path.open('x', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        manifest['datasets'].append({'file': path.name, 'seed': seed, 'profiles': n, 'sha256': sha(path)})
    save(folder / 'datasets.json', manifest)


def install_profile_inputs(folder):
    """Let existing entry points consume this run's exported data without source edits."""
    import importlib
    profiles = importlib.import_module('infrarl.simulator.profiles')
    folder = Path(folder)
    manifest = json.loads((folder / 'datasets.json').read_text(encoding='utf-8'))
    datasets = {(r['profiles'], r['seed']): r for r in manifest['datasets']}
    original = profiles.generate_profiles
    def generate(n=1000, seed=0):
        record = datasets.get((n, seed))
        if record is None:
            return original(n, seed)  # e.g. verification probes and online-adaptation streams
        name = record['file']
        if Path(name).name != name:
            raise ValueError('Invalid generated dataset filename')
        path = folder / name
        if sha(path) != record['sha256']:
            raise ValueError('Generated profile data changed: ' + name)
        rows = read_csv(path)
        if len(rows) != n or [int(r['profile_idx']) for r in rows] != list(range(n)):
            raise ValueError('Generated profile row coverage mismatch')
        return [profiles.Profile(**{k: (v if k in ('use_case', 'data_sensitivity') else float(v))
                                    for k, v in row.items() if k != 'profile_idx'}) for row in rows]
    profiles.generate_profiles = generate


def worker(sim, module, arguments):
    """Separate process: change simulator dictionaries in memory, never edit source."""
    guard()
    sys.path.insert(0, str(ROOT))
    if module == '__profiles__':
        create_profiles(arguments[0], json.loads(arguments[1])); return
    import torch
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    from webdemo.sim_versions import apply
    apply(sim)
    if os.environ.get('INFRARL_PROFILE_DIR'):
        install_profile_inputs(os.environ['INFRARL_PROFILE_DIR'])
    import runpy
    sys.argv = [module, *arguments]
    if module.endswith('.py'):
        runpy.run_path(str(ROOT / module), run_name='__main__')
    else:
        runpy.run_module(module, run_name='__main__')


def audit_recorded(manifest):
    manifest['reference_sha256'] = {}
    for sim, folder in REFERENCES.items():
        manifest['reference_sha256'][sim] = {p.relative_to(ROOT).as_posix(): sha(p) for p in folder.rglob('*') if p.is_file()}
        result = validate_experiment(folder)
        result['simulator'] = sim
        manifest['recorded_validation'].append(result)
        print('  Recorded aggregate/config discrepancies:', len(result['aggregate_discrepancies']), flush=True)
        raw = read_csv(folder / 'summary_per_seed.csv')
        print('\nRECORDED', sim, '(recomputed from per-seed files; not fresh training)')
        for agent in AGENTS.split(','):
            group = [r for r in raw if r['agent'] == agent]
            print(f"  {agent:23} meets_all={statistics.mean(float(r['meets_all']) for r in group):.4f}")
    # Also check the other published run families and diagnostic coverage.
    for name in ('results/NEW_DEVELOPMENT_RUN', 'results_frozen_v1',
                 'results/final_20261125/main_test', 'results/final_20261125/main_validation',
                 'results/recalibrated_20261127/main_validation',
                 'results/final_20261125/ablate_ppo', 'results/final_20261125/ablate_lagrangian_ppo',
                 'results/recalibrated_20261127/ablate_lagrangian_ppo',
                 'results/local/review_407xb1LL/ppo_ablations_small_20261114T165426Z'):
        manifest['recorded_validation'].append(validate_experiment(ROOT / name))
    manifest['recorded_auxiliary'] = []
    for base in (ROOT / 'results_sensitivity_v1', ROOT / 'results/recalibrated_20261127/sensitivity'):
        manifest['recorded_auxiliary'].append(validate_aux(base, 'sensitivity'))
    for name in ('drift_contextual', 'drift_contextual_full', 'drift_discounted', 'drift_discounted_full'):
        manifest['recorded_auxiliary'].append(validate_aux(ROOT / 'results/recalibrated_20261127' / name, 'drift'))
    manifest['recorded_checks'] = []
    for name in ('results/recalibrated_20261127/verification.json',
                 'results/local/20261114T163547Z_checks/verification.json'):
        data = json.loads((ROOT / name).read_text())
        if any(data[k]['n_failed'] for k in ('masks', 'simulator', 'reward', 'determinism')):
            raise ValueError('Saved verification has failures: ' + name)
        manifest['recorded_checks'].append({'path': name, 'sha256': sha(ROOT / name), 'verification_passed': True})
    for name in ('results/calibration_v1', 'results/local/20261114T163547Z_checks/calibration'):
        folder = ROOT / name
        summary = json.loads((folder / 'summary.json').read_text())
        rows = read_csv(folder / 'residuals.csv')
        for status, count in summary['counts'].items():
            if count != sum(r['status'] == status for r in rows):
                raise ValueError('Saved calibration counts disagree')
        manifest['recorded_checks'].append({'path': name, 'outcome': summary['outcome'],
                                            'complete': summary['complete'], 'rows': len(rows)})
    examples = read_csv(ROOT / 'results/local/20261114T163547Z_checks/exemplars/profile_exemplars.csv')
    if len(examples) != 6 or len({r['use_case'] for r in examples}) != 6:
        raise ValueError('Saved exemplars do not cover six use cases')
    print('Recorded experiment/diagnostic coverage checked.', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--verify-only', action='store_true')
    mode.add_argument('--smoke', action='store_true')
    parser.add_argument('--compare-recorded', action='store_true', help='Also audit/compare optional saved historical results')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--python', help='Existing interpreter; never installs into it')
    parser.add_argument('--no-install', action='store_true', help='Use the launching interpreter without installing; fail if dependencies are missing')
    parser.add_argument('--worker', nargs=3, metavar=('SIM', 'MODULE', 'JSON_ARGS'), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        worker(args.worker[0], args.worker[1], json.loads(args.worker[2])); return 0
    guard()
    if args.threads < 1:
        parser.error('--threads must be positive')
    os.chdir(ROOT)
    out = ROOT / 'results/local' / ('reproduce_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:6])
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
               OPENBLAS_NUM_THREADS=str(args.threads), NUMEXPR_NUM_THREADS=str(args.threads),
               CUDA_VISIBLE_DEVICES='', MPLBACKEND='Agg', PYTHONDONTWRITEBYTECODE='1',
               PYTHONHASHSEED='0', PYTHONUTF8='1', PYTHONPATH=str(ROOT),
               MPLCONFIGDIR=str(out / 'matplotlib'), INFRARL_RUNTIME_CACHE=str(out / 'runtime-cache'),
               INFRARL_PROFILE_DIR=str(out / 'data'))
    git_state = {}
    for key, arguments in [('head', ['rev-parse', 'HEAD']), ('branch', ['branch', '--show-current']),
                           ('status', ['status', '--porcelain', '--untracked-files=all'])]:
        try:
            git_state[key] = subprocess.check_output(['git', '-C', str(ROOT), *arguments], text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            git_state[key] = None
    manifest = {'git_observed_at_start': git_state, 'started_utc': datetime.now(timezone.utc).isoformat(), 'status': 'running',
                'label': 'PROVISIONAL_UNCALIBRATED', 'mode': 'verify-only' if args.verify_only else 'smoke' if args.smoke else 'full',
                'source_sha256': fingerprints(), 'platform': platform.platform(),
                'commands': [], 'comparisons': [], 'auxiliary_comparisons': [], 'fresh_validation': [], 'recorded_validation': [],
                'limitations': ['Exact fresh-training equality across machines is not guaranteed.',
                               'Original frozen-v2 aggregates/ablation seeds are inconsistent.',
                               'Q-learning retains the audited frozen-evaluation history defect.',
                               'Refit is partial; independent calibration holdouts remain missing.',
                               'Saved online-dual raw trace is missing; new output is exploratory.']}
    print('Results:', out, '\nStatus: PROVISIONAL_UNCALIBRATED', flush=True)
    print('Fresh data -> CPU training -> validated results. Full mode can take many hours.', flush=True)
    save(out / 'manifest.json', manifest)
    started = time.monotonic()
    try:
        if not args.verify_only:
            import tarfile
            with tarfile.open(out / 'source_snapshot.tar.gz', 'w:gz') as archive:
                for name in manifest['source_sha256']:
                    archive.add(ROOT / name, arcname=name, recursive=False)
        if args.verify_only or args.compare_recorded:
            audit_recorded(manifest)
        if not args.verify_only:
            interpreter, provisioning = environment_python(out, env, args.python, args.no_install)
            manifest['commands'].extend(provisioning)
            metadata_code = ('import sys,importlib.metadata,json;print(json.dumps({'
                             '"python":sys.version,"executable":sys.executable,'
                             '"packages":{d.metadata["Name"]:d.version for d in importlib.metadata.distributions()}}))')
            manifest['environment'] = json.loads(subprocess.check_output([interpreter, '-c', metadata_code], env=env, text=True))
            manifest['environment']['version_policy'] = 'Default: clean managed Python and core repository pins, independent of caller packages. Explicit --python/--no-install overrides are recorded, never modified.'
            # uv environments can have working dependencies without pip itself.
            check_code = """import importlib.metadata as m
from packaging.requirements import Requirement
issues=[]
for d in m.distributions():
    for text in d.requires or []:
        req=Requirement(text)
        if req.marker and not req.marker.evaluate({'extra':''}):
            continue
        try:
            actual=m.version(req.name)
        except m.PackageNotFoundError:
            issues.append(f'{d.metadata["Name"]}: missing {req.name}')
            continue
        if req.specifier and not req.specifier.contains(actual,prereleases=True):
            issues.append(f'{d.metadata["Name"]}: needs {req}, found {actual}')
print('Dependency consistency:', 'PASS' if not issues else '\\n'.join(issues))
raise SystemExit(bool(issues))
"""
            manifest['commands'].append(run_logged([interpreter, '-c', check_code], out / 'dependency-check.log', env))
            test_command, excluded = test_arguments(interpreter, out)
            manifest['tests_excluded_for_platform'] = excluded
            manifest['commands'].append(run_logged(test_command, out / 'tests.log', env))
            import xml.etree.ElementTree as ET
            suites = list(ET.parse(out / 'tests.xml').getroot().iter('testsuite'))
            if not suites or sum(int(s.get('skipped', '0')) for s in suites):
                raise RuntimeError('Numerical tests were skipped; full coverage required.')
            def auxiliary_compare(sim, filename, fresh, reference, keys, columns):
                if not args.compare_recorded:
                    return
                if not reference.is_file():
                    result = {'comparable': False, 'reason': 'No recorded reference artifact'}
                else:
                    result = compare_csv(fresh, reference, keys, columns)
                save(fresh.parent / ('comparison-' + filename + '.json'), result)
                manifest['auxiliary_comparisons'].append({
                    'simulator': sim, 'artifact': str(fresh.relative_to(out)),
                    **{k: v for k, v in result.items() if k != 'differences'}})

            def execute(sim, module, arguments, name, accepted=(0,)):
                assert_source_unchanged(manifest['source_sha256'])
                cmd = [interpreter, str(Path(__file__).resolve()), '--worker', sim, module, json.dumps(list(map(str, arguments)))]
                manifest['commands'].append(run_logged(cmd, out / (name + '.log'), env, accepted))
                save(out / 'manifest.json', manifest)
            data_settings = {'n_train': 50 if args.smoke else 1000, 'n_validation': 50 if args.smoke else 1000,
                             'n_test': 1000, 'seeds': 1 if args.smoke else 3, 'include_test': not args.smoke}
            execute('calibrated', '__profiles__', [out / 'data', json.dumps(data_settings)], 'create-data')
            manifest['generated_data'] = json.loads((out / 'data/datasets.json').read_text(encoding='utf-8'))
            for sim in ('placeholder', 'calibrated'):
                base = out / sim; base.mkdir()
                execute(sim, 'infrarl.evaluation.verify', ['--out', base / 'verification.json'], sim + '-verification')
                v = json.loads((base / 'verification.json').read_text())
                if any(v[k]['n_failed'] for k in ('masks', 'simulator', 'reward', 'determinism')):
                    raise RuntimeError('Verification failed')
                execute(sim, 'scripts/run_calibration.py', ['--out', base / 'calibration'], sim + '-calibration', (0, 1, 2))
                manifest.setdefault('calibration', {})[sim] = json.loads((base / 'calibration/summary.json').read_text())['outcome']
                execute(sim, 'scripts/external_reference_check.py', [], sim + '-external-references')
                execute(sim, 'scripts/generate_profile_exemplars.py', ['--out', base / 'exemplars'], sim + '-exemplars')
                exemplars = read_csv(base / 'exemplars/profile_exemplars.csv')
                if len(exemplars) != 6 or len({r['use_case'] for r in exemplars}) != 6:
                    raise RuntimeError('Exemplar coverage mismatch')
                common = ['--agents', AGENTS, '--seeds', '1' if args.smoke else '3']
                if args.smoke:
                    common += ['--n-train', '50', '--n-validation', '50', '--epochs', '1']
                for split in (('validation',) if args.smoke else ('validation', 'test')):
                    dest = base / ('main_' + split)
                    execute(sim, 'infrarl.evaluation.run_experiment', [*common, '--evaluation-split', split, '--out', dest], sim + '-' + split)
                    result = validate_experiment(dest)
                    if result['aggregate_discrepancies']:
                        raise RuntimeError('Fresh aggregate mismatch')
                    manifest['fresh_validation'].append(result)
                    if split == 'test' and args.compare_recorded:
                        comparison = compare_runs(dest, REFERENCES[sim]); save(base / 'comparison.json', comparison)
                        manifest['comparisons'].append({'simulator': sim, 'metrics': len(comparison),
                                                       'different_1e_9': sum(not r['numerically_equal_1e_9'] for r in comparison),
                                                       'different_rounded_3dp': sum(not r['same_rounded_3dp'] for r in comparison)})
                if args.smoke:
                    continue
                for agent in ('ppo', 'lagrangian_ppo'):
                    dest = base / ('ablate_' + agent)
                    execute(sim, 'infrarl.evaluation.run_experiment',
                            ['--agents', agent, '--ablate', agent, '--seeds', '3', '--evaluation-split', 'test', '--out', dest],
                            sim + '-ablate-' + agent)
                    result = validate_experiment(dest)
                    if result['aggregate_discrepancies']:
                        raise RuntimeError('Fresh ablation/configuration mismatch')
                    manifest['fresh_validation'].append(result)
                    ref = (ROOT / 'results_frozen_v2_test/ablations.csv' if sim == 'placeholder' and agent == 'lagrangian_ppo'
                           else ROOT / 'results/final_20261125/ablate_ppo/ablations.csv' if sim == 'placeholder'
                           else ROOT / 'results/recalibrated_20261127' / ('ablate_' + agent) / 'ablations.csv')
                    auxiliary_compare(sim, 'ablations', dest / 'ablations.csv', ref, ('agent', 'variant', 'seed'), METRICS)
                dest = base / 'sensitivity'
                execute(sim, 'infrarl.evaluation.sensitivity',
                        ['--agents', 'heuristic,bandit_contextual,ppo,lagrangian_ppo', '--seeds', '3', '--out', dest], sim + '-sensitivity')
                manifest['fresh_validation'].append(validate_aux(dest, 'sensitivity'))
                ref = (ROOT / 'results_sensitivity_v1/sensitivity.csv' if sim == 'placeholder'
                       else ROOT / 'results/recalibrated_20261127/sensitivity/sensitivity.csv')
                auxiliary_compare(sim, 'sensitivity', dest / 'sensitivity.csv', ref, ('agent', 'seed', 'perturbation'), METRICS)
                execute(sim, 'scripts/plot_sensitivity.py', ['--src', dest / 'sensitivity.csv', '--out', dest / 'sensitivity.png'], sim + '-plot-sensitivity')
                for agent in ('contextual', 'discounted'):
                    for full in (False, True):
                        name = 'drift_' + agent + ('_full' if full else '')
                        arguments = ['--agent', agent, '--seeds', '3', '--weeks', '4', '--per-week', '250', '--pretrain-n', '500', '--out', base / name]
                        if full:
                            arguments += ['--drift-acc-req', '--drift-budget', '--drift-reward']
                        execute(sim, 'infrarl.online.drift', arguments, sim + '-' + name)
                        manifest['fresh_validation'].append(validate_aux(base / name, 'drift'))
                        ref = ROOT / ('results/final_20261125' if sim == 'placeholder' else 'results/recalibrated_20261127') / name / 'drift.csv'
                        auxiliary_compare(sim, 'drift', base / name / 'drift.csv', ref, ('seed', 'step'), ('reward_static', 'reward_online'))
            if not args.smoke:
                dest = out / 'calibrated/online_dual_exploratory'
                execute('calibrated', 'infrarl.online.online_dual', ['--seeds', '3', '--out', dest], 'online-dual-exploratory')
                manifest['fresh_validation'].append(validate_aux(dest, 'dual'))
            assert_source_unchanged(manifest['source_sha256'])
        differences = (any(r['aggregate_discrepancies'] for r in manifest['recorded_validation'])
                       or any(r['different_1e_9'] for r in manifest['comparisons'])
                       or any(not r['comparable'] or r.get('different_1e_9') for r in manifest['auxiliary_comparisons']))
        manifest['status'] = 'completed_with_differences' if differences else 'completed'
        manifest['exit_code'] = 2 if differences else 0
    except BaseException as exc:
        if hasattr(exc, 'command_result'):
            manifest['commands'].append(exc.command_result)
        manifest.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=str(exc), exit_code=130 if isinstance(exc, KeyboardInterrupt) else 1)
        print('\nINCOMPLETE:', exc, file=sys.stderr)
    finally:
        manifest.update(ended_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic() - started)
        manifest['execution_complete'] = manifest['status'] in ('completed', 'completed_with_differences')
        manifest['exact_historical_reproduction_claimed'] = False
        manifest['source_capture_timing'] = 'Captured at this run start; not asserted to be the source of historical experiments.'
        manifest['threads'] = {k: env[k] for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}
        manifest['policy_device'] = 'cpu'
        manifest['deterministic_algorithms_requested'] = not args.verify_only
        manifest['artifact_sha256'] = {p.relative_to(out).as_posix(): sha(p) for p in sorted(out.rglob('*'))
                                      if p.is_file() and p.name != 'manifest.json'
                                      and not any(part in ('environment', 'runtime-cache', 'matplotlib', 'bootstrap', 'python-runtime', 'package-cache') for part in p.relative_to(out).parts)}
        save(out / 'manifest.json', manifest)
        (out / 'RESULTS_STATUS.txt').write_text('PROVISIONAL_UNCALIBRATED\n' + manifest['status'] + '\n'
            'Recorded results are archived evidence; fresh results are separate.\n'
            'Historical artifact inconsistencies and numeric differences are not silently accepted.\n'
            'See manifest.json and each comparison.json; no claim of byte-identical retraining.\n')
        # Include the final status file in the manifest as well.
        manifest['artifact_sha256']['RESULTS_STATUS.txt'] = sha(out / 'RESULTS_STATUS.txt')
        save(out / 'manifest.json', manifest)
    print('\nStatus:', manifest['status'], '\nResults:', out)
    print('Exit 2 means evidence/numeric differences, not a successful exact reproduction.')
    return manifest['exit_code']


if __name__ == '__main__':
    if sys.version_info < (3, 10):
        raise SystemExit('Python 3.10+ is required to launch; the script provisions its own research environment.')
    raise SystemExit(main())
