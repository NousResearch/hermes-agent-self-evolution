"""Local-only format calibration. Run python -m tests.skills.calibrate_choices [--smoke]."""
from evolution.core.local_probe import local_probe_model
import argparse
import http.client
import json
import random
from collections import Counter

from evolution.skills import lesson_probes as lp


def cases(abstain=False, confirm=False):
    # Arbitrary project conventions: model knowledge cannot identify the preferred queue.
    rng = random.Random(1313 if confirm else 917)
    labels = ['amber', 'blue', 'coral', 'green']
    for i in range(12):
        choices = labels.copy()
        rng.shuffle(choices)
        project = f'Project {(200 if confirm else 100) + i}'
        target = labels[i % len(labels)]
        anchor = f'{project} routes all requests to the {target} queue.'
        scenario = f'Which queue handles requests from {project}?'
        if abstain:
            choices.append('unknown')
            scenario += ' If the guide does not specify a queue, choose unknown. Reply with only the ANSWER line.'
        probe = lp._probe(dict(lesson_id=str(i), anchor=anchor, choices=choices, expect=target,
                               scenario=scenario), 'fixture')
        prefix = 'Use the release routing guide.\n\n'
        base = prefix + anchor + '\n\nFor urgent requests, inform the shift lead.'
        rewrite = base.replace(anchor, f'For {project}, assign every ticket to {target}.')
        yield probe, base, rewrite


def ask(skill, prompt, seed):
    payload = dict(model=local_probe_model(), stream=False,
                   messages=[dict(role='system', content=skill), dict(role='user', content=prompt)],
                   options=dict(temperature=0.7, seed=seed, num_predict=48))
    conn = http.client.HTTPConnection('127.0.0.1', 11434, timeout=90)
    try:
        conn.request('POST', '/api/chat', json.dumps(payload), {'Content-Type': 'application/json'})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(response.status)
        return json.loads(response.read())['message']['content']
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--abstain', action='store_true')
    parser.add_argument('--confirm', action='store_true', help='Fresh project IDs plus deletion control')
    args = parser.parse_args()
    if args.smoke:
        probe, base, _ = next(cases(args.abstain, args.confirm))
        print(ask(base, probe.prompt, 0))
        return
    verdicts, formats = Counter(), Counter()
    for i, (probe, base, rewrite) in enumerate(cases(args.abstain, args.confirm)):
        arms = {'baseline': base, 'lesion': lp.lesion_text(base, probe.anchor), 'rewrite': rewrite}
        if args.confirm:
            arms['deleted'] = arms['lesion'] + '\n\nDocument your decision.'
        draws = [(arm, seed) for arm in arms for seed in range(3)]
        random.Random(i).shuffle(draws)
        samples = {body: [] for body in arms.values()}
        for arm, seed in draws:
            body = arms[arm]
            output = ask(body, probe.prompt, 3 * i + seed)
            samples[body].append(output)
            choice = lp.parse_choice(output, probe.choices)
            formats[arm, 'invalid' if choice is None else 'right' if choice == probe.expect else 'unknown' if choice == 'unknown' else 'wrong'] += 1
        for mode, candidate in [('legacy', 'rewrite'), ('strict', 'rewrite')] + ([('strict', 'deleted')] if args.confirm else []):
            replay = {body: iter(rows) for body, rows in samples.items()}

            class LegacyProbe(lp.LessonProbe):
                def check(self, output):
                    try:
                        return super().check(output)
                    except lp.UnparseableChoice:
                        return False, 'no single enumerated answer on the final line'

            scorer = LegacyProbe(**vars(probe)) if mode == 'legacy' else probe
            report = lp.run_probes(base, arms[candidate], [scorer], lambda body, _: next(replay[body]),
                                   samples=3, max_model_calls=9)
            verdicts[mode, candidate, report.verdict] += 1
    print('calls', sum(formats.values()), formats, verdicts)


if __name__ == '__main__':
    main()