import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { execFileSync } from 'node:child_process';
import matter from 'gray-matter';
import YAML from 'yaml';
import { describe, expect, it } from 'vitest';
import { beforeTopicConsolidation } from '../tools/topic-consolidation-baseline.mjs';

const root = resolve(import.meta.dirname, '../..');
const read = (path: string) => readFileSync(resolve(root, path), 'utf8');
const sha = (bytes: string | Buffer) => createHash('sha256').update(bytes).digest('hex');
const ruPath = '00 Учебник/02 Представление текста и токенизация/03 Морфология и разметка последовательностей.md';
const enPath = 'en/00 Textbook/02 Text representation and tokenization/03 Morphology and sequence labeling.md';
const ru = read(ruPath), en = read(enPath);
const registry = YAML.parse(read('05 Источники/asset-registry.yml'));
const audit = JSON.parse(read('docs/audit/2026-11-22-morphology-pos-editorial-pass.json'));

describe('Morphology and sequence labeling', () => {
  it('pins both read editions and preserves the examples and figures', () => {
    const review = '2026-11-22-morphology-pos-editorial-pass.json';
    expect(sha(beforeTopicConsolidation(ru, ruPath, root, review)))
      .toBe(audit.files.find((row: {source: string}) => row.source === ruPath).after_sha256);
    expect(sha(beforeTopicConsolidation(en, enPath, root, review)))
      .toBe(audit.added_sources.find((row: {source: string}) => row.source === enPath).sha256);
    expect(matter(en).data).toMatchObject({
      locale: 'en',
      translation_status: 'current',
      translation_of: ruPath,
      canonical_revision: sha(ru),
    });
    const examples = (text: string) => [...text.matchAll(/^~~~python\n([\s\S]*?)^~~~$/gm)].map(m => m[1]);
    const figures = (text: string) => [...text.matchAll(/^!\[\[02 Areas\/ML & DL\/([^|]+)\|([^\]]+)\]\]/gm)].map(m => m.slice(1));
    const formulae = (text: string) => Array.from(text.matchAll(/^\$\$\n([\s\S]*?)^\$\$$/gm),
      m => m[1].replace(/(\d)\{,\}(?=\d)/g, '$1.'));
    expect(examples(ru)).toHaveLength(1);
    expect(examples(en)).toEqual(examples(ru));
    expect(formulae(ru)).toHaveLength(4);
    expect(formulae(en)).toEqual(formulae(ru));
    const images = figures(ru);
    expect(images).toHaveLength(4);
    expect(figures(en).map(([path]) => path)).toEqual(images.map(([path]) => path));
    for (const [i, [path, alt]] of images.entries()) {
      expect(alt).not.toBe(figures(en)[i][1]);
      const row = registry.assets.find((item: {asset: string}) => item.asset === path);
      expect(row).toMatchObject({
        source_page: [5, 14, 14, 6][i],
        author: ['Herman Kamper', 'Herman Kamper', 'Jason Eisner',
          'Utsab Barman, Joachim Wagner, and Jennifer Foster'][i],
        license: i >= 2 ? 'CC BY 4.0' : 'CC BY-SA 4.0',
        sha256: sha(readFileSync(resolve(root, path))),
        used_in: [ruPath, enPath],
      });
      const citation = i === 3 ? row.source_image_url : row.source_url;
      expect(ru).toContain(citation);
      expect(en).toContain(citation);
    }
    expect(execFileSync('python3', ['-c', examples(ru)[0]], {encoding: 'utf8'}).trim())
      .toBe("('PRON', 'VERB', 'VERB') 0.0018");
  });

  it('recomputes both passes and one Baum–Welch update using the printed probabilities', () => {
    for (const body of [ru, en]) {
      const python = body.match(/^~~~python\n([\s\S]*?)^~~~$/m)![1];
      const key = (u: string, v: string) => u + '→' + v;
      const parse = (section: 'transition' | 'emission') => new Map(
        [...python.split(section + ' = {')[1].split('}')[0].matchAll(/\("([^"]+)", "([^"]+)"\): F\("([^"]+)"\)/g)]
          .map(([, u, v, p]) => [key(u, v), Number(p)]),
      );
      const transition = parse('transition'), emission = parse('emission');
      const a = (u: string, v: string) => transition.get(key(u, v)) ?? 0;
      const b = (u: string, x: string) => emission.get(key(u, x)) ?? 0;
      const words = ['мы', 'стали', 'работать'], tags = [['PRON'], ['NOUN', 'VERB'], ['VERB']];
      const alpha = tags.map(() => new Map<string, number>());
      const beta = tags.map(() => new Map<string, number>());
      alpha[0].set('PRON', a('BOS', 'PRON') * b('PRON', words[0]));
      const sum = (xs: number[]) => xs.reduce((s, x) => s + x, 0);
      for (let t = 1; t < words.length; t++) {
        for (const v of tags[t]) alpha[t].set(v, sum(
          tags[t - 1].map(u => alpha[t - 1].get(u)! * a(u, v)),
        ) * b(v, words[t]));
      }
      beta[2].set('VERB', a('VERB', 'EOS'));
      for (let t = 1; t >= 0; t--) {
        for (const u of tags[t]) beta[t].set(u, sum(
          tags[t + 1].map(v => a(u, v) * b(v, words[t + 1]) * beta[t + 1].get(v)!),
        ));
      }
      const z = alpha[2].get('VERB')! * a('VERB', 'EOS');
      const g = (t: number, u: string) => alpha[t].get(u)! * beta[t].get(u)! / z;
      const x = (t: number, u: string, v: string) =>
        alpha[t].get(u)! * a(u, v) * b(v, words[t + 1]) * beta[t + 1].get(v)! / z;
      expect(z).toBeCloseTo(0.00252, 12);
      expect(beta[2].get('VERB')).toBeCloseTo(0.2, 12);
      expect(beta[1].get('NOUN')).toBeCloseTo(0.015, 12);
      expect(beta[1].get('VERB')).toBeCloseTo(0.06, 12);
      expect(beta[0].get('PRON')).toBeCloseTo(0.0084, 12);
      expect(g(1, 'NOUN')).toBeCloseTo(2 / 7, 12);
      expect(x(0, 'PRON', 'VERB')).toBeCloseTo(5 / 7, 12);
      for (const [t, uu] of tags.entries()) expect(sum(uu.map(u => g(t, u)))).toBeCloseTo(1, 12);
      const counts = () => {
        const events = new Map<string, number>(), totals = new Map<string, number>();
        return {
          add(u: string, v: string, p: number) {
            events.set(key(u, v), (events.get(key(u, v)) ?? 0) + p);
            totals.set(u, (totals.get(u) ?? 0) + p);
          },
          normalized(u: string, v: string) {
            return totals.get(u) ? (events.get(key(u, v)) ?? 0) / totals.get(u)! : 0;
          },
        };
      };
      const newA = counts(), newB = counts();
      for (const [t, uu] of tags.entries()) for (const u of uu) {
        const gamma = g(t, u);
        newB.add(u, words[t], gamma);
        if (t === 0) newA.add('BOS', u, gamma);
        if (t === 2) newA.add(u, 'EOS', gamma);
        else for (const v of tags[t + 1]) newA.add(u, v, x(t, u, v));
      }
      expect(newA.normalized('VERB', 'VERB')).toBeCloseTo(5 / 12, 12);
      expect(newA.normalized('VERB', 'EOS')).toBeCloseTo(7 / 12, 12);
      expect(newB.normalized('VERB', 'стали')).toBeCloseTo(5 / 12, 12);
      expect(newB.normalized('VERB', 'работать')).toBeCloseTo(7 / 12, 12);
      const weight = (middle: string) => {
        const path = ['PRON', middle, 'VERB'];
        return path.reduce((p, u, t) =>
          p * newA.normalized(path[t - 1] ?? 'BOS', u) * newB.normalized(u, words[t]),
        newA.normalized('VERB', 'EOS'));
      };
      const noun = weight('NOUN'), verb = weight('VERB');
      expect(noun).toBeCloseTo(7 / 72, 12);
      expect(verb).toBeCloseTo(875 / 20736, 12);
      expect(noun).toBeGreaterThan(verb);
      expect(noun + verb).toBeGreaterThan(z);
      for (const exact of ['$7/12$', '$5/12$', '$7/72', '$875/20736']) expect(body).toContain(exact);
    }
  });

  it('recomputes the source trellis, the CRF gradient, and the feature scores', () => {
    const a = [[0.2, 0.4, 0.4], [0.7, 0.1, 0.2]];
    const b = [[0.6, 0.2, 0.2], [0.1, 0.6, 0.3]];
    const scores = [0, 1].flatMap(second => [0, 1].map(third =>
      [b[0][0] * a[0][second] * b[second][1] * a[second][third] * b[third][2] * a[third][2],
        [0, second, third]] as const));
    const [best, path] = scores.sort(([p], [q]) => q - p)[0];
    expect(path).toEqual([0, 1, 0]);
    expect(best).toBeCloseTo(0.008064, 10);

    const noun = 1.1 - 0.8, verb = 0.8 + 0.3;
    const localVerb = Math.exp(0.8) / (Math.exp(1.1) + Math.exp(0.8));
    expect(localVerb.toFixed(3)).toBe('0.426');
    expect(ru).toContain('$0{,}426$');
    expect(en).toContain('$0.426$');
    const p = Math.exp(verb) / (Math.exp(noun) + Math.exp(verb));
    expect(p.toFixed(3)).toBe('0.690');
    expect((-Math.log(p)).toFixed(3)).toBe('0.371');
    expect((p - 1).toFixed(3)).toBe('-0.310');

    const gold = [['Plur', '3'], ['Plur', 'Pres'], ['Plur', 'Acc'], []];
    const predicted = [['Sing', '3'], ['Plur', 'Pres'], ['Sing', 'Acc'], []];
    const matches = gold.flatMap((row, i) => row.filter((value, j) => value === predicted[i][j]));
    expect(gold.filter((row, i) => row.every((value, j) => value === predicted[i][j])).length).toBe(2);
    expect(2 * matches.length / (gold.flat().length + predicted.flat().length)).toBe(2 / 3);
    expect(ru).toContain('micro-F1 тоже равна $2/3$');
    expect(en).toContain('micro-F1 is $2/3$');
  });
});
