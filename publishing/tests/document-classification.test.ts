import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { execFileSync } from 'node:child_process';
import matter from 'gray-matter';
import YAML from 'yaml';
import { describe, expect, it } from 'vitest';
import { beforeTopicConsolidation } from '../tools/topic-consolidation-baseline.mjs';

const root = resolve(import.meta.dirname, '../..');
const read = (path: string) => readFileSync(resolve(root, path));
const sha = (data: string | Buffer) => createHash('sha256').update(data).digest('hex');
const ruPath = '00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03b Классификация документов.md';
const enPath = 'en/00 Textbook/06 Encoder Decoder and Encoder-Decoder/03b Document classification.md';
const ru = read(ruPath).toString(), en = read(enPath).toString();
const receipt = JSON.parse(read('docs/audit/2026-11-22-document-classification-editorial-pass.json').toString());
const nli = JSON.parse(read('docs/audit/2026-11-30-nli-evaluation-additions.json').toString());

describe('Document classification', () => {
  it('retains the same worked example, equations and original figures in both editions', () => {
    const review = '2026-11-22-document-classification-editorial-pass.json';
    expect(sha(beforeTopicConsolidation(ru, ruPath, root, review))).toBe(receipt.files[0].after_sha256);
    expect(sha(beforeTopicConsolidation(en, enPath, root, review))).toBe(receipt.added_sources[0].sha256);
    expect(matter(en).data).toMatchObject({locale: 'en', translation_of: ruPath,
      canonical_revision: sha(ru), translation_status: 'current'});
    const code = (text: string) =>
      [...text.matchAll(/^~~~python\n([\s\S]*?)^~~~$/gm)].map(m => m[1]);
    const formulae = (text: string) =>
      [...text.matchAll(/^\$\$\n([\s\S]*?)^\$\$$/gm)].map(m => m[1]);
    const images = (text: string) =>
      [...text.matchAll(/^!\[\[02 Areas\/ML & DL\/([^\]|]+)\|([^\]]+)\]\]/gm)].map(m => [m[1], m[2]]);
    expect(code(ru)).toHaveLength(1);
    expect(code(en)).toEqual(code(ru));
    expect(formulae(ru)).toHaveLength(2);
    expect(formulae(en)).toEqual(formulae(ru));
    expect(execFileSync('python3', ['-c', code(ru)[0]], {encoding: 'utf8'}).trim())
      .toBe('Bigrams: p(positive) = 0.688, 0.356');
    const r = images(ru), e = images(en);
    expect(r).toHaveLength(4);
    expect(e.map(([file]) => file)).toEqual(r.map(([file]) => file));
    const registry = YAML.parse(read('05 Источники/asset-registry.yml').toString());
    for (const [i, [file, alt]] of r.entries()) {
      const figure = [...receipt.figures, ...nli.figures][i];
      // D2L redirects the old chapter URL to a page without this figure.
      const source = file.endsWith('/d2l-bert-one-seq.svg')
        ? 'https://github.com/d2l-ai/d2l-en/blob/23d7a5aecceee57d1292c56e90cce307f183bb0a/chapter_natural-language-processing-applications/finetuning-bert.md#L46-L68'
        : figure.source;
      expect(registry.assets.find((row: {asset: string}) => row.asset === file)).toMatchObject({
        sha256: sha(read(file)), source_url: source, license: figure.license,
        used_in: [ruPath, enPath],
      });
      expect(sha(read(file))).toBe(figure.sha256);
      expect(ru).toContain(source);
      expect(en).toContain(source);
      expect(e[i][1]).not.toBe(alt);
    }
  });
  it('recomputes the pooled vectors, classification head, and threshold tradeoff', () => {
    const vectors = [[1, 0], [0, 0.5], [0.5, -0.5]];
    const mean = vectors[0].map((_, j) => vectors.reduce((s, row) => s + row[j], 0) / vectors.length);
    expect(mean).toEqual([0.5, 0]);
    expect(mean[0] - mean[1]).toBe(0.5);
    const context = [[0.6, -0.2], [-0.2, 0.6]];
    const probs = context.map(([a, b]) => 1 / (1 + Math.exp(-(a - b + 0.2))));
    expect(probs.map(p => p.toFixed(3))).toEqual(['0.731', '0.354']);
    const result = (tp: number, fp: number, fn: number) => [tp + fp, tp/(tp+fp), tp/(tp+fn)];
    expect(result(40, 60, 10)).toEqual([100, 0.40, 0.80]);
    expect(result(30, 10, 20)).toEqual([40, 0.75, 0.60]);
    expect(ru).toContain('| Точность отбора (precision) | 0,40 | 0,75 |');
    expect(ru).toContain('| Полнота (recall) | 0,80 | 0,60 |');
    expect(en).toContain('| Precision | 0.40 | 0.75 |');
    expect(en).toContain('| Recall | 0.80 | 0.60 |');
  });

  it('distinguishes pooled document logits, threshold choices, and calibration', () => {
    const screen = [0.6, -0.2], battery = [-0.2, 0.6];
    const pooledLogit = (windows: number[][]) => {
      const mean = screen.map((_, j) => windows.reduce((s, row) => s + row[j], 0) / windows.length);
      return mean[0] - mean[1] + 0.2;
    };
    expect(pooledLogit([screen, battery])).toBeCloseTo(0.2, 12);
    expect(pooledLogit([screen, battery, battery, battery])).toBeCloseTo(-0.2, 12);
    expect((1 / (1 + Math.exp(-pooledLogit([screen, battery])))).toFixed(3)).toBe('0.550');
    expect((1 - 0.354).toFixed(3)).toBe('0.646');

    const groups = [[30, 0.90, true], [10, 0.90, false], [10, 0.65, true],
      [50, 0.65, false], [10, 0.40, true], [890, 0.40, false]] as const;
    const reviews = groups.flatMap(([n, score, bad]) => Array.from({length: n}, () => ({score, bad})));
    const flag = (threshold: number) => reviews.filter(x => x.score >= threshold);
    expect(reviews.length).toBe(1000);
    expect(reviews.filter(x => x.bad).length).toBe(50);
    expect(flag(0.5).map(x => x.bad).filter(Boolean).length).toBe(40);
    expect(flag(0.8).map(x => x.bad).filter(Boolean).length).toBe(30);
    expect([flag(0.5).length, flag(0.8).length]).toEqual([100, 40]);
    expect(reviews.filter(x => x.score ** 2 >= 0.8 ** 2)).toEqual(flag(0.8));
    for (const chapter of [ru, en]) {
      expect(chapter).toContain('id="doccls-window-pooling"');
      expect(chapter).toContain('id="doccls-calibration"');
      expect(chapter).toContain('https://scikit-learn.org/1.9/modules/calibration.html#calibration-curves');
    }
  });

  it('checks the worked lexicon weights and both locale explanations', () => {
    const normalize = (s: number) => (s / Math.sqrt(s*s + 15)).toFixed(4);
    expect([3.1, 3.1 + .293, 3.1 * (-.74), 3.1 - 2].map(normalize))
      .toEqual(['0.6249', '0.6590', '-0.5096', '0.2732']);
    for (const chapter of [ru, en]) {
      expect(chapter).toContain('id="doccls-sentiment-lexicons"');
      expect(chapter).toContain('VADER 3.3.2');
      expect(chapter).toContain('NRC EmoLex');
    }
    expect(ru).toContain('| `awful screen great battery` | 1,100 | 0,2732 |');
    expect(en).toContain('| `awful screen great battery` | 1.100 | 0.2732 |');
  });

  it('compares the same NLI pairs and preserves the distinction between the three-way and HANS labels', () => {
    const hypotheses = (s: string) => [...s.split('<a id="doccls-nli"></a>')[1]
      .matchAll(/^\| \*([^*]+)\* \| /gm)].map(m => m[1]);
    expect(hypotheses(ru)).toEqual([
      'A laptop was plugged in during the test.',
      'The blue laptop was never plugged in during that test.',
      'The blue laptop’s screen was cracked.',
    ]);
    expect(hypotheses(en)).toEqual(hypotheses(ru));
    const [entailment, neutral, contradiction] = [0.40, 0.30, 0.30];
    expect(entailment).toBeGreaterThan(Math.max(neutral, contradiction));
    expect(neutral + contradiction).toBeGreaterThan(entailment);
    for (const [chapter, scores] of [[ru, ['67,0%', '53,9%', '52,3%', '34,3%']], [en, ['67.0%', '53.9%', '52.3%', '34.3%']]] as const) {
      const diagnostic = chapter.split('<a id="doccls-nli-diagnostics"></a>')[1];
      for (const score of scores) expect(diagnostic).toContain(score);
      expect(diagnostic).toMatch(/`neutral`\s+(?:и|and)\s+`contradiction`[\s\S]{0,14}`non-entailment`/);
      expect(diagnostic).toContain('100%');
      expect(diagnostic).toContain('50%');
    }
  });
});
