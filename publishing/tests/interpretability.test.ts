import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import matter from 'gray-matter';
import YAML from 'yaml';
import { describe, expect, it } from 'vitest';
import { beforeTopicConsolidation } from '../tools/topic-consolidation-baseline.mjs';

const root = resolve(import.meta.dirname, '../..');
const read = (path: string) => readFileSync(resolve(root, path));
const hash = (value: Buffer | string) => createHash('sha256').update(value).digest('hex');
const journal = '2026-11-22-interpretability-editorial-pass.json';
const audit = JSON.parse(read('docs/audit/' + journal).toString());
const registry = YAML.parse(read('05 Источники/asset-registry.yml').toString());
const cases = [
  { route: 'textbook/evaluation/interpretability', output: 'probe reads the unused coordinate; recovery: 0.75 / 0.25 / 0' },
];

describe.each(cases)('$route', ({route, output}) => {
  const edition = audit.added_sources.find((row: {route: string}) => row.route === route);
  const ruPath = edition.canonical, enPath = edition.source;
  const ru = read(ruPath).toString(), en = read(enPath).toString();
  it('pins both chapter revisions and runs the same worked example', () => {
    const canonical = audit.files.find((row: {source: string}) => row.source === ruPath);
    expect(hash(beforeTopicConsolidation(ru, ruPath, root, journal))).toBe(canonical.after_sha256);
    expect(hash(beforeTopicConsolidation(en, enPath, root, journal))).toBe(edition.sha256);
    expect(matter(en).data).toMatchObject({
      translation_of: ruPath, canonical_revision: hash(ru), translation_status: 'current',
    });
    const blocks = (s: string) => [...s.matchAll(/^~~~python\n([\s\S]*?)^~~~$/gm)].map(m => m[1]);
    expect(blocks(ru)).toHaveLength(1);
    expect(blocks(en)).toEqual(blocks(ru));
    expect(execFileSync('python3', ['-c', blocks(ru)[0]], { encoding: 'utf8' }).trim()).toBe(output);
  });

  it('preserves the original figures and localizes their descriptions', () => {
    const figures = (s: string) => [...s.matchAll(/^!\[\[(?:02 Areas\/ML & DL\/)?([^|]+)\|([^\]]+)\]\]/gm)]
      .map(m => m.slice(1));
    const a = figures(ru), b = figures(en);
    expect(a).toHaveLength(5);
    expect(b.map(([path]) => path)).toEqual(a.map(([path]) => path));
    for (const [i, [path, ruAlt]] of a.entries()) {
      expect(b[i][1]).not.toBe(ruAlt);
      const row = registry.assets.find((asset: {asset: string}) => asset.asset === path);
      expect(row).toMatchObject({ license: 'CC BY 4.0', rights_status: 'source-license-verified',
        sha256: hash(read(path)), used_in: [ruPath, enPath] });
      for (const chapter of [ru, en]) {
        expect(chapter).toContain(row.source_url);
        expect(chapter).toContain(row.source_image_url);
      }
    }
  });

  it('distinguishes changing the attention scores from changing the values', () => {
    const contribution = (scores: number[], values: number[]) => {
      const weights = scores.map(s => Math.exp(s));
      const total = weights.reduce((sum, w) => sum + w, 0);
      return weights.reduce((sum, w, i) => sum + w / total * values[i], 0);
    };
    const scores = [0, 3, 0, 0], values = [0, 1, 0, 0];
    expect(contribution(scores, values)).toBeCloseTo(0.87, 2);
    expect(contribution([0, 0, 0, 0], values)).toBe(0.25);
    expect(contribution(scores, [0, 0, 0, 0])).toBe(0);
    expect(Math.exp(3) / (Math.exp(3) + 3)).toBeCloseTo(0.87, 2);
    for (const chapter of [ru, en]) {
      expect(chapter).toContain('$(0,3,0,0)$');
      expect(chapter).toContain('$1/4$');
    }
  });

  it('selects two decoder directions and preserves the reconstruction residual during ablation', () => {
    const scores = [2, 0.1, 1, -1], k = 2;
    const active = scores.map((v, i) => ({v, i})).sort((a, b) => b.v - a.v).slice(0, k);
    const z = scores.map((_, i) => active.find(x => x.i === i)?.v ?? 0);
    expect(z).toEqual([2, 0, 1, 0]);
    const directions = [[0.5, 0, 0], [1, 0, 1], [0, 1, 0], [0, 0, 1]];
    const decoded = [0, 1, 2].map(j => z.reduce((sum, value, i) => sum + value * directions[i][j], 0));
    const original = [1, 1, 1];
    const ablated = original.map((v, j) => v - z[0] * directions[0][j]);
    const ablatedReconstruction = decoded.map((v, j) => v - z[0] * directions[0][j]);
    expect(decoded).toEqual([1, 1, 0]);
    expect(ablated).toEqual([0, 1, 1]);
    expect(ablated.map((v, j) => v - ablatedReconstruction[j])).toEqual([0, 0, 1]);
    for (const chapter of [ru, en]) {
      expect(chapter).toContain('$z=(2,0,1,0)$');
      expect(chapter).toContain('$2d_1+d_3=(1,1,0)$');
    }
  });
});
