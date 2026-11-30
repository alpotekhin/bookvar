import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import matter from 'gray-matter';
import { describe, expect, it } from 'vitest';
import YAML from 'yaml';
import { beforeTopicConsolidation } from '../tools/topic-consolidation-baseline.mjs';

const root = resolve(import.meta.dirname, '../..');
const read = (path: string) => readFileSync(resolve(root, path));
const hash = (value: string | Buffer) => createHash('sha256').update(value).digest('hex');
const ruPath = '00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03c Извлечение информации из документов.md';
const enPath = 'en/00 Textbook/06 Encoder Decoder and Encoder-Decoder/03c Information extraction from documents.md';
const ru = read(ruPath).toString(), en = read(enPath).toString();
const journal = '2026-11-22-information-extraction-editorial-pass.json';
const review = JSON.parse(read('docs/audit/' + journal).toString());
const registry = YAML.parse(read('05 Источники/asset-registry.yml').toString());
const blocks = (text: string, language: string) =>
  [...text.matchAll(new RegExp('^~~~' + language + '\\n([\\s\\S]*?)^~~~$', 'gm'))].map(m => m[1]);

describe('Information extraction from documents', () => {
  it('pins two real editions with the same executable example and equation', () => {
    expect(hash(beforeTopicConsolidation(ru, ruPath, root, journal))).toBe(review.files[0].after_sha256);
    expect(hash(beforeTopicConsolidation(en, enPath, root, journal))).toBe(review.added_sources[0].sha256);
    expect(matter(en).data).toMatchObject({
      locale: 'en', translation_of: ruPath, canonical_revision: hash(ru), translation_status: 'current',
    });
    expect(blocks(ru, 'python')).toHaveLength(1);
    expect(blocks(en, 'python')).toEqual(blocks(ru, 'python'));
    expect(() => execFileSync('python3', ['-c', blocks(ru, 'python')[0]])).not.toThrow();
    const math = (s: string) => [...s.matchAll(/^\$\$\n([\s\S]*?)^\$\$$/gm)].map(m => m[1]);
    expect(math(ru)).toHaveLength(1);
    expect(math(en)).toEqual(math(ru));
  });

  it('checks the printed event and stage-level metrics in both editions', () => {
    for (const text of [ru, en]) {
      expect(blocks(text, 'yaml')).toHaveLength(1);
      expect(YAML.parse(blocks(text, 'yaml')[0])).toEqual({
        event: 'assume_directorship', person: 'P17', organization: 'O01',
        year: 2023, evidence_sentences: [1, 2],
      });
      expect(text).toContain('$F_1=6/7$');
      for (const denominator of ['$8/10$', '$6/8$', '$6/10$']) expect(text).toContain(denominator);
    }
  });

  it('selects a consistent temporal order and recognizes a redundant link', () => {
    const all = ['A', 'L', 'S'];
    const orders = all.flatMap(a => all.filter(b => b !== a)
      .map(b => [a, b, all.find(c => c !== a && c !== b)!]));
    const closure = (initial: string[]) => {
      const edges = new Set(initial);
      let size = -1;
      while (size !== edges.size) {
        size = edges.size;
        for (const first of edges) for (const second of edges) {
          const [u, v] = first.split(':'), [w, x] = second.split(':');
          if (v === w) edges.add(u + ':' + x);
        }
      }
      return edges;
    };
    for (const text of [ru, en]) {
      const rows = [...text.matchAll(/^\| `([ALS])`, `([ALS])` \| (0[.,]\d+) \| (0[.,]\d+) \|$/gm)]
        .map(([, u, v, a, b]) => ({ u, v, a: Number(a.replace(',', '.')), b: Number(b.replace(',', '.')) }));
      expect(rows).toHaveLength(3);
      for (const { a, b } of rows) expect(a + b).toBeCloseTo(1, 12);
      const local = rows.map(({ u, v, a, b }) => a > b ? u + ':' + v : v + ':' + u);
      expect(local).toEqual(['A:L', 'L:S', 'S:A']);
      expect(closure(local).has('A:A')).toBe(true);
      const ranked = orders.map(order => [order, rows.reduce((total, { u, v, a, b }) =>
        total * (order.indexOf(u) < order.indexOf(v) ? a : b), 1)] as const)
        .sort((x, y) => y[1] - x[1]);
      expect(ranked[0][0]).toEqual(['A', 'L', 'S']);
      expect(ranked[0][1]).toBeCloseTo(0.306, 12);
      expect(ranked[1][1]).toBeCloseTo(0.0935, 12);
      expect(ranked.map(([, p]) => p.toFixed(4))).toEqual([
        '0.3060', '0.0935', '0.0765', '0.0660', '0.0540', '0.0165',
      ]);
      const gold = ['A:L', 'L:S'], prediction = gold.concat('A:S');
      const reduce = (edges: string[]) => edges.filter((edge, i) =>
        !closure(edges.filter((_, j) => i !== j)).has(edge));
      expect(prediction.filter(edge => gold.includes(edge)).length / prediction.length).toBe(2 / 3);
      expect(reduce(prediction).every(edge => closure(gold).has(edge))).toBe(true);
      expect(reduce(gold).every(edge => closure(prediction).has(edge))).toBe(true);
      expect(closure(gold).has('I:S')).toBe(false);
      expect(closure(gold).has('S:I')).toBe(false);
      expect(text).toContain(String.raw`$\operatorname{start}(P)<A<\operatorname{end}(P)$`);
      expect(text).toContain('`VAGUE`');
    }
  });

  it('preserves source attribution and five images with localized descriptions', () => {
    const figures = (s: string) => [...s.matchAll(/^!\[\[02 Areas\/ML & DL\/([^|]+)\|([^\]]+)\]\]/gm)]
      .map(m => m.slice(1));
    const r = figures(ru), e = figures(en);
    expect(r).toHaveLength(5);
    expect(e.map(([name]) => name)).toEqual(r.map(([name]) => name));
    for (const [k, [path, alt]] of r.entries()) {
      expect(e[k][1]).not.toBe(alt);
      const row = registry.assets.find((entry: {asset: string}) => entry.asset === path);
      expect(row).toMatchObject({
        license: 'CC BY 4.0', rights_status: 'source-license-verified', sha256: hash(read(path)),
        used_in: [ruPath, enPath],
      });
      expect(ru).toContain(row.source_url);
      expect(en).toContain(row.source_url);
    }
  });
});
