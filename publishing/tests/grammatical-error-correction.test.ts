import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import matter from 'gray-matter';
import YAML from 'yaml';
import { describe, expect, it } from 'vitest';

const root = resolve(import.meta.dirname, '../..');
const paths = [
  '00 Учебник/06 Encoder, Decoder и Encoder-Decoder/08a Грамматическая коррекция текста.md',
  'en/00 Textbook/06 Encoder Decoder and Encoder-Decoder/08a Grammatical error correction.md',
];
const read = (file: string) => readFileSync(resolve(root, file));
const hash = (data: Buffer) => createHash('sha256').update(data).digest('hex');
const chapters = paths.map(p => read(p).toString('utf8'));
type Edit = [number, number, string];
const original = 'A boy go schol every Monday .';
const accepted = 'A boy goes to school every Monday .';

function apply(source: string, edits: Edit[]) {
  const tokens = source.split(' ');
  let cursor = 0;
  const output: string[] = [];
  for (const [start, end, correction] of edits) {
    if (start < cursor || end < start || end > tokens.length) throw Error('Invalid edit');
    output.push(...tokens.slice(cursor, start));
    if (correction) output.push(correction);
    cursor = end;
  }
  return [...output, ...tokens.slice(cursor)].join(' ');
}

function counts(proposed: Edit[], gold: Edit[]) {
  const reference = new Set(gold.map(x => JSON.stringify(x)));
  const tp = proposed.filter(x => reference.has(JSON.stringify(x))).length;
  return [tp, proposed.length - tp, gold.length - tp] as const;
}

describe('Grammatical error correction', () => {
  it('executes both segmentations against the untouched token offsets', () => {
    const merged: Edit[] = [[2, 3, 'goes to'], [3, 4, 'school']];
    for (const covered of chapters) {
      const blocks = covered.split('id="gec-spans"')[1].split('id="gec-models"')[0];
      const gold: Edit[] = [...blocks.matchAll(/^\| \[(\d+), (\d+)\) \| \x60([^\x60]+)\x60 \|$/gm)]
        .map(m => [Number(m[1]), Number(m[2]), m[3]]);
      expect(gold).toHaveLength(3);
      expect(apply(original, gold)).toBe(accepted);
      expect(apply(original, merged)).toBe(accepted);
      expect(apply(original, [gold[0], gold[2]])).toBe('A boy goes school every Monday .');
      const one = counts([gold[0]], gold);
      const two = counts([gold[0], gold[1], [5, 6, 'Tuesday']], gold);
      const mismatched = counts(merged, gold);
      expect([one, two, mismatched]).toEqual([[1, 0, 2], [2, 1, 1], [1, 1, 2]]);
      const f05 = ([tp, fp, fn]: typeof one) => 5 * tp / (5 * tp + 4 * fp + fn);
      expect([one, two, mismatched].map(f05)).toEqual([5 / 7, 2 / 3, 5 / 11]);
      expect(covered).toMatch(/5\/11\\approx0(?:\{,\}|\.)455/);
    }
  });

  it('keeps retention bias, sentence gate, and subtoken selectors distinct', () => {
    const keep = 0.45, replace = 0.50, bias = 0.10;
    expect(keep).toBeLessThan(replace);
    expect(keep + bias).toBeGreaterThan(replace);
    expect(Math.max(0.35, 0.25, 0.12)).toBeLessThan(0.41);
    // h_j = j is a scalar fixture to verify the two index pairs in Figure 2.
    const make = ([l, r]: [number, number]) => (l + r) / 2;
    expect(make([4, 4])).toBe(4);
    expect(make([7, 8])).toBe(7.5);
    for (const body of chapters) {
      expect(body).toContain('id="gec-keep"');
      expect(body).toContain('id="gec-gap-representations"');
      expect(body).toContain('h_{78}=(h_7+h_8)/2');
      expect(body).toMatch(/0[,.]55/);
      expect(body).toMatch(/0[,.]41/);
    }
  });

  it('pins the current English edition and the three original source files', () => {
    expect(matter(chapters[1]).data.canonical_revision).toBe(hash(read(paths[0])));
    const figures = (s: string) => [...s.matchAll(/^!\[\[([^|\]]+\.png)\|[^]+\]\]$/gm)].map(m => m[1]);
    // Match at most one Markdown line for each figure, independently of caption markup.
    const listed = (s: string) => s.split('\n').flatMap(line => figures(line));
    const a = listed(chapters[0]), b = listed(chapters[1]);
    expect(a).toHaveLength(3);
    expect(b).toEqual(a);
    const registry = YAML.parse(read('05 Источники/asset-registry.yml').toString('utf8'));
    for (const asset of a) {
      const row = registry.assets.find((entry: { asset: string }) => entry.asset === asset);
      expect(row).toMatchObject({
        license: 'CC BY 4.0', sha256: hash(read(asset)), used_in: paths,
      });
    }
  });
});
