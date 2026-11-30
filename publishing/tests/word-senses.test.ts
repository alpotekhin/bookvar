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
const journal = '2026-11-22-word-senses-editorial-pass.json';
const audit = JSON.parse(read('docs/audit/' + journal).toString());
const registry = YAML.parse(read('05 Источники/asset-registry.yml').toString());
const cases = [
  { route: 'textbook/models/word-senses', output: 'gloss overlap: 2/0, 0/2, 1/2; plant loss: 0.598; accuracy: 90% vs 92%' },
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
    const figures = (s: string) => [...s.matchAll(/^!\[\[02 Areas\/ML & DL\/([^|]+)\|([^\]]+)\]\]/gm)]
      .map(m => m.slice(1));
    const a = figures(ru), b = figures(en);
    expect(a).toHaveLength(3);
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

  it('keeps dictionary keys, pair scores and same-sense scoring distinct', () => {
    for (const [chapter, decimal] of [[ru, '{,}'], [en, '.']]) {
      for (const key of ['plant%1:06:01::', 'works%1:06:02::', 'plant%1:03:00::'])
        expect(chapter).toContain(key);
      for (const offset of ['03956922', '00017222'])
        expect(chapter).toContain(offset);
      for (const value of ['832', '354', '984', '550', '450', '96', '80'])
        expect(chapter).toContain('$0' + decimal + value + '$');
      const positions = ['wsd-inventory', 'wsd-context', 'wsd-gloss', 'wsd-eval', 'wsd-wic']
        .map(id => chapter.indexOf('id="' + id + '"'));
      expect(positions.every((p, i) => p > 0 && (i === 0 || p > positions[i - 1]))).toBe(true);
    }
  });
});
