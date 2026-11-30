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
const ruPath = '00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03d Разметка семантических ролей.md';
const enPath = 'en/00 Textbook/06 Encoder Decoder and Encoder-Decoder/03d Semantic role labeling.md';
const journal = '2026-11-22-semantic-roles-editorial-pass.json';
const audit = JSON.parse(read('docs/audit/' + journal).toString());
const registry = YAML.parse(read('05 Источники/asset-registry.yml').toString());

describe('Semantic role labeling', () => {
  const ru = read(ruPath).toString(), en = read(enPath).toString();
  it('pins the reviewed editions and runs the exact-span example', () => {
    expect(hash(beforeTopicConsolidation(ru, ruPath, root, journal))).toBe(audit.files[0].after_sha256);
    expect(hash(beforeTopicConsolidation(en, enPath, root, journal))).toBe(audit.added_sources[0].sha256);
    expect(matter(en).data).toMatchObject({
      translation_of: ruPath, canonical_revision: hash(ru), translation_status: 'current',
    });
    const blocks = (s: string) => [...s.matchAll(/^~~~python\n([\s\S]*?)^~~~$/gm)].map(m => m[1]);
    expect(blocks(ru)).toHaveLength(1);
    expect(blocks(en)).toEqual(blocks(ru));
    expect(execFileSync('python3', ['-c', blocks(ru)[0]], { encoding: 'utf8' }).trim())
      .toBe('66 candidate spans; 3 exact matches; F1=0.75');
  });

  it('uses the same source figures with local captions and exact attribution', () => {
    const figures = (s: string) => [...s.matchAll(/^!\[\[02 Areas\/ML & DL\/([^|]+)\|([^\]]+)\]\]/gm)]
      .map(m => m.slice(1));
    const r = figures(ru), e = figures(en);
    expect(r).toHaveLength(6);
    expect(e.map(([path]) => path)).toEqual(r.map(([path]) => path));
    for (const [i, [path, alt]] of r.entries()) {
      expect(e[i][1]).not.toBe(alt);
      const row = registry.assets.find((asset: {asset: string}) => asset.asset === path);
      expect(row).toMatchObject({ license: 'CC BY 4.0', rights_status: 'source-license-verified',
        sha256: hash(read(path)), used_in: [ruPath, enPath] });
      for (const chapter of [ru, en]) {
        expect(chapter).toContain(row.source_url);
        expect(chapter).toContain(row.source_image_url);
      }
    }
  });

  it('retains the original arrows, annotation example, and attribution caveat in both editions', () => {
    for (const [chapter, mean] of [[ru, '$-0{,}8$'], [en, '$-0.8$']]) {
      const section = chapter.split('<a id="srl-connotation-frames"></a>')[1]?.split('\n## ')[1] ?? '';
      expect(section).toContain('doccls-sentiment-lexicons');
      expect(section).toContain(mean);
      expect(section).toMatch(/оценку журналисту|judgment to the\s+journalist/);
      expect(section).toContain('srl-power-agency');
      expect(section).toContain('rashkin-violate-fig1.png');
      expect(section).toContain('sap-power-agency-fig2.png');
    }
  });

  it('distinguishes null spans from null pair labels and retains the worked decoder scores', () => {
    for (const [chapter, sep] of [[ru, ','], [en, '.']]) {
      const a = chapter.indexOf('id="srl-span-decoding"');
      const b = chapter.indexOf('id="srl-pair-labels"');
      const c = chapter.indexOf('id="srl-evaluation"');
      expect(a).toBeGreaterThan(0);
      expect(b).toBeGreaterThan(a);
      expect(c).toBeGreaterThan(b);
      const spans = chapter.slice(a, b), pairs = chapter.slice(b, c);
      for (const [first, last, prob] of [[4, 8, 48], [6, 8, 40], [4, 5, 44], [5, 5, 18]]) {
        expect(spans).toContain(`(${first}–${last}) | 0${sep}${prob}`);
      }
      expect(pairs).toContain('he-pair-classifier-fig3.png');
      expect(pairs).toContain('he-predicate-recall-fig5.png');
      expect(pairs).toContain('=726');
      expect(pairs).toContain(sep === ',' ? '$0{,}816$' : '$0.816$');
    }
  });
});
