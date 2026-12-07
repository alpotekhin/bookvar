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
const ruPath = '00 Учебник/06 Encoder, Decoder и Encoder-Decoder/10 Ответы на вопросы.md';
const enPath = 'en/00 Textbook/06 Encoder Decoder and Encoder-Decoder/10 Question answering.md';
const ru = read(ruPath).toString(), en = read(enPath).toString();
const journal = '2026-11-22-question-answering-editorial-pass.json';
const audit = JSON.parse(read('docs/audit/' + journal).toString());
const registry = YAML.parse(read('05 Источники/asset-registry.yml').toString());

describe('Question answering', () => {
  it('keeps current editions and runs their common numerical example', () => {
    expect(hash(beforeTopicConsolidation(ru, ruPath, root, journal))).toBe(audit.files[0].after_sha256);
    expect(hash(beforeTopicConsolidation(en, enPath, root, journal))).toBe(audit.added_sources[0].sha256);
    expect(matter(en).data).toMatchObject({
      translation_of: ruPath, canonical_revision: hash(ru), translation_status: 'current',
    });
    const blocks = (s: string) => [...s.matchAll(/^~~~python\n([\s\S]*?)^~~~$/gm)].map(m => m[1]);
    const math = (s: string) => [...s.matchAll(/^\$\$\n([\s\S]*?)^\$\$$/gm)].map(m => m[1]);
    expect(blocks(ru)).toHaveLength(1);
    expect(blocks(en)).toEqual(blocks(ru));
    expect(math(ru)).toHaveLength(1);
    expect(math(en)).toEqual(math(ru));
    expect(execFileSync('python3', ['-c', blocks(ru)[0]], { encoding: 'utf8' }).trim())
      .toBe('top B; span 5–6; null margin 0.8; partial F1 0.667');
    for (const [s, candidate] of [[ru, 'Разница | −3,2 | 0,8'], [en, 'Difference | −3.2 | 0.8']]) {
      expect(s).toContain('| ' + candidate + ' |');
    }
  });

  it('documents the DPR training loss, the SQuAD multi-window rule, and the FiD attention counts', () => {
    const masses = [0.50, 0.72, 0.46].map(Math.exp);
    const positive = masses[1] / masses.reduce((a, b) => a + b, 0);
    expect(positive.toFixed(3)).toBe('0.389');
    expect((-Math.log(positive)).toFixed(3)).toBe('0.945');
    const cls = [2.0, 7.0], spans = [5.2, 3.8];
    expect(Math.max(...cls) - Math.max(...spans)).toBeCloseTo(1.8);
    expect(Math.min(...cls) - Math.max(...spans)).toBeCloseTo(-3.2);
    expect([2 * 64 ** 2, (2 * 64) ** 2]).toEqual([8192, 16384]);
    for (const [s, values] of [
      [ru, ['0,389', '0,945', '7{,}0-5{,}2=1{,}8', '2{,}0-5{,}2=-3{,}2', '46,5%']],
      [en, ['0.389', '0.945', '7.0-5.2=1.8', '2.0-5.2=-3.2', '46.5%']],
    ] as const) {
      for (const value of [...values, '8192', '16384']) expect(s).toContain(value);
      for (const id of ['qa-dpr-training', 'qa-null-across-windows', 'qa-fid-passage-count'])
        expect(s).toContain('id="' + id + '"');
      expect(s).toContain('run_squad.py#L769-L827');
    }
  });

  it('uses the same four original figures with localized descriptions', () => {
    const figures = (s: string) => [...s.matchAll(/^!\[\[02 Areas\/ML & DL\/([^|]+)\|([^\]]+)\]\]/gm)]
      .map(m => m.slice(1));
    const a = figures(ru), b = figures(en);
    expect(a).toHaveLength(4);
    expect(b.map(([path]) => path)).toEqual(a.map(([path]) => path));
    for (const [i, [path, ruAlt]] of a.entries()) {
      expect(b[i][1]).not.toBe(ruAlt);
      const row = registry.assets.find((asset: {asset:string}) => asset.asset === path);
      expect(row).toMatchObject({ license: 'CC BY 4.0',
        rights_status: 'source-license-verified', sha256: hash(read(path)), used_in: [ruPath, enPath] });
      expect(ru).toContain(row.source_url);
      expect(en).toContain(row.source_url);
    }
  });
});
