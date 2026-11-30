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
const ruPath = '00 Учебник/02 Представление текста и токенизация/04 Синтаксический разбор.md';
const enPath = 'en/00 Textbook/02 Text representation and tokenization/04 Syntactic parsing.md';
const ru = read(ruPath).toString(), en = read(enPath).toString();
const journal = '2026-11-22-syntactic-parsing-editorial-pass.json';
const audit = JSON.parse(read('docs/audit/' + journal).toString());
const registry = YAML.parse(read('05 Источники/asset-registry.yml').toString());

describe('Syntactic parsing', () => {
  it('pins the two editions, the runnable exercise, and the scored recurrence', () => {
    expect(hash(beforeTopicConsolidation(ru, ruPath, root, journal))).toBe(audit.files[0].after_sha256);
    expect(hash(beforeTopicConsolidation(en, enPath, root, journal))).toBe(audit.added_sources[0].sha256);
    expect(matter(en).data).toMatchObject({
      locale: 'en', translation_of: ruPath, canonical_revision: hash(ru), translation_status: 'current',
    });
    const code = (s: string) => [...s.matchAll(/^~~~python\n([\s\S]*?)^~~~$/gm)].map(m => m[1]);
    const equations = (s: string) => [...s.matchAll(/^\$\$\n([\s\S]*?)^\$\$$/gm)].map(m => m[1]);
    expect(equations(ru)).toHaveLength(3);
    expect(equations(ru).slice(1)).toEqual([
      String.raw`s'(i\to C)=s(i\to j)+W_C-s(e_j),` + '\n',
      String.raw`s(i\to j)=u_i^\top U v_j+b^\top u_i .` + '\n',
    ]);
    expect(equations(en)).toEqual(equations(ru));
    expect(code(ru)).toHaveLength(1);
    expect(code(en)).toEqual(code(ru));
    expect(() => execFileSync('python3', ['-c', code(ru)[0]])).not.toThrow();
  });

  it('checks the attachment example directly from both printed tables', () => {
    for (const text of [ru, en]) {
      // The dependent ID is the first table column. Compare HEAD and DEPREL separately.
      const rows = [...text.matchAll(/^\| (\d+) \| (\w+) \| `(\d+), (\w+)` \| `(\d+), (\w+)` \|$/gm)];
      expect(rows).toHaveLength(7);
      expect(rows.filter(row => row[3] === row[5])).toHaveLength(6);
      expect(rows.filter(row => row[3] === row[5] && row[4] === row[6])).toHaveLength(6);
      expect(rows[6].slice(1)).toEqual(['7', 'telescope', '2', 'obl', '4', 'nmod']);
      expect(text).toContain('$F_1=5/6$');
    }
  });

  it('rejects the locally best cycle and enforces one root on the printed graph', () => {
    type Arc = [head: string, weight: number];
    const rooted = (parents: Map<string, string>) => {
      for (const word of parents.keys()) {
        const seen = new Set<string>();
        let current = word;
        while (current !== '0') {
          if (seen.has(current) || !parents.has(current)) return false;
          seen.add(current);
          current = parents.get(current)!;
        }
      }
      return true;
    };
    for (const text of [ru, en]) {
      const rows = [...text.matchAll(/^\| `(man|telescope)` \| `(\w+)`: (\d+); `(\w+)`: (\d+) \|$/gm)];
      expect(rows).toHaveLength(2);
      const candidates = new Map<string, Arc[]>(rows.map(([, word, a, x, b, y]) => [
        word, [[a, Number(x)], [b, Number(y)]],
      ]));
      const scores = (singleRoot: boolean) => {
        const out: number[] = [];
        for (const [man, m] of candidates.get('man')!) {
          for (const [telescope, t] of candidates.get('telescope')!) {
            // Other words have the same heads in every candidate; they cannot form a cycle.
            const parents = new Map([['saw', '0'], ['man', man], ['telescope', telescope]]);
            if (singleRoot && [...parents.values()].filter(head => head === '0').length !== 1) continue;
            if (rooted(parents)) out.push(m + t);
          }
        }
        return out.sort((a, b) => b - a);
      };
      expect(scores(true)).toEqual([15, 14, 12]);
      candidates.get('man')!.push(['0', 8]);
      expect(scores(false)[0]).toBe(16);
      expect(scores(true)[0]).toBe(15);
    }
  });

  it('keeps four licensed originals and their localized descriptions', () => {
    const figures = (s: string) => [...s.matchAll(/^!\[\[02 Areas\/ML & DL\/([^|]+)\|([^\]]+)\]\]/gm)]
      .map(m => m.slice(1));
    const images = figures(ru);
    const alternate = figures(en);
    expect(images.map(([path]) => path.split('/').at(-1))).toEqual([
      'parallel-trees-fig1.png', 'stern-top-down-fig1.png',
      'zmigrod-root-fig2.png', 'dozat-parser-fig1.png',
    ]);
    expect(alternate.map(([path]) => path)).toEqual(images.map(([path]) => path));
    for (const [i, [path, alt]] of images.entries()) {
      expect(alternate[i][1]).not.toBe(alt);
      const row = registry.assets.find((item: { asset: string }) => item.asset === path);
      expect(row).toMatchObject({
        license: 'CC BY 4.0', sha256: hash(read(path)),
        rights_status: 'source-license-verified', used_in: [ruPath, enPath],
      });
      expect(ru).toContain(row.source_url);
      expect(en).toContain(row.source_url);
    }
  });
});
