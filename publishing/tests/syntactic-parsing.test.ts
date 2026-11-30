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
    expect(equations(ru)).toHaveLength(6);
    expect(equations(ru).slice(-3)).toEqual([
      String.raw`\lambda x.\bigl(\mathrm{flower}(x)\land\mathrm{love}(u,x)\bigr),` + '\n',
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

  it('pins the sequential revision and checks the dependency-to-RNN handoff', () => {
    const revision = JSON.parse(read('docs/audit/2026-11-30-syntactic-parsing-reading-sequence.json').toString());
    expect(revision.files.map((file: { source: string; after_sha256: string }) =>
      [file.source, file.after_sha256])).toEqual([[ruPath, hash(ru)], [enPath, hash(en)]]);
    for (const text of [ru, en]) {
      expect(text).toContain('[[#syntax-ud|Universal Dependencies]]');
      expect(text).toContain('`saw → telescope`');
      expect(text).toContain('`man → telescope`');
      expect(text).toContain('01 RNN и BPTT#rnn-state|');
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
      const telescope = new Map(candidates.get('telescope')!);
      const loss = Math.log1p(Math.exp(telescope.get('man')! - telescope.get('saw')!));
      expect(loss).toBeCloseTo(3.048587, 5);
      expect(text).toContain(text === ru ? '\\approx3{,}05$' : '\\approx3.05$');
      candidates.get('man')!.push(['0', 8]);
      expect(scores(false)[0]).toBe(16);
      expect(scores(true)[0]).toBe(15);
    }
  });

  it('checks CCG application, composition, and the incompatible top tags', () => {
    type Category = string | { result: Category; direction: '/' | '\\'; argument: Category };
    const forward = (result: Category, argument: Category): Category => ({ result, direction: '/', argument });
    const backward = (result: Category, argument: Category): Category => ({ result, direction: '\\', argument });
    const same = (a: Category, b: Category) => JSON.stringify(a) === JSON.stringify(b);
    const apply = (left: Category, right: Category): Category | undefined => {
      if (typeof left !== 'string' && left.direction === '/' && same(left.argument, right)) return left.result;
      if (typeof right !== 'string' && right.direction === '\\' && same(right.argument, left)) return right.result;
    };
    const compose = (left: Category, right: Category): Category | undefined => {
      if (typeof left !== 'string' && typeof right !== 'string' &&
          left.direction === '/' && right.direction === '/' && same(left.argument, right.result)) {
        return forward(left.result, right.argument);
      }
    };
    const s = 'S', np = 'NP', n = 'N';
    const vp = backward(s, np);
    const reads = forward(vp, np);
    const raised = forward(s, vp);
    const prefix = compose(raised, reads)!;
    expect(prefix).toEqual(forward(s, np));
    expect(apply(np, apply(reads, np)!)).toBe(s);
    expect(apply(prefix, np)).toBe(s);
    const predicate = (object: string) => (subject: string) => ['read', subject, object];
    const mary = (verbPhrase: (subject: string) => string[]) => verbPhrase('m');
    const maryReads = (object: string) => mary(predicate(object));
    expect(maryReads('p')).toEqual(predicate('p')('m'));
    const that = forward(backward(n, n), prefix);
    expect(apply(forward(np, n), apply(n, apply(that, prefix)!)!)).toBe(np);
    expect(apply(vp, apply(forward(backward(vp, vp), np), np)!)).toEqual(vp);
    expect(apply(np, apply(forward(backward(np, np), np), np)!)).toBe(np);
    const parses: number[] = [];
    for (const [verb, v] of [[reads, 0.8], [vp, 0.2]] as const) {
      for (const [object, o] of [[n, 0.6], [np, 0.4]] as const) {
        const right = apply(verb, object), left = compose(raised, verb);
        const completeRight = right && apply(np, right), completeLeft = left && apply(left, object);
        if (completeRight === s || completeLeft === s) parses.push(v * o);
      }
    }
    expect(parses).toHaveLength(1);
    expect(parses[0]).toBeCloseTo(0.32);
    expect(0.8 * Math.max(0.6, 0.4)).toBeCloseTo(0.48);
    for (const text of [ru, en]) {
      expect(text).toContain('`X/Y Y/Z → X/Z`');
      expect(text).toContain(String.raw`$0.8\cdot0.6=0.48$`);
      expect(text).toContain(String.raw`$0.8\cdot0.4=0.32$`);
      expect(text.indexOf('id="syntax-ccg"')).toBeLessThan(text.indexOf('id="syntax-ud"'));
    }
  });

  it('keeps nine licensed originals and their localized descriptions', () => {
    const figures = (s: string) => [...s.matchAll(/^!\[\[02 Areas\/ML & DL\/([^|]+)\|([^\]]+)\]\]/gm)]
      .map(m => m.slice(1));
    const images = figures(ru);
    const alternate = figures(en);
    expect(images.map(([path]) => path.split('/').at(-1))).toEqual([
      'parallel-trees-fig1.png', 'drozdov-chart-passes-fig2.png', 'zhu-lexicalized-tree-fig1.png', 'stern-top-down-fig1.png',
      'stanojevic-derivations-fig1.png', 'stanojevic-relative-fig2.png', 'lewis-supertags-fig1.png',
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
