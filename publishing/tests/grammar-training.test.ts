import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';

const paths = [
  '00 Учебник/02 Представление текста и токенизация/04 Синтаксический разбор.md',
  'en/00 Textbook/02 Text representation and tokenization/04 Syntactic parsing.md',
];
const chapters = paths.map(file => readFileSync(resolve(import.meta.dirname, '../..', file), 'utf8'));
const words = 'I saw a man with a telescope'.split(' ');
type Rule = [lhs: string, ...rhs: string[]];
const grammar = (block: string): Rule[] => block.trim().split('\n').flatMap(line => {
  const [lhs, alternatives] = line.split(/\s*→\s*/);
  return alternatives.split(/\s*\|\s*/).map(alt => [lhs, ...alt.split(' ')]);
});

// Compute the finite language truncated at a length bound. Iteration to a
// fixed point lets the same checker handle arbitrary arity, epsilon, and cycles.
function language(rules: Rule[], limit: number) {
  const sets = new Map(rules.map(([lhs]) => [lhs, new Set<string>()]));
  for (let changed = true; changed;) {
    changed = false;
    for (const [lhs, ...rhs] of rules) {
      let strings = [''];
      for (const s of rhs) {
        const suffixes = sets.get(s) ?? new Set([s === 'ε' ? '' : s]);
        strings = strings.flatMap(prefix => [...suffixes].map(suffix => [prefix, suffix].filter(Boolean).join(' ')))
          .filter(text => !text || text.split(' ').length <= limit);
      }
      for (const str of strings) {
        const set = sets.get(lhs)!;
        if (!set.has(str)) { set.add(str); changed = true; }
      }
    }
  }
  return [...sets.get('S')!].sort();
}

const chart = () => {
  const m = new Map<string, number>();
  const get = (a: string, i: number, j: number) => m.get([a, i, j].join(':')) ?? 0;
  return { get, add: (a: string, i: number, j: number, x: number) => m.set([a, i, j].join(':'), get(a, i, j) + x) };
};
function inside(tokens: string[], rules: Rule[], weight: (r: Rule) => number) {
  const t = chart();
  for (const [i, token] of tokens.entries()) {
    for (const r of rules) if (r.length === 2 && r[1] === token) t.add(r[0], i, i + 1, weight(r));
  }
  for (let width = 2; width <= tokens.length; width++) {
    for (let i = 0; i + width <= tokens.length; i++) {
      const j = i + width;
      for (let k = i + 1; k < j; k++) for (const r of rules) {
        if (r.length === 3) t.add(r[0], i, j, weight(r) * t.get(r[1], i, k) * t.get(r[2], k, j));
      }
    }
  }
  return t;
}

describe('Preparing and estimating a constituency grammar', () => {
  it('preserves the illustrated language and both attachments after CNF conversion', () => {
    for (const body of chapters) {
      const section = body.split('id="syntax-cnf"')[1].split('id="syntax-scoring"')[0];
      const [initial, normal] = [...section.matchAll(/^~~~text\n([\s\S]*?)^~~~$/gm)].map(m => grammar(m[1]));
      const nonterminals = new Set(normal.map(([lhs]) => lhs));
      expect(normal.every(([, ...rhs]) =>
        rhs.length === 2 ? rhs.every(s => nonterminals.has(s)) :
          rhs.length === 1 && rhs[0] !== 'ε' && !nonterminals.has(rhs[0]),
      )).toBe(true);
      const strings = language(initial, 9);
      expect(strings.length).toBeGreaterThan(10);
      expect(language(normal, 9)).toEqual(strings);
      const table = inside(words, normal, () => 1);
      expect(table.get('S', 0, 7)).toBe(2);
      expect(table.get('Tail', 2, 7)).toBe(1);
      expect(table.get('NP', 2, 7)).toBe(1);
      expect(inside(['perhaps', ...words], normal, () => 1).get('S', 0, 8)).toBe(2);
      expect(inside(['perhaps', 'perhaps', ...words], normal, () => 1).get('S', 0, 9)).toBe(0);
    }
  });

  it('computes outside contributions, expected counts, and one EM update from the printed PCFG', () => {
    for (const body of chapters) {
      const [original] = [...body.matchAll(/^~~~text\n(S {2}→[\s\S]*?)^~~~$/gm)];
      const rules = grammar(original[1].replace(/^NP → I {5}V → saw {5}D → a$/m, 'NP → I\nV → saw\nD → a')
        .replace(/^N {2}→ man \| telescope {3}P → with$/m, 'N  → man | telescope\nP → with')
        .replace(/\n\n+/g, '\n'));
      const probabilities = new Map<string, number>();
      const key = (r: Rule) => r.join(' ');
      for (const lhs of ['VP', 'NP', 'N']) {
        const line = body.split('\n').find(line => line.startsWith('| `' + lhs + '` | `'))!;
        for (const [, rhs, p] of line.matchAll(/`([^`]+)`: ([\d.,]+)/g)) {
          probabilities.set(lhs + ' ' + rhs, Number(p.replace(',', '.')));
        }
      }
      const p = (r: Rule) => probabilities.get(key(r)) ?? 1;
      for (const lhs of new Set(rules.map(([a]) => a))) {
        expect(rules.filter(([a]) => a === lhs).reduce((s, r) => s + p(r), 0)).toBeCloseTo(1);
      }
      const n = words.length, I = inside(words, rules, p), O = chart();
      const z = I.get('S', 0, n), counts = new Map<string, number>();
      const count = (r: Rule, x: number) => counts.set(key(r), (counts.get(key(r)) ?? 0) + x / z);
      O.add('S', 0, n, 1);
      for (let width = n; width > 1; width--) {
        for (let i = 0; i + width <= n; i++) {
          const j = i + width;
          for (let k = i + 1; k < j; k++) for (const r of rules) if (r.length === 3) {
            const [a, b, c] = r, parent = O.get(a, i, j) * p(r);
            const left = I.get(b, i, k), right = I.get(c, k, j);
            O.add(b, i, k, parent * right);
            O.add(c, k, j, parent * left);
            count(r, parent * left * right);
          }
        }
      }
      for (const [i, token] of words.entries()) {
        for (const r of rules) if (r.length === 2 && token === r[1]) count(r, O.get(r[0], i, i + 1) * p(r));
      }
      expect(z).toBeCloseTo(0.0070875, 12);
      const first = O.get('VP', 1, 4) * p(['VP', 'V', 'NP']) * I.get('V', 1, 2);
      const second = O.get('NP', 2, 7) * p(['NP', 'NP', 'PP']) * I.get('PP', 4, 7);
      expect(first).toBeCloseTo(0.016875, 12);
      expect(second).toBeCloseTo(0.00675, 12);
      expect(O.get('NP', 2, 4)).toBeCloseTo(first + second, 12);
      expect(O.get('NP', 2, 4) * I.get('NP', 2, 4) / z).toBeCloseTo(1, 12);
      expect(counts.get('NP NP PP')).toBeCloseTo(2 / 7, 12);
      expect(counts.get('NP D N')).toBeCloseTo(2, 12);
      expect(counts.get('NP I')).toBeCloseTo(1, 12);
      const stop = counts.get('VP V NP')!, attach = counts.get('VP VP PP')!;
      expect(stop).toBeCloseTo(1, 12);
      expect(attach).toBeCloseTo(5 / 7, 12);
      expect(stop / (stop + attach)).toBeCloseTo(7 / 12, 12);
      expect(attach / (stop + attach)).toBeCloseTo(5 / 12, 12);
    }
  });

  it('uses normalized word choices that reverse the preferred attachment', () => {
    const telescope = [0.25 * 0.9, 0.10 * 0.2], beard = [0.25 * 0.1, 0.10 * 0.8];
    expect(telescope[0] + beard[0]).toBeCloseTo(0.25);
    expect(telescope[1] + beard[1]).toBeCloseTo(0.10);
    expect(telescope[0]).toBeGreaterThan(telescope[1]);
    expect(beard[0]).toBeLessThan(beard[1]);
    for (const body of chapters) {
      expect(body).toMatch(/0(?:\{,\}|\.)25\\cdot0(?:\{,\}|\.)9=0(?:\{,\}|\.)225/);
      expect(body).toMatch(/0(?:\{,\}|\.)10\\cdot0(?:\{,\}|\.)8=0(?:\{,\}|\.)08/);
    }
  });
});
