import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';

const root = resolve(import.meta.dirname, '../..');
const sources = [
  '00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03f Семантический разбор и AMR.md',
  'en/00 Textbook/06 Encoder Decoder and Encoder-Decoder/03f Semantic parsing and AMR.md',
];

describe('Quantifier scope in the AMR chapter', () => {
  it('keeps the two quantifier orders and lambda arguments equal between editions', () => {
    const [ru, en] = sources.map(source => readFileSync(resolve(root, source), 'utf8'));
    const eq = (text: string) => [...text.matchAll(/^\$\$\n([\s\S]*?)^\$\$$/gm)].map(m => m[1].trim());
    expect(eq(ru)).toHaveLength(6);
    expect(eq(en)).toEqual(eq(ru));
    expect(eq(ru).slice(0, 2)).toEqual([
      String.raw`\forall x\,(F(x)\to \exists y\,(D(y)\land O(x,y))).`,
      String.raw`\exists y\,(D(y)\land \forall x\,(F(x)\to O(x,y))).`,
    ]);
    for (const text of [ru, en]) {
      expect(text).toContain(String.raw`\lambda y.\,O(x,y)`);
      expect(text).toContain(String.raw`\lambda x.\,O(x,y)`);
      expect(text).toContain(String.raw`\forall d\,(D(d)\to\exists c\,(C(c)\land L(c,d)))`);
    }
  });

  it('verifies the counterexample and entailment in all two-by-two ownership worlds', () => {
    const farmers = [0, 1], donkeys = [0, 1];
    let surfaceOnly = 0, both = 0, neither = 0;
    for (let world = 0; world < 16; world++) {
      const owns = (f: number, d: number) => (world & (1 << (2 * f + d))) !== 0;
      const surface = farmers.every(f => donkeys.some(d => owns(f, d)));
      const inverse = donkeys.some(d => farmers.every(f => owns(f, d)));
      if (world === 0b1001) expect([surface, inverse]).toEqual([true, false]);
      if (world === 0b0101) expect([surface, inverse]).toEqual([true, true]);
      expect(!inverse || surface).toBe(true);
      if (inverse) both++;
      else if (surface) surfaceOnly++;
      else neither++;
    }
    expect([both, surfaceOnly, neither]).toEqual([7, 2, 7]);
  });

  it('recomputes the chapter Smatch counts by exhaustive alignment of the tiny PENMAN examples', () => {
    const blocks = (text: string) => [...text.matchAll(/^~~~text\n([\s\S]*?)^~~~$/gm)]
      .map(m => m[1].trim());
    const [ru, en] = sources.map(source => blocks(readFileSync(resolve(root, source), 'utf8')));
    expect(ru).toHaveLength(4);
    expect(en).toEqual(ru);
    const [positive, outer, inner, dfs] = ru;
    expect(dfs).toContain('(<R1> boy)');
    expect(dfs).toContain(':ARG0 <R1>))');
    type Triple = [string, string, string];
    function graph(s: string) {
      // Only the PENMAN subset used by the three short examples, not a general parser.
      const ts = s.match(/\(|\)|\/|[^()\s]+/g)!;
      const vars: string[] = [], triples: Triple[] = [];
      let i = 0;
      function node(): string {
        expect(ts[i++]).toBe('(');
        const v = ts[i++];
        expect(ts[i++]).toBe('/');
        vars.push(v);
        triples.push(['instance', v, ts[i++]]);
        while (ts[i] !== ')') {
          expect(ts[i]).toMatch(/^:/);
          const role = ts[i++].slice(1);
          const value = ts[i] === '(' ? node() : ts[i++];
          triples.push([role, v, value]);
        }
        i++;
        return v;
      }
      triples.push(['TOP', node(), 'top']);
      expect(i).toBe(ts.length);
      return {vars, triples};
    }
    function counts(prediction: string, target: string) {
      const p = graph(prediction), g = graph(target);
      const has = new Set(p.triples.map(t => JSON.stringify(t)));
      const map = new Map<string, string>();
      function best(depth: number): number {
        if (depth === g.vars.length) {
          return g.triples.filter(([r, a, b]) =>
            has.has(JSON.stringify([r, map.get(a), map.get(b) ?? b]))).length;
        }
        return Math.max(...p.vars.filter(v => ![...map.values()].includes(v)).map(v => {
          map.set(g.vars[depth], v);
          const score = best(depth + 1);
          map.delete(g.vars[depth]);
          return score;
        }));
      }
      return [best(0), p.triples.length, g.triples.length];
    }
    const double = positive.replace(':ARG0 b))', ':ARG0 (c / boy)))');
    expect(counts(positive, positive)).toEqual([7, 7, 7]);
    expect(counts(inner, outer)).toEqual([7, 8, 8]);
    expect(counts(double, positive)).toEqual([6, 8, 7]);
  });
});
