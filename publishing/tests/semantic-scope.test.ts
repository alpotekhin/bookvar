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
    expect(eq(ru)).toHaveLength(5);
    expect(eq(en)).toEqual(eq(ru));
    expect(eq(ru).slice(0, 2)).toEqual([
      String.raw`\forall x\,(F(x)\to \exists y\,(D(y)\land O(x,y))).`,
      String.raw`\exists y\,(D(y)\land \forall x\,(F(x)\to O(x,y))).`,
    ]);
    for (const text of [ru, en]) {
      expect(text).toContain(String.raw`\lambda y.\,O(x,y)`);
      expect(text).toContain(String.raw`\lambda x.\,O(x,y)`);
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
});
