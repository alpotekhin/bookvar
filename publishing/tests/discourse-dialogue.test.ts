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
const journal = '2026-11-22-discourse-dialogue-editorial-pass.json';
const audit = JSON.parse(read('docs/audit/' + journal).toString());
const registry = YAML.parse(read('05 Источники/asset-registry.yml').toString());
const cases = [
  { route: 'textbook/models/discourse-coherence', output: '6 transitions per order; S→S: 1/6 versus 0' },
  { route: 'textbook/agents/conversation-structure', output: 'joint goal: 2/3; fixed-slot accuracy: 8/9' },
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

    if (route.endsWith('/discourse-coherence')) {
      // The unchanged Python example still evaluates the two transition counts.
      // Independently recalculate the worked ranking and the neural hinge loss.
      const rows = [['S','O','—'],['S','O','X'],['—','—','S']];
      const w: Record<string,number> = {'S→S':2,'X→S':1};
      const s = ([a,b,c]: number[]) => [[a,b],[b,c]].flatMap(([i,j]) =>
        rows[i].map((x,k) => w[x+'→'+rows[j][k]] ?? 0)
      ).reduce((v,z) => v+z, 0) / 6;
      expect([s([0,1,2]),s([0,2,1])]).toEqual([0.5,0]);
      expect(Math.max(0, 1-1.2+0.7)).toBeCloseTo(0.5);
      for (const body of [ru,en]) {
        for (const anchor of ['coherence-arg-order','coherence-stack-pointer','coherence-pair-ranking'])
          expect(body).toContain('id="' + anchor + '"');
        expect(body).toContain('Contingency.Cause.Reason');
        expect(body).toContain('Contingency.Cause.Result');
        expect(body).toContain(body === ru ? '[1, 3] и [4, 6]' : '[1, 3] and [4, 6]');
        expect(body).toContain('2/6+1/6=1/2');
      }
    }
  });

  it('preserves the original figures and localizes their descriptions', () => {
    const figures = (s: string) => [...s.matchAll(/^!\[\[02 Areas\/ML & DL\/([^|]+)\|([^\]]+)\]\]/gm)]
      .map(m => m.slice(1));
    const a = figures(ru), b = figures(en);
    if (route.endsWith('/conversation-structure')) {
      expect(a.map(([path]) => path.split('/').at(-1))).toEqual([
        'cao-schema-dst-fig1.png',
        'heck-trippy-fig1.png',
        'heck-trippy-fig2.png',
        'peng-dialogue-manager-fig2.png',
      ]);
    } else {
      expect(a).toHaveLength(3);
    }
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
});

describe('Dialogue policy confirmation', () => {
  it('chooses actions from the printed costs and a noisy confirmation channel', () => {
    const route = 'textbook/agents/conversation-structure';
    const edition = audit.added_sources.find((row: { route: string }) => row.route === route);
    const bodies = [edition.canonical, edition.source].map(path => read(path).toString()
      .split('id="dialogue-policy"')[1].split('id="dialogue-evaluation"')[0]);
    const equations = (s: string) => [...s.matchAll(/^\$\$\n([\s\S]*?)^\$\$$/gm)].map(m => m[1]);
    expect(equations(bodies[0])).toHaveLength(2);
    expect(equations(bodies[0])).toEqual(equations(bodies[1]));
    for (const text of bodies) {
      const normalized = text.replace(/(\d)\{,\}(?=\d)/g, '$1.');
      const m = normalized.match(/P\(\+\\mid\\mathrm\{Fri\}\)=(0\.\d+)[\s\S]*?P\(\+\\mid\\mathrm\{Thu\}\)=(0\.\d+)/)!;
      const prior = Number(normalized.match(/\$p=(0\.\d+)\$/)![1]);
      const [agreeIfFri, agreeIfThu] = m.slice(1).map(Number);
      const cost = 6, ask = 1;
      const search = (p: number) => cost * (1 - p);
      const threshold = 1 - ask / cost;
      expect(threshold).toBeCloseTo(5 / 6, 12);
      expect(search(threshold)).toBeCloseTo(ask, 12);
      expect(search(prior)).toBeCloseTo(1.8, 12);
      expect(search(prior)).toBeGreaterThan(ask);
      expect(search(0.95)).toBeLessThan(ask);
      const yes = prior * agreeIfFri + (1 - prior) * agreeIfThu;
      const friGivenYes = prior * agreeIfFri / yes;
      const friGivenNo = prior * (1 - agreeIfFri) / (1 - yes);
      expect(friGivenYes.toFixed(3)).toBe('0.957');
      expect(friGivenNo.toFixed(3)).toBe('0.115');
      const mistakes = (1 - prior) * agreeIfThu + prior * (1 - agreeIfFri);
      expect(mistakes).toBeCloseTo(0.065, 12);
      expect(ask + mistakes * cost).toBeCloseTo(1.39, 12);
      expect(ask + mistakes * cost).toBeLessThan(search(prior));
      expect(normalized).toContain('p\\ge 5/6');
      expect(normalized).toContain('$1+6\\cdot0.065=1.39$');
      for (const act of ['request(day)', 'confirm(day=Fri)', 'search(Perm, Kazan, Fri)', 'inform(station)']) {
        expect(text).toContain('`' + act + '`');
      }
    }
  });
});
