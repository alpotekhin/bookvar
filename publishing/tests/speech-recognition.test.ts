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
const ruPath = '00 Учебник/16 Multimodal Models/64ea Распознавание речи.md';
const enPath = 'en/00 Textbook/16 Multimodal Models/64ea Automatic speech recognition.md';
const ru = read(ruPath).toString(), en = read(enPath).toString();
const journal = '2026-11-22-speech-recognition-editorial-pass.json';
const audit = JSON.parse(read('docs/audit/' + journal).toString());
const registry = YAML.parse(read('05 Источники/asset-registry.yml').toString());

describe('Automatic speech recognition', () => {
  it('pins current and historical editions and checks their numerical example', () => {
    expect(hash(beforeTopicConsolidation(ru, ruPath, root, journal))).toBe(audit.files[0].after_sha256);
    expect(hash(beforeTopicConsolidation(en, enPath, root, journal))).toBe(audit.added_sources[0].sha256);
    expect(matter(en).data).toMatchObject({
      translation_of: ruPath, canonical_revision: hash(ru), translation_status: 'current',
    });
    const blocks = (s: string) => [...s.matchAll(/^~~~python\n([\s\S]*?)^~~~$/gm)].map(m => m[1]);
    const math = (s: string) => [...s.matchAll(/^\$\$\n([\s\S]*?)^\$\$$/gm)].map(m => m[1]);
    expect(blocks(ru)).toHaveLength(1);
    expect(blocks(en)).toEqual(blocks(ru));
    expect(math(ru)).toHaveLength(4);
    expect(math(ru).map(eq => eq.replaceAll('{,}', '.'))).toEqual(math(en));
    expect(execFileSync('python3', ['-c', blocks(ru)[0]], { encoding: 'utf8' }).trim())
      .toBe('CTC LL 0.3384; CTC L 0.5832; WER 0.60; first partial 315 ms');
  });

  it('reconstructs the printed log-mel frame by direct DFT and band weighting', () => {
    const n = 14;
    const samples = Array.from({ length: n }, (_, t) =>
      Math.cos(2 * Math.PI * t / n) + 0.5 * Math.cos(4 * Math.PI * t / n));
    const powers = Array.from({ length: n / 2 + 1 }, (_, k) => {
      const [re, im] = samples.reduce<[number, number]>(([a, b], value, t) => {
        const angle = 2 * Math.PI * k * t / n;
        return [a + value * Math.cos(angle), b - value * Math.sin(angle)];
      }, [0, 0]);
      return (re ** 2 + im ** 2) / n ** 2;
    });
    expect(powers[1]).toBeCloseTo(1 / 4, 12);
    expect(powers[2]).toBeCloseTo(1 / 16, 12);
    expect(powers.filter((_, k) => k !== 1 && k !== 2).every(power => power < 1e-12)).toBe(true);
    const mel = (hz: number) => 2595 * Math.log10(1 + hz / 700);
    const edgeMel = mel(4900);
    const hz = [0, 1, 2, 3].map(i => 700 * (10 ** (i * edgeMel / (3 * 2595)) - 1));
    expect(hz.map(Math.round)).toEqual([0, 700, 2100, 4900]);
    const values = [0, 1].map(band => {
      const [low, peak, high] = hz.slice(band, band + 3);
      const total = powers.reduce((sum, power, k) => {
        const frequency = k * 700;
        const weight = Math.max(0, Math.min((frequency - low) / (peak - low),
          (high - frequency) / (high - peak)));
        return sum + weight * power;
      }, 0);
      return Math.log(total).toFixed(3);
    });
    expect(values).toEqual(['-1.269', '-3.466']);
    for (const chapter of [ru, en]) {
      const normalized = chapter.replaceAll('{,}', '.');
      for (const value of [...values, '9/32', '1/32']) expect(normalized).toContain(value);
    }
  });

  it('checks window-relative timestamps and the two-update agreement example', () => {
    const time = (position: number) => (64 + position * 0.02).toFixed(2);
    expect([time(62), time(120)]).toEqual(['65.24', '66.40']);
    const updates = [
      [ru, ['я слышу тихий', 'я слышу слабый шум', 'я слышу слабый шум']],
      [en, ['I hear quiet', 'I hear faint noise', 'I hear faint noise']],
    ] as const;
    for (const [chapter, hypotheses] of updates) {
      expect(chapter.replaceAll(',', '.')).toContain(time(62));
      expect(chapter.replaceAll(',', '.')).toContain(time(120));
      let accepted = 0;
      const newCounts = hypotheses.map((hypothesis, i) => {
        if (i === 0) return 0;
        const current = hypothesis.split(' ').slice(accepted);
        const previous = hypotheses[i - 1].split(' ').slice(accepted);
        let agreed = 0;
        while (agreed < current.length && current[agreed] === previous[agreed]) agreed++;
        accepted += agreed;
        return agreed;
      });
      expect(newCounts).toEqual([0, 2, 2]);
      expect(accepted).toBe(4);
    }
  });

  it('keeps seven original licensed figures, cited and described in both languages', () => {
    const figures = (s: string) => [...s.matchAll(/^!\[\[02 Areas\/ML & DL\/([^|]+)\|([^\]]+)\]\]/gm)]
      .map(m => m.slice(1));
    const a = figures(ru), b = figures(en);
    expect(a.map(([path]) => path.split('/').at(-1))).toEqual([
      'mit-source-filter.png', 'torchaudio-mel-triangles.png',
      'hannun-ctc-collapse.svg', 'hannun-ctc-forward.svg',
      'xu-rnnt-tdt-fig1.png', 'radford-whisper-task-fig1.png',
      'machacek-whisper-streaming-fig1.png',
    ]);
    expect(b.map(([path]) => path)).toEqual(a.map(([path]) => path));
    for (const [i, [path, ruAlt]] of a.entries()) {
      expect(b[i][1]).not.toBe(ruAlt);
      const row = registry.assets.find((asset: {asset:string}) => asset.asset === path);
      const reused = path.endsWith('/hannun-ctc-collapse.svg') ? [
        '00 Учебник/16 Multimodal Models/64d Документы, OCR и visual grounding.md',
        'en/00 Textbook/16 Multimodal Models/64d Documents, OCR, and visual grounding.md',
      ] : [];
      expect(row).toMatchObject({ license: ['CC BY-NC-SA 4.0', 'BSD-2-Clause'][i] ?? 'CC BY 4.0',
        rights_status: 'source-license-verified', sha256: hash(read(path)), used_in: [ruPath, enPath, ...reused] });
      for (const chapter of [ru, en]) {
        expect(chapter).toContain(row.source_url);
        expect(chapter).toContain(row.source_image_url);
      }
    }
    expect(read(registry.assets.find((a: {asset:string}) => a.asset.endsWith('/torchaudio-mel-triangles.png')).license_notice)
      .toString()).toContain('BSD 2-Clause License');
  });
});
