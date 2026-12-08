import { readFileSync, existsSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { resolve } from 'node:path';
import { parse } from 'yaml';
import { describe, expect, it } from 'vitest';
import { loadManifest } from '../adapter/manifest.js';
import { readingPaths } from '../adapter/reading-paths.js';
import { beforeTopicConsolidation } from '../tools/topic-consolidation-baseline.mjs';

const root=resolve(import.meta.dirname,'../..');
const path='00 Учебник/11 Pre-training и Scaling/41j Диффузионные языковые модели — MDLM и LLaDA.md';
const read=(p:string)=>readFileSync(resolve(root,p),'utf8');
const hash=(p:string)=>createHash('sha256').update(readFileSync(resolve(root,p))).digest('hex');
const body=read(path);

describe('masked diffusion language models',()=>{
  it('executes all four printed programs and independent probability controls',()=>{
    const report=JSON.parse(execFileSync('python3',['publishing/tools/check_masked_diffusion_examples.py'],{cwd:root,encoding:'utf8'}));
    expect(report.python_blocks).toBe(4);
    expect(report.exact_finite_state_checks).toHaveLength(7);
    expect(report.remasking_marginal_cases).toBe(120);
    expect(report.negative_controls).toBe(6);
    expect(report.training_stream_leakage_control).toBe(true);
    const receipt=JSON.parse(read('docs/audit/2026-10-29-final-closure-masked-examples.json'));
    // The old receipt pins the revision before the current subject-only delta.
    // Actual current program execution is checked separately by the report.
    const historical=beforeTopicConsolidation(body,path,root,
      '2026-11-05-pretext-subject-additions.json');
    expect(receipt.chapter_sha256).toBe(createHash('sha256').update(historical).digest('hex'));
    expect(report.chapter_sha256).toBe(hash(path));
    expect(receipt.checker_sha256).toBe(hash('publishing/tools/check_masked_diffusion_examples.py'));
  });
  it('ships five complete licensed original figures with their primary bytes',()=>{
    const specs=JSON.parse(read('00 Учебник/Assets/Figures/curated/masked-diffusion-2026-10-29/assets.json'));
    const registry=parse(read('05 Источники/asset-registry.yml')).assets;
    expect(specs).toHaveLength(5);
    for(const spec of specs){
      expect(body).toContain(spec.asset);
      expect(spec.license).toBe('CC BY 4.0');
      expect(existsSync(resolve(root,spec.source_asset))).toBe(true);
      expect(hash(spec.asset)).toBe(spec.sha256);
      expect(hash(spec.source_asset)).toBe(spec.sha256);
      expect(hash(spec.license_evidence)).toBe(spec.license_evidence_sha256);
      expect(read(spec.license_evidence)).toMatch(/License: CC BY 4\.0/);
      expect(registry.find((r:any)=>r.asset===spec.asset)?.used_in).toContain(path);
    }
    const trainFigure = specs.find((entry:any)=>entry.asset.endsWith('/block-diffusion-train-nll.svg'));
    expect(trainFigure.sha256).toBe('1225472e6a8faf284409df569edaed69e6a4cff66d89d49b5575842e88e3d80f');
    expect(read(trainFigure.source_page_snapshot)).toMatch(/id="S4\.F2"[^\n]*bs1\.svg/);
    const figureSvg = read(trainFigure.asset);
    expect(figureSvg).not.toMatch(/<(?:script|foreignObject)\b|\bon[a-z]+=/i);
    for (const [, href] of figureSvg.matchAll(/\bhref="([^"]+)"/g)) expect(href.startsWith('#')).toBe(true);
  });
  it('places the canonical chapter on the main path and in both subject indexes',()=>{
    const book=loadManifest(resolve(root,'publishing/navigation.yml')).sections.find(s=>s.id==='textbook')!;
    const route='textbook/pretraining/masked-diffusion-language-models';
    expect(book.pages.find(p=>p.route===route)?.source).toBe(path);
    const paths = readingPaths(book);
    const main = paths.find(p=>p.id==='main')!.routes;
    const position = main.indexOf(route);
    expect(position).toBeGreaterThan(0);
    expect(main.slice(position-1, position+2))
      .toEqual(['textbook/pretraining/scaling-laws',route,'textbook/inference/decoding']);
    expect(paths.find(p=>p.id==='representation-learning')!.routes).not.toContain(route);
    for(const p of ['00 Учебник/_index.md','en/00 Textbook/_index.md','01 Справочник/_index.md','en/01 Reference/_index.md'])
      expect(read(p)).toContain(path.replace(/\.md$/,''));
    for(const anchor of ['masking-process','weighted-mask-loss','reverse-transition','complete-toy-sampler',
      'llada-training-and-selection','block-diffusion-and-kv','remasking-and-refinement','likelihood-and-serving'])
      expect(body).toContain('id="'+anchor+'"');
    expect(body).toContain('not a complete ReMDM sampler');
    expect(body).toContain('a different estimator');
    expect(body).toContain('Scheduling the updates in blocks does not make these prefix states');
    expect(body).toContain('It cannot read the clean second block');
  });
  it('keeps the conditional reveal and fixed-count calculations aligned with the examples',()=>{
    const text = body.replace(/\s+/g, ' ');
    const [numerator, denominator] = text.match(/0\.4\\cdot\(1\/3\)=(\d+)\/(\d+)/)!.slice(1).map(Number);
    expect(numerator / denominator).toBeCloseTo((2 / 3) * 0.6 * (1 / 3), 12);
    const likelihood = text.split('<a id="llada-fixed-mask-likelihood"></a>')[1].split('### Denoiser calls')[0];
    const fixedEstimate = Number(likelihood.match(/about (0\.\d+)/)![1]);
    const bernoulliEstimate = Number(likelihood.match(/giving (0\.\d+)/)![1]);
    expect(fixedEstimate).toBeCloseTo(-Math.log(0.8 * 0.5) / 2, 6);
    expect(bernoulliEstimate).toBeCloseTo(-Math.log(0.8 * 0.5) / (4 * 0.25), 6);
    // For length four the integrated Bernoulli coefficient is cubic;
    // Simpson's rule is exact. Compare to uniform mask-count sampling.
    for (let masks = 1; masks <= 4; masks++) {
      const weighted = (t: number) => t ** (masks - 1) * (1 - t) ** (4 - masks) / 4;
      const integral = (weighted(0) + 4 * weighted(0.5) + weighted(1)) / 6;
      expect(integral).toBeCloseTo(1 / (4 * masks * [0, 4, 6, 4, 1][masks]), 12);
    }
    expect((0.5 * 0.75 + 0.5 * 0.5)).toBeCloseTo(0.625, 12);
    expect(text).toContain('0.5=0.625');
    const sameSet = text.split('id="diffusion-mask-set-coefficient"')[1].split('### Denoiser calls')[0];
    expect(sameSet).toContain('\\,dt=\\frac{1}{48}');
    expect(sameSet).toContain('(1/4)(1/6)(1/2)=1/48');
    // Integrate t(1-t)^2/4 by its antiderivative, independently of the caption.
    expect((1 / 2 - 2 / 3 + 1 / 4) / 4).toBeCloseTo((1 / 4) * (1 / 6) * (1 / 2), 12);
  });
  it('counts denoising forwards, clean KV appends and AR decode after prefill',()=>{
    const section = body.split('id="diffusion-serving-pass-count"')[1].split('Fewer calls')[0];
    const [prompt, answer, block] = section.match(/(\d+)-token prompt and a (\d+)-token answer\. Use eight blocks of (\d+)/)!.slice(1).map(Number);
    const nBlocks = answer / block;
    expect(nBlocks).toBe(8);
    const denoising = nBlocks * 8;
    const rows = [...section.matchAll(/^\| [^|]+\| ([\d,]+) \| ([\d,]+) \|$/gm)]
      .map(row=>row.slice(1).map(n=>Number(n.replaceAll(',', ''))));
    expect(rows).toEqual([
      [denoising,denoising*block], [nBlocks,answer],
      [denoising+nBlocks,(denoising+nBlocks)*block], [answer-1,answer-1],
    ]);
    expect(section).toContain(`read ${prompt+block} keys in the first block`);
    expect(section).toContain(`and ${prompt+answer} in the last`);
  });
});
