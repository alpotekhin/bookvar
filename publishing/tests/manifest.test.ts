import { mkdirSync, mkdtempSync, readFileSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { loadManifest, type PublicationSidebarItem } from '../adapter/manifest.js';
import { wikiHeadingSlug } from '../adapter/links.js';
import { readingNeighbours, readingPaths } from '../adapter/reading-paths.js';

function readingLeaves(items: PublicationSidebarItem[]): Extract<PublicationSidebarItem, {route:string}>[] {
  return items.flatMap(item => 'route' in item ? [item] : readingLeaves(item.items));
}

function fixture(yaml: string, sources: string[] = []): string {
  const root = mkdtempSync(join(tmpdir(), 'publication-manifest-'));
  const publishing = join(root, 'publishing');
  mkdirSync(publishing);

  for (const source of sources) {
    const absolute = join(root, source);
    mkdirSync(join(absolute, '..'), { recursive: true });
    writeFileSync(absolute, '# Page\n');
  }

  const path = join(publishing, 'navigation.yml');
  writeFileSync(path, yaml);
  return path;
}

const validYaml = `
site_title: ML & DL Handbook
sections:
  - id: textbook
    title: Учебник
    pages:
      - source: 00 Учебник/_index.md
        route: textbook/index
  - id: practice
    title: Практика
    pages:
      - source: 06 Практика/lab.md
        route: practice/attention-lab
`;

describe('loadManifest', () => {
  it('retains every pre-reorganization route and all old contents/guide heading targets', () => {
    const root=join(import.meta.dirname,'..','..');
    const baseline=JSON.parse(readFileSync(join(root,'docs/audit/snapshots/2026-10-26-textbook-navigation-before.json'),'utf8'));
    const book=loadManifest(join(root,'publishing/navigation.yml')).sections.find(s=>s.id==='textbook')!;
    const routes=new Set(book.pages.map(p=>p.route));
    for(const page of baseline.textbook.pages)expect(routes.has(page.route),page.route).toBe(true);
    for(const [snapshot,path] of [['textbook-index','00 Учебник/_index.md'],
      ['how-to-use','00 Учебник/00 Как пользоваться учебником.md']]) {
      const old=readFileSync(join(root,`docs/audit/snapshots/2026-10-26-${snapshot}-before.md`),'utf8');
      const current=readFileSync(join(root,path),'utf8');
      const headings=new Set([...current.matchAll(/^#{2,3} (.+)$/gm)].map(m=>wikiHeadingSlug(m[1])));
      for(const match of old.matchAll(/^#{2,3} (.+)$/gm)) {
        const slug=wikiHeadingSlug(match[1]);
        expect(headings.has(slug)||current.includes(`<a id="${slug}"></a>`),`${path}#${slug}`).toBe(true);
      }
    }
  });
  it('lists every current reading page in the same order as the sidebar without inherited chapter numbers', () => {
    const root = join(import.meta.dirname, '..', '..');
    const index = readFileSync(join(root, '00 Учебник', '_index.md'), 'utf8');
    const book=loadManifest(join(root,'publishing/navigation.yml')).sections.find(s=>s.id==='textbook')!;
    const reading=index.split('## Основной курс')[1].split('## Справочные разделы')[0];
    const routesBySource=new Map(book.pages.map(p=>[p.source,p.route]));
    const targets=[...reading.matchAll(/^- \[\[([^|#\]]+)/gm)].map(m=>
      m[1].replace(/^02 Areas\/ML & DL\//,'')+'.md');
    targets.forEach(source=>expect(routesBySource.has(source),source).toBe(true));
    const routes=targets.map(source=>routesBySource.get(source));
    expect(routes).toEqual(readingLeaves(book.sidebar!).map(p=>p.route).slice(2));
    expect(new Set(routes).size).toBe(routes.length);
    expect(routes.length).toBeGreaterThan(130);
    expect(reading).not.toMatch(/^\s*(?:-\s*)?(?:S\d+|\d+(?:\.\d+)*)\.\s*\[\[/m);
  });

  it('keeps the historical 68 routes in the curriculum, with T5 moved before the GPT sequence', () => {
    const root = join(import.meta.dirname, '..', '..');
    const matrix = readFileSync(join(root, '00 Учебник', 'Редакционная матрица Bookvar.md'), 'utf8');
    const matrixRows = [...matrix.matchAll(/^\|\s*(\d+)\s*\|\s*`([^`]+)`\s*\|$/gm)]
      .map((match) => ({ number: Number(match[1]), route: match[2] }));
    expect(matrixRows.map(({ number }) => number)).toEqual(
      Array.from({ length: 68 }, (_, index) => index + 1)
    );

    const manifest = loadManifest(join(root, 'publishing', 'navigation.yml'));
    const publishedRoutes = new Set(
      manifest.sections.flatMap((section) => section.pages.map((page) => page.route))
    );
    for (const { route } of matrixRows) expect(publishedRoutes.has(route), route).toBe(true);

    const textbookOrder = manifest.sections
      .find((section) => section.id === 'textbook')
      ?.pages.map((page) => page.route) ?? [];
    const curriculumOrder = textbookOrder.filter((route) =>
      matrixRows.some((row) => row.route === route)
    );
    const t5 = 'textbook/models/t5';
    const expectedOrder = matrixRows.map(({ route }) => route).filter(route => route !== t5);
    expectedOrder.splice(expectedOrder.indexOf('textbook/models/gpt-1'), 0, t5);
    expect(curriculumOrder).toEqual(expectedOrder);
  });

  it('maps every curriculum topic from 1 through 68 to compared source material', () => {
    const root = join(import.meta.dirname, '..', '..');
    const maps = ['Темы 01–18.md', 'Темы 19–40.md', 'Темы 41–68.md']
      .map((name) => readFileSync(join(root, '05 Источники', 'Source maps', name), 'utf8'))
      .join('\n');
    const topicNumbers = [...maps.matchAll(/^##\s+(\d+)\./gm)].map((match) => Number(match[1]));
    expect(topicNumbers).toEqual(Array.from({ length: 68 }, (_, index) => index + 1));
  });

  it('loads the representative handbook manifest with at least eight real pages', () => {
    const path = join(import.meta.dirname, '..', 'navigation.yml');
    const manifest = loadManifest(path);

    expect(manifest.sections.map((section) => section.id)).toEqual([
      'textbook', 'models', 'sources', 'questions', 'practice'
    ]);
    expect(manifest.sections.flatMap((section) => section.pages).length).toBeGreaterThanOrEqual(8);
  });

  it('returns ordered sections and pages from the exact manifest schema', () => {
    const manifest = loadManifest(fixture(validYaml, [
      '00 Учебник/_index.md',
      '06 Практика/lab.md'
    ]));

    expect(manifest.siteTitle).toBe('ML & DL Handbook');
    expect(manifest.sections.map((section) => section.id)).toEqual(['textbook', 'practice']);
    expect(manifest.sections[0]?.pages).toEqual([{
      source: '00 Учебник/_index.md',
      route: 'textbook/index'
    }]);
  });

  it('loads optional English sources and navigation labels without duplicating routes', () => {
    const yaml = validYaml
      .replace('title: Учебник', 'title: Учебник\n    title_en: Textbook')
      .replace(
        '        route: textbook/index',
        '        route: textbook/index\n        source_en: en/textbook/index.md'
      );
    const manifest = loadManifest(fixture(yaml, [
      '00 Учебник/_index.md',
      'en/textbook/index.md',
      '06 Практика/lab.md'
    ]));

    expect(manifest.sections[0]).toMatchObject({
      title: 'Учебник',
      titleEn: 'Textbook',
      pages: [{
        source: '00 Учебник/_index.md',
        sourceEn: 'en/textbook/index.md',
        route: 'textbook/index'
      }]
    });
  });

  it('loads nested sidebar groups while keeping section pages flat', () => {
    const yaml = validYaml.replace(
      '        route: textbook/index',
      [
        '        route: textbook/index',
        '    sidebar:',
        '      - label: I. Основы',
        '        items:',
        '          - label: 1. Первая тема',
        '            route: textbook/index'
      ].join('\n')
    );

    const manifest = loadManifest(fixture(yaml, [
      '00 Учебник/_index.md',
      '06 Практика/lab.md'
    ]));

    expect(manifest.sections[0]?.sidebar).toEqual([{
      label: 'I. Основы',
      items: [{ label: '1. Первая тема', route: 'textbook/index' }]
    }]);
    expect(manifest.sections[0]?.pages).toEqual([{
      source: '00 Учебник/_index.md',
      route: 'textbook/index'
    }]);
  });

  it('loads optional English labels on nested sidebar items', () => {
    const yaml = validYaml.replace(
      '        route: textbook/index',
      [
        '        route: textbook/index',
        '    sidebar:',
        '      - label: I. Основы',
        '        label_en: I. Foundations',
        '        items:',
        '          - label: 1. Первая тема',
        '            label_en: 1. First topic',
        '            route: textbook/index'
      ].join('\n')
    );

    const manifest = loadManifest(fixture(yaml, [
      '00 Учебник/_index.md',
      '06 Практика/lab.md'
    ]));

    expect(manifest.sections[0]?.sidebar).toEqual([{
      label: 'I. Основы',
      labelEn: 'I. Foundations',
      items: [{
        label: '1. Первая тема',
        labelEn: '1. First topic',
        route: 'textbook/index'
      }]
    }]);
  });

  it('separates the core course and specialist modules without changing flat routes', () => {
    const root = join(import.meta.dirname, '..', '..');
    const textbook = loadManifest(join(root, 'publishing', 'navigation.yml')).sections
      .find((section) => section.id === 'textbook')!;
    const modules = textbook.sidebar?.filter((item) => 'items' in item) ?? [];
    expect(modules.map((module) => module.label)).toEqual(['Основной курс', 'Углублённые модули']);

    const flattenSidebar = (items: NonNullable<typeof textbook.sidebar>): typeof items =>
      items.flatMap((item) => 'route' in item ? [item] : flattenSidebar(item.items));
    const moduleItems = flattenSidebar(modules);
    for(const item of moduleItems) {
      expect(item.label).not.toMatch(/^(?:S\d+|\d+(?:\.\d+)*)\.?\s/);
      if(item.labelEn)expect(item.labelEn).not.toMatch(/^(?:S\d+|\d+(?:\.\d+)*)\.?\s/);
    }
    const sidebarRoutes = flattenSidebar(textbook.sidebar ?? []).map((item) => item.route);
    expect([...sidebarRoutes].sort()).toEqual(textbook.pages.map((page) => page.route).sort());
    const paths = readingPaths(textbook);
    const main = paths.find(path => path.id === 'main')!.routes;
    expect(main).toHaveLength(103);
    expect(paths.filter(path => path.id !== 'main')).toHaveLength(10);
    expect(main.slice(main.indexOf('textbook/models/gpt-1'), main.indexOf('textbook/models/gpt-1') + 4))
      .toEqual(['textbook/models/gpt-1', 'textbook/models/gpt-2', 'textbook/models/gpt-3',
        'textbook/modern-llm/llama-architecture']);
    expect(main.indexOf('textbook/inference/decoding')).toBeLessThan(main.indexOf('textbook/reasoning/test-time-compute'));
    expect(main.indexOf('textbook/rag/full-pipeline')).toBeLessThan(main.indexOf('textbook/agents/tool-use'));
    expect(main).toContain('textbook/multimodal/models');
    expect(main).not.toContain('textbook/classical-ml/decision-trees');
    expect(main.every(route => route.startsWith('textbook/'))).toBe(true);
    expect(readingNeighbours(paths, 'textbook/pretraining/dedup-pii-corpus-quality')?.next)
      .toBe('textbook/pretraining/next-token-objective');
    expect(readingNeighbours(paths, 'textbook/text-representation/tokenization')?.next)
      .toBe('textbook/text-representation/morphology-pos');
    expect(readingNeighbours(paths, 'textbook/text-representation/morphology-pos')?.next)
      .toBe('textbook/text-representation/syntactic-parsing');
    expect(readingNeighbours(paths, 'textbook/text-representation/syntactic-parsing')?.next)
      .toBe('textbook/recurrent-networks/rnn-bptt');
    expect(readingNeighbours(paths, 'textbook/models/bert-roberta-deberta')?.next)
      .toBe('textbook/models/named-entity-recognition');
    expect(readingNeighbours(paths, 'textbook/models/named-entity-recognition')?.next)
      .toBe('textbook/models/document-classification');
    expect(readingNeighbours(paths, 'textbook/models/document-classification')?.next)
      .toBe('textbook/models/information-extraction');
    expect(readingNeighbours(paths, 'textbook/models/information-extraction')?.next)
      .toBe('textbook/models/semantic-role-labeling');
    expect(readingNeighbours(paths, 'textbook/models/semantic-role-labeling')?.next)
      .toBe('textbook/models/word-senses');
    expect(readingNeighbours(paths, 'textbook/models/word-senses')?.prev)
      .toBe('textbook/models/semantic-role-labeling');
    expect(readingNeighbours(paths, 'textbook/models/word-senses')?.next)
      .toBe('textbook/models/semantic-parsing-amr');
    expect(readingNeighbours(paths, 'textbook/models/semantic-parsing-amr')?.next)
      .toBe('textbook/models/t5');
    expect(readingNeighbours(paths, 'textbook/models/t5')?.next)
      .toBe('textbook/models/machine-translation');
    expect(readingNeighbours(paths, 'textbook/models/machine-translation')?.next)
      .toBe('textbook/models/grammatical-error-correction');
    expect(readingNeighbours(paths, 'textbook/models/grammatical-error-correction')?.next)
      .toBe('textbook/models/summarization');
    expect(readingNeighbours(paths, 'textbook/models/summarization')?.next)
      .toBe('textbook/models/discourse-coherence');
    expect(readingNeighbours(paths, 'textbook/models/discourse-coherence')?.next)
      .toBe('textbook/models/question-answering');
    expect(readingNeighbours(paths, 'textbook/multimodal/unified-sequence-chameleon')?.next)
      .toBe('textbook/agents/conversation-structure');
    expect(readingNeighbours(paths, 'textbook/agents/conversation-structure')?.next)
      .toBe('textbook/agents/module-map');
    expect(readingNeighbours(paths, 'textbook/models/question-answering')?.next)
      .toBe('textbook/models/gpt-1');
    expect(readingNeighbours(paths, 'textbook/multimodal/video-audio-omni')?.next)
      .toBe('textbook/multimodal/speech-recognition');
    expect(readingNeighbours(paths, 'textbook/multimodal/speech-recognition')?.next)
      .toBe('textbook/multimodal/speech-synthesis');
    expect(readingNeighbours(paths, 'textbook/multimodal/speech-synthesis')?.next)
      .toBe('textbook/multimodal/evaluation-serving');
    expect(readingNeighbours(paths, 'textbook/classical-ml/kernels-svm-rff')?.next).toBeUndefined();
    expect(readingNeighbours(paths, 'textbook/pretraining/moco-queue-momentum')?.next)
      .toBe('textbook/pretraining/mae-masked-autoencoders');
  });

  it('rejects sidebar routes absent from the flat page manifest', () => {
    const yaml = validYaml.replace(
      '        route: textbook/index',
      '        route: textbook/index\n    sidebar:\n      - label: Missing\n        route: textbook/missing'
    );
    expect(() => loadManifest(fixture(yaml, [
      '00 Учебник/_index.md',
      '06 Практика/lab.md'
    ]))).toThrow(/Unknown sidebar route.*textbook\/missing/);
  });

  it('rejects a missing source file', () => {
    expect(() => loadManifest(fixture(validYaml, ['00 Учебник/_index.md'])))
      .toThrow(/Missing source.*06 Практика\/lab\.md/);
  });

  it('rejects manifest sources under the ignored raw tree', () => {
    const yaml = validYaml.replace('00 Учебник/_index.md', 'raw/papers/example.md');
    const path = fixture(yaml, [
      'raw/papers/example.md',
      '06 Практика/lab.md'
    ]);

    expect(() => loadManifest(path)).toThrow(/Manifest source must not reference ignored raw content.*raw\/papers/);
  });

  it.each([
    './raw/papers/example.md',
    'raw/../raw/papers/example.md',
    'notes/../raw/papers/example.md',
    '.\\raw\\papers\\example.md'
  ])('rejects normalized raw source variant: %s', (source) => {
    const yaml = validYaml.replace('00 Учебник/_index.md', source);
    const path = fixture(yaml, [
      'raw/papers/example.md',
      '06 Практика/lab.md'
    ]);

    expect(() => loadManifest(path)).toThrow(/Manifest source must not reference ignored raw content/);
  });

  it('rejects a source symlink that resolves under the raw tree', () => {
    const path = fixture(validYaml, [
      'raw/papers/example.md',
      '06 Практика/lab.md'
    ]);
    const root = join(path, '..', '..');
    mkdirSync(join(root, '00 Учебник'), { recursive: true });
    symlinkSync(join(root, 'raw/papers/example.md'), join(root, '00 Учебник/_index.md'));

    expect(() => loadManifest(path)).toThrow(/Manifest source must not reference ignored raw content/);
  });

  it('does not confuse an ordinary draw directory with raw', () => {
    const yaml = validYaml.replace('00 Учебник/_index.md', 'draw/example.md');
    const manifest = loadManifest(fixture(yaml, [
      'draw/example.md',
      '06 Практика/lab.md'
    ]));

    expect(manifest.sections[0]?.pages[0]?.source).toBe('draw/example.md');
  });

  it('rejects duplicate routes', () => {
    const yaml = validYaml.replace('practice/attention-lab', 'textbook/index');
    expect(() => loadManifest(fixture(yaml, [
      '00 Учебник/_index.md',
      '06 Практика/lab.md'
    ]))).toThrow(/Duplicate route.*textbook\/index/);
  });

  it('rejects duplicate sources', () => {
    const yaml = validYaml.replace('06 Практика/lab.md', '00 Учебник/_index.md');
    expect(() => loadManifest(fixture(yaml, ['00 Учебник/_index.md'])))
      .toThrow(/Duplicate source.*00 Учебник\/_index\.md/);
  });

  it('rejects an unknown section ID', () => {
    const yaml = validYaml.replace('id: practice', 'id: archive');
    expect(() => loadManifest(fixture(yaml, [
      '00 Учебник/_index.md',
      '06 Практика/lab.md'
    ]))).toThrow(/Unknown section ID.*archive/);
  });

  it('rejects a route beginning with a slash', () => {
    const yaml = validYaml.replace('route: textbook/index', 'route: /textbook/index');
    expect(() => loadManifest(fixture(yaml, [
      '00 Учебник/_index.md',
      '06 Практика/lab.md'
    ]))).toThrow(/Route must not begin with.*\//);
  });

  it.each(['../outside.md', '/tmp/outside.md'])(
    'rejects a source path outside the publication root: %s',
    (source) => {
      const path = fixture(validYaml.replace('00 Учебник/_index.md', source), [
        '06 Практика/lab.md'
      ]);
      expect(() => loadManifest(path)).toThrow(/Source path escapes publication root/);
    }
  );
});
