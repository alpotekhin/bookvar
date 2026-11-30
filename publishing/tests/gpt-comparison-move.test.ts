import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import YAML from 'yaml';
import { beforeTopicConsolidation } from '../tools/topic-consolidation-baseline.mjs';

const root = resolve(import.meta.dirname, '../..');
const read = (path: string) => readFileSync(resolve(root, path));
const sha = (bytes: Buffer | string) => createHash('sha256').update(bytes).digest('hex');
const journal = '2026-11-22-gpt-comparison-atlas-move.json';
const audit = JSON.parse(read('docs/audit/' + journal).toString());
const entries = YAML.parse(read('05 Источники/asset-registry.yml').toString()).assets as {
  asset: string; used_in?: string[]; sha256?: string;
}[];
const firstAnchor = '<a id="gpt-decoder-route"></a>';
const body = (s: string) => s.slice(s.indexOf(firstAnchor));

describe('the GPT comparison move', () => {
  it('preserves both source texts and all figure bytes at the new owners', () => {
    for (const story of audit.stories) {
      const contents = read(story.previousOwner).toString();
      const comparison = read(story.newOwner).toString();
      const historical = beforeTopicConsolidation(contents, story.previousOwner, root,
        '2026-11-22-word-senses-editorial-pass.json');
      expect(contents).not.toContain(firstAnchor);
      expect(sha(body(historical))).toBe(story.previousBodySha256);
      expect(sha(body(comparison))).toBe(story.currentBodySha256);
      const illustrationPaths = [...comparison.matchAll(/!\[\[(?:02 Areas\/ML & DL\/)?([^\]|]+)[|\]]/g)]
        .map(match => match[1]);
      expect(illustrationPaths).toEqual(story.figures.map(([path]: [string, string]) => path));
      for (const [path, hash] of story.figures) {
        const entry = entries.find(row => row.asset === path);
        expect(sha(read(path)), path).toBe(hash);
        expect(entry?.used_in, path).toContain(story.newOwner);
        expect(entry?.used_in, path).not.toContain(story.previousOwner);
      }
    }
  });
});
