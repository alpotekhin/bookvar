"""Check the worked examples and source tables in the corpus introduction."""

from math import isclose, log
from pathlib import Path
import hashlib
import re

from bs4 import BeautifulSoup


ROOT = Path(__file__).resolve().parents[2]
CHAPTER = ROOT / '00 Учебник/11 Pre-training и Scaling/01 Данные и pre-training.md'
ARCHIVE = ROOT / '05 Источники/Originals/olmo-pretraining-2026-10-26/article.html'
ARTICLE_SHA = '68e5fd8ffb899793b8c517770f9e8611946bb12a2a23c84e3641615c3a4d67d0'
PARAGRAPHS = (
    'S2.SS3.SSS0.Px1.p1.1',
    'S2.SS3.SSS0.Px2.p1.1',
    'S2.SS3.SSS0.Px2.p2.1',
)


def tokens(text):
    """Ignore layout whitespace, but not words, punctuation or numbers."""
    return re.findall(r'\w+|[^\w\s]', text)


def check_original_recipe(text):
    payload = ARCHIVE.read_bytes()
    assert hashlib.sha256(payload).hexdigest() == ARTICLE_SHA
    article = BeautifulSoup(payload, 'html.parser')
    assert 'License: CC BY 4.0' in article.get_text()
    block = text.split('<!-- BEGIN SOURCE: OLMo 2 2501.00656v1 recipe -->', 1)[1]
    block = block.split('<!-- END SOURCE: OLMo 2 2501.00656v1 recipe -->', 1)[0]
    for paragraph_id in PARAGRAPHS:
        excerpt = block.split('<!-- source-olmo:' + paragraph_id + ' -->', 1)[1]
        excerpt = excerpt.split('<!--', 1)[0]
        excerpt = re.sub(r'^> ?', '', excerpt, flags=re.M)
        plain = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', excerpt)
        original = article.find(id=paragraph_id)
        assert original is not None
        assert tokens(plain) == tokens(original.get_text()), paragraph_id
        actual_links = re.findall(r'\]\(([^)]+)\)', excerpt)
        expected_links = ['https://arxiv.org/html/2501.00656v1' + a['href']
                          for a in original.find_all('a', href=True)]
        assert actual_links == expected_links, (paragraph_id, actual_links, expected_links)

    # Transpose the four original checkpoint rows into before/after columns
    # without losing any of the table's 40 cells.
    rows = []
    for row in article.find(id='S4.T9').find_all('tr'):
        cells = [c.get_text(' ', strip=True) for c in row.find_all(['td', 'th'], recursive=False)]
        if cells and cells[0] in {'Pretraining', 'Pretraining & mid-training'}:
            rows.append([float(cell) for cell in cells[1:]])
    assert len(rows) == 4 and all(len(row) == 10 for row in rows)
    chapter_rows = [[] for _ in rows]
    for line in text.splitlines():
        if re.match(r'\| (?:Avg|MMLU|ARC-C|HSwag|WinoG|NQ|DROP|AGIEval|GSM8K|MMLU-Pro) \|', line):
            pairs = line.strip('|').split('|')[1:]
            values = [float(value.strip()) for pair in pairs for value in pair.split('→')]
            assert len(values) == 4
            for checkpoint, score in zip(chapter_rows, values):
                checkpoint.append(score)
    assert chapter_rows == rows

    # Keep both comparison groups from Table 11; it is possible to reproduce
    # an incorrect effect by subtracting the score of the original checkpoint.
    mix_rows = []
    for row in article.find(id='S4.T11').find_all('tr'):
        cells = [c.get_text(' ', strip=True) for c in row.find_all(['th', 'td'], recursive=False)]
        if len(cells) == 5 and re.fullmatch(r'\d+\.\d+', cells[2]):
            mix_rows.append((float(cells[2]), float(cells[4])))
    assert len(mix_rows) == 8
    shown = re.findall(
        r'^\| (?:Чекпойнт до продолжения|Исходная смесь \(PT Mix\)|Новая смесь с математикой и инструкциями) '
        r'\| (\d+,\d+) \| (\d+,\d+) \|$', text, flags=re.M)
    assert [tuple(float(cell.replace(',', '.')) for cell in row) for row in shown] == [
        mix_rows[0], mix_rows[1], mix_rows[-1]]
    assert isclose(mix_rows[-1][0] - mix_rows[1][0], 5.7)
    assert isclose(mix_rows[-1][1] - mix_rows[1][1], 19.5)
    assert not isclose(mix_rows[-1][0] - mix_rows[0][0], 5.7)
    inventory_rows = []
    for table_id in ('S2.T1', 'S2.T2'):
        for row in article.find(id=table_id).find_all('tr'):
            cells = [c.get_text(' ', strip=True) for c in row.find_all(['td', 'th'], recursive=False)]
            if len(cells) == 6 and re.fullmatch(r'\d+(?:\.\d+)?[KMBT]', cells[2]):
                inventory_rows.append(cells[2:])
    card = (ROOT / '05 Источники/Papers/OLMo 2 Dolmino.md').read_text('utf-8')
    card_rows = []
    for line in card.splitlines():
        cells = [cell.strip() for cell in line.strip('|').split('|')]
        if line.startswith('|') and len(cells) == 6 and re.fullmatch(r'\d+(?:\.\d+)?[KMBT]', cells[2]):
            card_rows.append(cells[2:])
    assert len(inventory_rows) == 22
    assert card_rows == inventory_rows, 'Table 1/2 row order or source-reported inventory quantities changed'
    for link in re.findall(r'https://arxiv.org/html/2501\.00656v1#([^\s)]+)', text):
        assert article.find(id=link) is not None, link
    assert 2000 * 1024 * 4096 == 8_388_608_000
    assert 2000 * 2048 * 4096 == 16_777_216_000
    assert 3 * 50 == 150 and 3 * 100 + 300 == 600  # billions, across branches
    assert isclose((0.8 + 1.0 + 1.2) / 3, 1.0)
    assert isclose(rows[1][8] - rows[0][8], 43.4)
    assert isclose(rows[1][1] - rows[0][1], 3.9)
    assert not isclose(sum(rows[0][1:7]) / 6, rows[0][0])
    print('PASS: three complete English recipe paragraphs and original reference targets')
    print('PASS: all 40 Table 9 scores, warmup budgets and independent-branch arithmetic')
    print('PASS: all 22 Table 1/2 rows and 88 source-reported inventory quantities')


def main():
    text = CHAPTER.read_text('utf-8')
    target_rows = re.findall(
        r'^\| (Сохранён|Удалён) \| <code[^>]*>\[([0-9, ]+)\]</code><br>→ '
        r'<code[^>]*>\[([0-9, ]+)\]</code> \|$',
        text, flags=re.M)
    assert [kind for kind, _, _ in target_rows] == ['Сохранён', 'Удалён']
    sequences = []
    for _, ids, labels in target_rows:
        sequence = list(map(int, ids.split(',')))
        assert sequence[1:] == list(map(int, labels.split(',')))
        assert len(sequence) == 4 and sequence[-1] == 2
        sequences.append(sequence)
    assert sequences == [[17, 31, 24, 2], [17, 9, 24, 2]]
    assert isclose(-log(1 / 8) + log(3 / 4), log(6))
    assert f'{log(6):.2f}'.replace('.', ',') + ' нат' in text
    assert (10 * (len(sequences[0]) - 1), len(sequences[0]) - 1) == (30, 3)
    print('PASS: corrupted extraction changes next-token labels; same-prefix loss term and duplicate counts')

    before = 10 / 100
    after = 1 / (100 - 9)
    assert isclose(before, 0.1)
    assert isclose(after * 100, 1.098901098901099)
    assert isclose(before / after, 9.1)

    budget, web_tokens, code_tokens = 500, 900, 100  # billions
    assert isclose(budget * 0.3, 150)
    assert isclose(budget * 0.3 / code_tokens, 1.5)
    assert isclose(budget * 0.7, 350)
    assert budget * 0.7 / web_tokens < 1

    olmo = [3710, 83, 58.6, 20.8, 12.2, 11.8, 3.7]
    assert isclose(sum(olmo), 3900.1)
    assert olmo[0] / sum(olmo) > 0.95
    dolmino = [47.2, 16.6, 2.45, 5.85, 7.11, 20.8]
    assert isclose(sum(dolmino), 100.01)
    estimated_mix_size = 752 * .0323 / .472
    assert isclose(estimated_mix_size, 51.46101694915)
    assert f'{estimated_mix_size:.1f}'.replace('.', ',') + ' млрд' in text

    # OLMo pinned train_batch normalizes by input_ids.numel(), not by valid labels.
    inputs = 2 * 4096
    shifted = 2 * (4096 - 1)
    unmasked = shifted - (4096 - 1)
    assert (inputs, shifted, unmasked) == (8192, 8190, 4095)
    assert 0 < unmasked / inputs < 0.5
    assert all(value in text for value in ('8192 входных токена', '8190', '4095 оставшихся целей'))
    # The microanneal example is a counterfactual teaching calculation,
    # not a newly executed OLMo training run.
    assert 200e6 + 200e6 == 400e6
    for consumed, remaining_lr in ((100e6, 0.75), (200e6, 0.5), (400e6, 0)):
        assert 1 - consumed / 400e6 == remaining_lr
    assert 130e9 < 3 * 50e9
    print('PASS: duplicate weight, mixture budget, OLMo corpus and Dolmino shares')
    print('PASS: microanneal token budget and learning-rate schedule')
    check_original_recipe(text)
    print('PASS: Table 11 controlled mixture comparison, separate from extra steps')
    print('Chapter SHA-256:', hashlib.sha256(CHAPTER.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
