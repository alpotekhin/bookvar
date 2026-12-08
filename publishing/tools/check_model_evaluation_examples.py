"""Run the saved evaluation examples and independent checks without a model.

uv run --offline --with numpy==2.3.5 python publishing/tools/check_model_evaluation_examples.py
These are arithmetic and protocol examples, not benchmark measurements.
"""
from fractions import Fraction
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHAPTER = ROOT / '00 Учебник/18 Evaluation и методология/59 Оценивание моделей и контаминация.md'


def main():
    blocks = re.findall(r'^\x60{3}python\n(.*?)^\x60{3}[ \t]*$', CHAPTER.read_text(), re.M | re.S)
    assert len(blocks) == 12, f'Expected 12 Python examples, got {len(blocks)}'
    namespace = {}
    for number, block in enumerate(blocks, 1):
        exec(compile(block, f'{CHAPTER}:python-{number}', 'exec'), namespace)

    # Same marginals, two different paired tables and uncertainty estimates.
    for counts, expected in (((50, 10, 5, 35), .0384057287),
                             ((25, 35, 30, 10), .0804673847)):
        both, only_a, only_b, neither = counts
        assert sum(counts) == 100
        assert (both + only_a, both + only_b) == (60, 55)
        differences = [0] * (both + neither) + [1] * only_a + [-1] * only_b
        mean = Fraction(sum(differences), len(differences))
        variance = sum((x - mean) ** 2 for x in differences) / len(differences)
        assert mean == Fraction(5, 100)
        assert abs(float(variance / 100) ** .5 - expected) < 1e-8

    # Removing exposed questions changes the sample, not the model.
    assert Fraction(60, 100) - Fraction(55, 100) == Fraction(1, 20)
    assert Fraction(60 - 8, 92) - Fraction(55, 92) == Fraction(-3, 92)

    # Identical per-group rates and different test mixtures.
    rates = (Fraction(9, 10), Fraction(4, 10))
    mixtures = ((80, 20), (20, 80))
    correct = [tuple(n * rate for n, rate in zip(counts, rates)) for counts in mixtures]
    assert correct == [(72, 8), (18, 32)]
    assert tuple(sum(outcomes) / 100 for outcomes in correct) == (Fraction(4, 5), Fraction(1, 2))
    for counts, outcomes in zip(mixtures, correct):
        assert sum(value / count for value, count in zip(outcomes, counts)) / 2 == Fraction(65, 100)

    # Ties count in the upper tail; the observed order contributes one.
    pvalue = namespace['permutation_pvalue']
    assert pvalue(-1, [-2, 0, -1, -3]) == float(Fraction(3, 5))
    print(f'{len(blocks)} chapter examples and paired, filtered, reweighted and permutation controls passed.')


if __name__ == '__main__':
    main()
