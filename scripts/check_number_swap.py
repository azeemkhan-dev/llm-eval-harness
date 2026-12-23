"""Check the answers of the number-swap questions against formulas written separately.

The harness works out each new answer from the notes in GSM8K's solution. The formulas below
were written from the question text instead. Each one takes the question's numbers in order
and has to give GSM8K's own answer for the original question and the generated answer for
the rewritten one. No model is called.

    python scripts/check_number_swap.py
"""

import math
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

from evalharness.dataset import GSM8K_TEST_SHA256, load_gsm8k
from evalharness.variants import find_mentions, load_variant_set, select_variants

VARIANTS = Path("evalsets/gsm8k_test_200_seed2026_number_swap.json")


def pct(x: Fraction) -> Fraction:
    return x / 100


# GSM8K index -> answer, given the question's numbers in order (number words included).
FORMULAS: dict[int, Callable[[list[Fraction]], Fraction]] = {
    0: lambda n: (n[0] - n[1] - n[2]) * n[3],
    18: lambda n: n[0] * 7 * n[1] / 12,
    23: lambda n: n[0] * 4,
    28: lambda n: n[1] - n[2] - n[3],
    50: lambda n: n[0] * 7 / 12 * n[1],
    51: lambda n: n[0] * (n[2] - n[1]) / n[3],
    67: lambda n: n[0] + 3 * (n[0] - n[1]),
    68: lambda n: 3 * n[0] / n[1],
    105: lambda n: n[1] * n[0] + n[1],
    131: lambda n: 2 * n[0] - n[1],
    156: lambda n: n[0] * (n[1] + n[2] + n[3]),
    165: lambda n: n[1] - n[2] - n[3] - n[4] - n[5],
    185: lambda n: n[0] * 3 / 2,
    188: lambda n: n[2] / (n[3] - n[0] - n[1]),
    197: lambda n: n[0] - n[1] - n[2],
    200: lambda n: (n[0] + n[1]) * n[2],
    201: lambda n: n[3] * 52 * (1 + pct(n[2])) + n[1],
    217: lambda n: 2 * n[0] + n[1],
    243: lambda n: n[0] - n[1] * n[3] - n[2],
    248: lambda n: n[0] * n[1] * n[2],
    249: lambda n: ((n[0] - 1) * n[1] + n[2]) * n[4],
    264: lambda n: 3 * n[0] + 2 * n[1] + n[2],
    268: lambda n: n[0] * n[2] + n[1] * n[3],
    277: lambda n: (n[0] * n[2] + n[1] * n[3]) / 60,
    299: lambda n: n[0] * 2 * n[1] * n[2] * n[3] + n[4] * 12,
    304: lambda n: (n[0] * n[1] * n[2] + n[3]) * 4,
    306: lambda n: n[0] / 3 / 2,
    316: lambda n: (n[0] + n[1] + n[0] * n[2] / n[3]) * n[4],
    327: lambda n: n[0] - n[1] - n[2] + 2 * n[2] - n[3] - n[4],
    349: lambda n: (n[0] * n[3] + n[1] + n[2]) * 12,
    398: lambda n: n[0] + n[0] / 3 + 2 * n[0] / 3 - n[-1],
    402: lambda n: 4 * n[0] / n[2] - 4 * n[1] / n[3],
    409: lambda n: n[0] * n[1] * n[2] * 4 * (1 + Fraction(3, 4)),
    414: lambda n: n[0] * n[2] * (1 - pct(n[1])),
    456: lambda n: 2 * (n[0] + n[0] * (1 + pct(n[1]))),
    457: lambda n: n[0] * 3 / 2 - n[-1],
    468: lambda n: n[0] + 2 * (n[1] + n[2] + n[3]) - n[4],
    477: lambda n: n[3] - (n[0] + n[1] - n[2]),
    491: lambda n: n[1] - n[0] * n[2],
    515: lambda n: n[0] * n[1] * (n[3] - n[2]),
    529: lambda n: (n[1] - n[0]) / n[0],
    530: lambda n: n[3] * n[4] + n[5] + (n[0] - n[4] - 1) * n[1],
    532: lambda n: (2 * (n[0] - n[1] + n[2]) - n[3]) - n[2] - (n[0] - n[1]),
    549: lambda n: n[1] * n[2] - n[0],
    550: lambda n: (n[1] * n[5] + n[2] * n[6] + n[3] + n[4]) * (1 - pct(n[-1])),
    589: lambda n: (n[0] + n[1]) * n[2],
    602: lambda n: n[2] / (n[0] / n[1]),
    621: lambda n: n[0] * 2 * n[1] * n[2],
    630: lambda n: n[3] * pct(n[1]) * (1 - pct(n[2])),
    632: lambda n: 3 * n[0] + 2 * n[1] - n[2],
    641: lambda n: n[1] * (1 + pct(n[0])) * Fraction(25, 2),
    654: lambda n: n[2] * n[3] / n[1] / 12,
    667: lambda n: n[0] * n[1] + n[2],
    688: lambda n: n[3] * 60 - n[0] - n[1] - n[2],
    723: lambda n: n[0] + n[1] - n[2] - n[3],
    730: lambda n: n[0] * n[2] / n[1],
    744: lambda n: sum(n) / 7,
    758: lambda n: n[1] * (1 - pct(n[0])),
    770: lambda n: n[0] * n[2] - n[1] * n[3],
    797: lambda n: 2 * n[0] + n[1],
    799: lambda n: n[2] * n[0] - n[3] * n[1],
    843: lambda n: n[0] * n[1] - n[2] * n[3] - n[4] * n[5],
    861: lambda n: n[1] * 12 - 6,
    864: lambda n: n[1] - n[2] * n[3] - n[4],
    886: lambda n: n[0] * (1 - pct(n[1])) / 2,
    888: lambda n: (n[0] - n[1]) / n[3],
    889: lambda n: n[1] * n[3] - n[0] * n[2],
    927: lambda n: (n[0] * n[2] + n[1] * n[3]) / 3,
    936: lambda n: n[2] - n[0] - n[5] * 5,
    937: lambda n: n[2] * n[0] + n[3] * (2 * n[0] - n[1]),
    938: lambda n: (n[0] * n[1] - n[2] - n[3] - n[5] * n[6]) / n[4],
    962: lambda n: n[1] * (2 + pct(n[2])),
    974: lambda n: (n[0] + n[1] + n[2] - n[3]) / n[4],
    980: lambda n: n[0] + n[0] + n[1] + 2 * n[0],
    981: lambda n: n[0] * (1 + n[1] * 3 / 2) / n[-1],
    1004: lambda n: n[2] / n[0] - n[3] / n[1],
    1007: lambda n: n[1] + (n[1] + n[2]) + (n[1] + n[2] - n[3]),
    1018: lambda n: n[2] / n[1] * n[0],
    1019: lambda n: n[0] - n[1] - n[2] + 2 * n[2] + n[3],
    1020: lambda n: 4 * n[0] + n[1],
    1033: lambda n: (n[2] - n[3]) / n[0],
    1037: lambda n: n[4] - n[0] * n[2] - n[1] * n[3],
    1048: lambda n: n[0] * (1 - 3 * pct(n[2])),
    1050: lambda n: n[0] - n[1] * n[2],
    1055: lambda n: 12 * n[1] * (1 + pct(n[0])),
    1064: lambda n: n[0] * (3 + n[1]) + n[2] + n[3],
    1071: lambda n: n[0] + n[2] * (n[3] + n[4] + n[5] - n[6] - n[1]),
    1117: lambda n: n[2] / (n[0] / n[1]),
    1120: lambda n: 2 * 2 * n[0] * n[1],
    1122: lambda n: (n[0] - n[7] - n[6] * (n[2] * n[3] + n[4] * n[5])) / n[6],
    1142: lambda n: n[1] - 3 * n[0],
    1146: lambda n: n[0] - n[0] / n[1] * pct(n[3]) * n[2],
    1155: lambda n: n[1] * (2 + pct(n[2])),
    1178: lambda n: 3 * n[0] + n[1],
    1182: lambda n: n[0] / n[1] / n[3] * n[2],
    1194: lambda n: n[0] * n[1] * 10,
    1199: lambda n: (24 - 4 - n[3] - n[4]) / 4,
    1201: lambda n: n[0] / 3 + n[0] * 2 / 3 * Fraction(5, 11),
    1210: lambda n: n[0] * n[1] - n[2],
    1230: lambda n: n[0] * n[2] + n[4] * n[0] * Fraction(3, 4),
    1257: lambda n: n[0] / n[1] * n[2],
    1271: lambda n: n[0] - n[1] * Fraction(7, 2),
    1272: lambda n: n[0] * n[3] + n[1] * n[3] * pct(n[4]),
    1274: lambda n: 2 * n[0] + n[1] + n[2] * n[3],
    1301: lambda n: n[0] + n[1] + n[2] - 3 - 2 - 2 + 12,
}


def main() -> int:
    dataset = load_gsm8k(expected_sha256=GSM8K_TEST_SHA256)
    swapped = select_variants(dataset, load_variant_set(VARIANTS))
    mismatches = 0
    ratios = []
    for item in swapped:
        original = dataset.items[item.index]
        ratios.append(float(item.reference / original.reference))
        for version in (original, item):
            answer = FORMULAS[item.index]([m.value for m in find_mentions(version.question)])
            if answer != version.reference:
                mismatches += 1
                print(f"{version.id}: formula gives {answer}, reference is {version.reference}")
    mean_ratio = math.exp(sum(map(math.log, ratios)) / len(ratios))
    print(f"{len(swapped)} questions, {mismatches} mismatches")
    print(f"new answer / old answer: geometric mean {mean_ratio:.2f}")
    print(f"bigger than the original in {sum(r > 1 for r in ratios)} questions")
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
