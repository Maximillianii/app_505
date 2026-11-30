import itertools
import unittest

from algorithms import hirschberg, last_row, lcs


# Скатано с нейронки



class AlgorithmTests(unittest.TestCase):
    def check(self, a, b, length):
        for algorithm in (lcs, hirschberg):
            text, pairs, cells, table = algorithm(a, b)
            self.assertEqual(len(text), length)
            self.assertEqual("".join(a[i] for i, _ in pairs), text)
            self.assertEqual("".join(b[j] for _, j in pairs), text)
            self.assertTrue(all(i < k and j < l for (i, j), (k, l) in zip(pairs, pairs[1:])))
            self.assertGreaterEqual(cells, 0)

    def test_known_example(self):
        self.check("ACGTGA", "AGTA", 4)
        text, pairs, cells, table = lcs("ACGTGA", "AGTA")
        self.assertEqual(text, "AGTA")
        self.assertEqual(pairs, [(0, 0), (2, 1), (3, 2), (5, 3)])
        self.assertEqual((cells, table[-1][-1]), (24, 4))
        self.assertEqual(hirschberg("ACGTGA", "AGTA")[2:], (36, None))

    def test_empty_inputs(self):
        for a, b in [("", ""), ("", "ABC"), ("ABC", "")]:
            self.check(a, b, 0)
            self.assertEqual(hirschberg(a, b), ("", [], 0, None))
            self.assertEqual(lcs(a, b)[2], 0)

    def test_ties_repeats_and_unicode(self):
        for a, b, length in [("AB", "BA", 1), ("AAAA", "AAA", 3),
                             ("ABCBDAB", "BDCABA", 4), ("αЖβ", "Жβ", 2)]:
            self.check(a, b, length)

    def test_swapped_and_unbalanced_inputs(self):
        self.check("AGTA", "ACGTGA", 4)
        self.assertEqual(hirschberg("AGTA", "ACGTGA")[1], [(0, 0), (1, 2), (2, 3), (3, 5)])
        self.assertEqual(hirschberg("A" * 1000 + "B", "B")[1:3], ([(1000, 0)], 0))
        self.assertEqual(hirschberg("A" * 1000, "BC")[0], "")

    def test_forward_and_backward_profiles(self):
        self.assertEqual(last_row("ACGTGA", "AGTA", 0, 3), [0, 1, 2, 2, 2])
        self.assertEqual(last_row("ACGTGA", "AGTA", 3, reverse=True)[::-1], [2, 2, 2, 1, 0])
        self.assertEqual(last_row("AAAB", "BAAB"), [0, 1, 1, 2, 3])
        self.assertEqual(last_row("xAAABz", "yBAABw", 1, 5, 1, 5, True), [0, 1, 2, 3, 3])
        self.assertEqual(last_row("", "AB"), [0, 0, 0])

    def test_against_independent_small_bruteforce(self):
        def subsequences(text):
            return {"".join(text[i] for i in positions)
                    for size in range(len(text) + 1)
                    for positions in itertools.combinations(range(len(text)), size)}
        strings = ["".join(chars) for size in range(4)
                   for chars in itertools.product("AB", repeat=size)]
        for a in strings:
            for b in strings:
                expected = max(map(len, subsequences(a) & subsequences(b)))
                self.check(a, b, expected)


if __name__ == "__main__":
    unittest.main()
