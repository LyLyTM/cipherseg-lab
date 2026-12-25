import math
import random
import unittest
from fractions import Fraction

from cipherseglab.core import (
    DEFAULT_CODEWORDS, DIGRAPH_MEANINGS, FULL_CODEWORDS, FULL_MEANINGS,
    HOMOPHONE_MEANINGS, NULL_MEANINGS, best_parse_plaintext, decode,
    distinct_keys, em_decipher, encode, encoding_weight, key_accuracy,
    key_logweight_dp, key_weight_exact_dp, key_weights, letter_accuracy,
    map_key, parse_count, parses, posterior, posterior_float, strong_lm,
    symmetric_lm, synthetic_trial, toy_lm, unigram_lm,
)


class TestParses(unittest.TestCase):
    def test_parse_enumeration(self):
        ps = parses("121", DEFAULT_CODEWORDS)
        self.assertIn((0, 2, 0), ps)      # 1|2|1
        self.assertIn((1, 0), ps)         # 12|1
        self.assertEqual(len(ps), parse_count("121", DEFAULT_CODEWORDS))

    def test_parse_count_fibonacci(self):
        # codewords {1, 11}: parses of "1"*n follow Fibonacci
        cw = ("1", "11")
        counts = [parse_count("1" * n, cw) for n in range(1, 9)]
        self.assertEqual(counts, [1, 2, 3, 5, 8, 13, 21, 34])

    def test_prefix_free_unique_parse(self):
        cw = ("11", "12", "21", "22", "23")
        self.assertEqual(parse_count("112123", cw), 1)

    def test_no_parse(self):
        self.assertEqual(parses("9", DEFAULT_CODEWORDS), [])
        self.assertEqual(parse_count("9", DEFAULT_CODEWORDS), 0)


class TestExactPosterior(unittest.TestCase):
    def setUp(self):
        self.lm = toy_lm()

    def test_dp_equals_enumeration_exact(self):
        rng = random.Random(7)
        for _ in range(20):
            key = tuple(rng.choice(distinct_keys(FULL_MEANINGS)))
            pt = self.lm.sample(rng, 9)
            ct, _ = encode(pt, key, FULL_CODEWORDS, rng, p_null=0.15)
            w_enum = sum(encoding_weight(p, key) * self.lm.prob(decode(p, key))
                         for p in parses(ct, FULL_CODEWORDS))
            self.assertEqual(w_enum,
                             key_weight_exact_dp(ct, FULL_CODEWORDS, key,
                                                 self.lm))
            self.assertAlmostEqual(
                key_logweight_dp(ct, FULL_CODEWORDS, key, self.lm),
                math.log(float(w_enum)), places=9)

    def test_posterior_sums_to_one_exact(self):
        rng = random.Random(11)
        key = tuple(rng.choice(distinct_keys(NULL_MEANINGS)))
        pt = self.lm.sample(rng, 12)
        ct, _ = encode(pt, key, DEFAULT_CODEWORDS, rng, p_null=0.1)
        post = posterior(ct, DEFAULT_CODEWORDS, NULL_MEANINGS, self.lm)
        self.assertEqual(sum(post.values()), Fraction(1))
        self.assertEqual(len(post), 120)

    def test_float_matches_exact_posterior(self):
        rng = random.Random(13)
        key = tuple(rng.choice(distinct_keys(NULL_MEANINGS)))
        pt = self.lm.sample(rng, 14)
        ct, _ = encode(pt, key, DEFAULT_CODEWORDS, rng, p_null=0.1)
        exact = posterior(ct, DEFAULT_CODEWORDS, NULL_MEANINGS, self.lm)
        approx = posterior_float(ct, DEFAULT_CODEWORDS, NULL_MEANINGS,
                                 self.lm, enc_null=0.1)
        for k in exact:
            self.assertAlmostEqual(float(exact[k]), approx[k], places=9)

    def test_key_counts(self):
        self.assertEqual(len(distinct_keys(NULL_MEANINGS)), 120)
        self.assertEqual(len(distinct_keys(HOMOPHONE_MEANINGS)), 60)
        self.assertEqual(len(distinct_keys(FULL_MEANINGS)), 720)

    def test_symmetric_lm_not_identifiable(self):
        # With a fully symmetric LM every key that is a letter permutation
        # of another has identical weight; MAP mass stays tiny.
        rng = random.Random(17)
        key = tuple(rng.choice(distinct_keys(NULL_MEANINGS)))
        pt = self.lm.sample(rng, 60)
        ct, _ = encode(pt, key, DEFAULT_CODEWORDS, rng, p_null=0.1)
        post = posterior_float(ct, DEFAULT_CODEWORDS, NULL_MEANINGS,
                               symmetric_lm(), enc_null=0.1)
        self.assertLess(max(post.values()), 0.05)

    def test_long_text_recovers_key(self):
        rng = random.Random(19)
        r = synthetic_trial(rng, self.lm, DEFAULT_CODEWORDS, NULL_MEANINGS,
                            320, p_null=0.1)
        self.assertTrue(r["exact_key"])
        self.assertGreater(r["mass_true"], 0.9)


class TestEncoding(unittest.TestCase):
    def test_encode_decode_roundtrip_oracle_parse(self):
        rng = random.Random(23)
        lm = toy_lm()
        for meanings, pn in [(NULL_MEANINGS, 0.2), (DIGRAPH_MEANINGS, 0.0),
                             (HOMOPHONE_MEANINGS, 0.0)]:
            key = tuple(rng.choice(distinct_keys(meanings)))
            pt = lm.sample(rng, 50)
            ct, parse = encode(pt, key, DEFAULT_CODEWORDS, rng, p_null=pn)
            self.assertEqual(decode(parse, key), pt)
            self.assertEqual("".join(DEFAULT_CODEWORDS[e] for e in parse), ct)

    def test_encoding_weight_homophone_and_null(self):
        key = ("a", "a", "b", "c", "")
        # element 0 (homophone, h=2) + element 4 (null, weight 1/10)
        self.assertEqual(encoding_weight((0, 4), key), Fraction(1, 20))
        key2 = ("a", "b", "c", "d", "ab")
        self.assertEqual(encoding_weight((4,), key2), Fraction(4, 5))

    def test_viterbi_recovers_with_prefix_free_codewords(self):
        rng = random.Random(29)
        lm = toy_lm()
        cw = ("11", "12", "21", "22", "23")
        key = tuple(rng.choice(distinct_keys(NULL_MEANINGS)))
        pt = lm.sample(rng, 40)
        ct, _ = encode(pt, key, cw, rng, p_null=0.0)
        self.assertEqual(best_parse_plaintext(ct, cw, key, lm), pt)


class TestEM(unittest.TestCase):
    def test_em_matches_exact_map_long_text(self):
        rng = random.Random(31)
        lm = toy_lm()
        key = tuple(rng.choice(distinct_keys(NULL_MEANINGS)))
        pt = lm.sample(rng, 160)
        ct, _ = encode(pt, key, DEFAULT_CODEWORDS, rng, p_null=0.1)
        est, loglik, theta = em_decipher(ct, DEFAULT_CODEWORDS,
                                         NULL_MEANINGS, lm, rng, alpha=1.0,
                                         restarts=6, enc_null=0.1)
        self.assertEqual(est, key)
        for row in theta:
            self.assertAlmostEqual(sum(row.values()), 1.0, places=9)

    def test_em_loglik_finite(self):
        rng = random.Random(37)
        lm = strong_lm()
        key = tuple(rng.choice(distinct_keys(DIGRAPH_MEANINGS)))
        pt = lm.sample(rng, 40)
        ct, _ = encode(pt, key, DEFAULT_CODEWORDS, rng)
        est, loglik, _ = em_decipher(ct, DEFAULT_CODEWORDS,
                                     DIGRAPH_MEANINGS, lm, rng, restarts=4)
        self.assertTrue(math.isfinite(loglik))
        self.assertIn(est, distinct_keys(DIGRAPH_MEANINGS))


class TestMetricsAndLM(unittest.TestCase):
    def test_letter_accuracy(self):
        self.assertEqual(letter_accuracy("abcd", "abcd"), 1.0)
        self.assertAlmostEqual(letter_accuracy("abxd", "abcd"), 0.75)
        self.assertEqual(letter_accuracy("", "abc"), 0.0)

    def test_key_accuracy(self):
        self.assertEqual(key_accuracy(("a", "b"), ("a", "c")), 0.5)

    def test_lm_prob_eos(self):
        lm = toy_lm()
        # P("a") = start(a) * end_prob ; longer text pays (1-end) per step
        self.assertEqual(lm.prob("a"),
                         lm.start["a"] * lm.end_prob)
        self.assertAlmostEqual(math.exp(lm.logprob("abcd")),
                               float(lm.prob("abcd")), places=12)

    def test_unigram_lm_rows_equal_start(self):
        lm = unigram_lm(toy_lm())
        for a in lm.alphabet:
            self.assertEqual(lm.trans[a], lm.start)

    def test_oracle_beats_joint_on_average(self):
        lm = toy_lm()
        acc_joint = acc_oracle = 0.0
        R = 10
        for oracle in (False, True):
            rng = random.Random(41)
            acc = 0.0
            for _ in range(R):
                r = synthetic_trial(rng, lm, DEFAULT_CODEWORDS,
                                    NULL_MEANINGS, 80, p_null=0.1,
                                    oracle_segmented=oracle)
                acc += r["key_acc"]
            if oracle:
                acc_oracle = acc / R
            else:
                acc_joint = acc / R
        self.assertGreater(acc_oracle, acc_joint)


if __name__ == "__main__":
    unittest.main()
