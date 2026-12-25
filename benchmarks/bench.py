"""Benchmark tables for cipherseg-lab (deterministic seeds, stdlib only).

Run: python3 -m benchmarks.bench
"""
import random
import statistics
import time

from cipherseglab.core import (
    DEFAULT_CODEWORDS, DIGRAPH_MEANINGS, HOMOPHONE_MEANINGS, NULL_MEANINGS,
    distinct_keys, em_decipher, encode, key_accuracy, map_key, parse_count,
    perturbed_lm, posterior_float, strong_lm, symmetric_lm, synthetic_trial,
    toy_lm, unigram_lm,
)


def run_trials(R, seed=1, **kw):
    rng = random.Random(seed)
    acc = exact = mass = letter = 0.0
    for _ in range(R):
        r = synthetic_trial(rng, **kw)
        acc += r["key_acc"]
        exact += r["exact_key"]
        mass += r["mass_true"]
        letter += r["letter_acc"]
    return acc / R, exact / R, mass / R, letter / R


def fmt(t):
    return "key_acc %.2f  exact %.2f  mass_true %.3f  letter %.2f" % t


def main():
    t0 = time.time()
    lm = toy_lm()
    slm = strong_lm()

    print("== 1. Parse ambiguity: median #parses, plaintext 40 letters ==")
    for name, cw in [("overlapping 1/12/2/23/3", DEFAULT_CODEWORDS),
                     ("prefix-free 11/12/21/22/23",
                      ("11", "12", "21", "22", "23")),
                     ("all length-1", ("1", "2", "3", "4", "5"))]:
        rng = random.Random(2)
        counts = []
        for _ in range(20):
            key = tuple(rng.choice(distinct_keys(NULL_MEANINGS)))
            pt = lm.sample(rng, 40)
            ct, _ = encode(pt, key, cw, rng, p_null=0.1)
            counts.append(parse_count(ct, cw))
        print(f"  {name:32s} median {statistics.median(counts):.3g}  "
              f"max {max(counts):.3g}")

    print("== 2. Joint vs oracle-segmented, by length (null cipher) ==")
    for L in (20, 40, 80, 160, 320):
        for oracle in (False, True):
            t = run_trials(12, lm=lm, codewords=DEFAULT_CODEWORDS,
                           meanings=NULL_MEANINGS, length=L, p_null=0.1,
                           oracle_segmented=oracle)
            print(f"  L={L:4d} {'oracle' if oracle else 'joint '}  {fmt(t)}")

    print("== 3. Feature ablation at L=80 / 160 (joint) ==")
    for name, meanings, pn in [("null", NULL_MEANINGS, 0.1),
                               ("digraph", DIGRAPH_MEANINGS, 0.0),
                               ("homophone", HOMOPHONE_MEANINGS, 0.0)]:
        for L in (80, 160):
            t = run_trials(12, lm=lm, codewords=DEFAULT_CODEWORDS,
                           meanings=meanings, length=L, p_null=pn)
            print(f"  {name:10s} L={L:4d}  {fmt(t)}")

    print("== 4. Null rate: matched vs fixed enc_null=0.1 inference ==")
    for pn in (0.0, 0.1, 0.3, 0.5):
        for label, enc in [("matched", None), ("fixed 0.1", 0.1)]:
            t = run_trials(12, lm=lm, codewords=DEFAULT_CODEWORDS,
                           meanings=NULL_MEANINGS, length=80, p_null=pn,
                           enc_null=enc)
            print(f"  p_null={pn:.1f} {label:10s}  {fmt(t)}")

    print("== 5. Misspecified model (true null cipher, L=80) ==")
    base = dict(lm=lm, codewords=DEFAULT_CODEWORDS, meanings=NULL_MEANINGS,
                length=80, p_null=0.1)
    print("  correct model          ", fmt(run_trials(12, **base)))
    print("  no-null (homophone)    ",
          fmt(run_trials(12, model_meanings=HOMOPHONE_MEANINGS, **base)))
    print("  digraph instead of null",
          fmt(run_trials(12, model_meanings=DIGRAPH_MEANINGS, **base)))

    print("== 6. Language-model quality (null cipher, L=80, joint) ==")
    print("  true bigram   ", fmt(run_trials(12, **base)))
    print("  strong LM data", fmt(run_trials(
        12, lm=slm, codewords=DEFAULT_CODEWORDS, meanings=NULL_MEANINGS,
        length=80, p_null=0.1)))
    print("  unigram infer ", fmt(run_trials(12, lm_infer=unigram_lm(lm),
                                             **base)))
    print("  symmetric infer", fmt(run_trials(12, lm_infer=symmetric_lm(),
                                              **base)))
    for strength in (0.3, 0.7, 1.2):
        mism = perturbed_lm(lm, random.Random(5), strength)
        print(f"  mismatched s={strength} ", fmt(run_trials(
            12, lm_infer=mism, **base)))

    print("== 7. EM vs exact MAP, same trials (null, L=40) ==")
    for alpha in (0.2, 1.0, 3.0):
        for restarts in (1, 6):
            rng = random.Random(3)
            a = e = a2 = e2 = 0.0
            R = 12
            for _ in range(R):
                key = tuple(rng.choice(distinct_keys(NULL_MEANINGS)))
                pt = lm.sample(rng, 40)
                ct, _ = encode(pt, key, DEFAULT_CODEWORDS, rng, p_null=0.1)
                post = posterior_float(ct, DEFAULT_CODEWORDS, NULL_MEANINGS,
                                       lm, enc_null=0.1)
                est = map_key(post)
                a += key_accuracy(est, key)
                e += est == key
                est2, _, _ = em_decipher(ct, DEFAULT_CODEWORDS,
                                         NULL_MEANINGS, lm, rng, alpha=alpha,
                                         restarts=restarts, enc_null=0.1)
                a2 += key_accuracy(est2, key)
                e2 += est2 == key
            print(f"  alpha={alpha} restarts={restarts}  exactMAP "
                  f"key_acc {a/R:.2f} exact {e/R:.2f} | EM key_acc "
                  f"{a2/R:.2f} exact {e2/R:.2f}")

    print("== 8. Codeword overlap controls difficulty (null, L=80) ==")
    for name, cw in [("overlapping", DEFAULT_CODEWORDS),
                     ("prefix-free", ("11", "12", "21", "22", "23")),
                     ("all length-1", ("1", "2", "3", "4", "5")),
                     ("heavy overlap", ("1", "11", "111", "2", "22"))]:
        t = run_trials(12, lm=lm, codewords=cw, meanings=NULL_MEANINGS,
                       length=80, p_null=0.1)
        print(f"  {name:15s}  {fmt(t)}")

    print("== 9. Digraph usage rate (digraph cipher, L=160) ==")
    for pd in (0.0, 0.4, 0.8, 1.0):
        rng = random.Random(1)
        acc = exact = mass = letter = 0.0
        R = 12
        for _ in range(R):
            r = synthetic_trial(rng, lm, DEFAULT_CODEWORDS,
                                DIGRAPH_MEANINGS, 160, p_digraph=pd)
            acc += r["key_acc"]
            exact += r["exact_key"]
            mass += r["mass_true"]
            letter += r["letter_acc"]
        print(f"  p_digraph={pd:.1f}  {fmt((acc/R, exact/R, mass/R, letter/R))}")

    print("== 10. Posterior calibration: mass on true key vs exact rate ==")
    for L in (20, 40, 80, 160):
        t = run_trials(20, seed=9, lm=lm, codewords=DEFAULT_CODEWORDS,
                       meanings=NULL_MEANINGS, length=L, p_null=0.1)
        print(f"  L={L:4d}  mean mass_true {t[2]:.3f}  exact rate {t[1]:.2f}"
              f"  (uniform mass would be {1/120:.4f})")

    print(f"\nTotal {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
