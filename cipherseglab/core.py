"""Joint segmentation + decipherment of substitution ciphers: exact toy lab.

Lab model (self-defined; only the abstract of arXiv:2612.38874 was read, so
this does not reproduce the author's method or numbers):

* Plaintext is a string over a small alphabet, scored by a Markov (bigram)
  language model with rational probabilities.
* A cipher consists of ``m`` elements.  Each element has a codeword (a short
  string over a digit alphabet, lengths 1-2, not prefix-free) and a meaning:
  a plaintext chunk of length 0 (null), 1 (letter) or 2 (digraph).  Several
  elements may share a meaning (homophones).  The key is the assignment of a
  fixed multiset of meanings to the elements; the ciphertext is the
  concatenation of codewords with NO boundaries, so segmentation (parsing the
  digit string into codewords) and the key must be inferred jointly.
* Exact posterior over keys: enumerate every distinct key (permutation of
  the meaning multiset) and every parse (DP enumeration), weight by
  LM(decoded plaintext) * key prior.  All weights are exact ``Fraction``s in
  the small census; a float log-space version serves the larger sweeps.
* Regularized EM: soft key matrix theta[element][meaning], exact E-step over
  keys and parses, M-step with a Dirichlet(alpha) prior (the regularizer),
  iterated from seeded random starts.
"""
from __future__ import annotations

import itertools
import math
import random
from collections import Counter
from fractions import Fraction

# ---------------------------------------------------------------- language

class LanguageModel:
    """Bigram LM over `alphabet` with rational probabilities.

    trans[a][b] = P(next=b | prev=a); start[a] = P(first=a).
    """

    def __init__(self, alphabet, start, trans, end_prob=Fraction(1, 50)):
        self.alphabet = tuple(alphabet)
        self.start = dict(start)
        self.trans = {a: dict(row) for a, row in trans.items()}
        # P(end | last letter); length is geometric.  Without an EOS factor
        # the evidence would favour parses decoding to fewer letters.
        self.end_prob = end_prob
        assert abs(sum(self.start.values()) - 1) < Fraction(1, 10**9)
        for a in self.alphabet:
            assert abs(sum(self.trans[a].values()) - 1) < Fraction(1, 10**9)

    def prob(self, text):
        """Exact Fraction probability of a plaintext string."""
        if not text:
            return self.end_prob
        p = self.start[text[0]] * self.end_prob
        for a, b in zip(text, text[1:]):
            p *= (1 - self.end_prob) * self.trans[a][b]
        return p

    def logprob(self, text):
        if not text:
            return math.log(float(self.end_prob))
        lp = math.log(float(self.start[text[0]]))
        lp += math.log(float(self.end_prob))
        for a, b in zip(text, text[1:]):
            lp += math.log(float(1 - self.end_prob))
            lp += math.log(float(self.trans[a][b]))
        return lp

    def sample(self, rng, length):
        out = []
        prev = None
        for _ in range(length):
            row = self.start if prev is None else self.trans[prev]
            r = rng.random()
            acc = 0.0
            for ch in self.alphabet:
                acc += float(row[ch])
                if r < acc:
                    out.append(ch)
                    prev = ch
                    break
            else:
                out.append(self.alphabet[-1])
                prev = self.alphabet[-1]
        return "".join(out)


def toy_lm():
    """Asymmetric 4-letter LM (identifiable in principle)."""
    F = Fraction
    start = {"a": F(2, 5), "b": F(3, 10), "c": F(1, 5), "d": F(1, 10)}
    trans = {
        "a": {"a": F(1, 10), "b": F(1, 2), "c": F(3, 10), "d": F(1, 10)},
        "b": {"a": F(2, 5), "b": F(1, 10), "c": F(1, 10), "d": F(2, 5)},
        "c": {"a": F(3, 10), "b": F(3, 10), "c": F(1, 10), "d": F(3, 10)},
        "d": {"a": F(1, 2), "b": F(1, 5), "c": F(1, 5), "d": F(1, 10)},
    }
    return LanguageModel("abcd", start, trans)


def strong_lm():
    """Sharply asymmetric LM (closer to natural-language redundancy)."""
    F = Fraction
    start = {"a": F(1, 2), "b": F(1, 4), "c": F(3, 20), "d": F(1, 10)}
    trans = {
        "a": {"a": F(1, 20), "b": F(3, 5), "c": F(1, 4), "d": F(1, 10)},
        "b": {"a": F(3, 5), "b": F(1, 20), "c": F(1, 20), "d": F(3, 10)},
        "c": {"a": F(1, 2), "b": F(3, 10), "c": F(1, 20), "d": F(3, 20)},
        "d": {"a": F(7, 10), "b": F(1, 10), "c": F(3, 20), "d": F(1, 20)},
    }
    return LanguageModel("abcd", start, trans)


def symmetric_lm():
    """Fully symmetric LM: letters are exchangeable, key not identifiable."""
    F = Fraction
    start = {c: F(1, 4) for c in "abcd"}
    trans = {a: {b: F(1, 4) for b in "abcd"} for a in "abcd"}
    return LanguageModel("abcd", start, trans)


def perturbed_lm(lm, rng, strength=0.5):
    """Corpus-mismatch LM: multiplicative lognormal noise, renormalized."""
    def jitter(row):
        w = {c: float(p) * math.exp(strength * rng.gauss(0, 1))
             for c, p in row.items()}
        s = sum(w.values())
        return {c: Fraction(v / s).limit_denominator(10**6)
                for c, v in w.items()}
    # renormalize exactly after rounding
    def exact(row):
        s = sum(row.values())
        return {c: p / s for c, p in row.items()}
    return LanguageModel(lm.alphabet, exact(jitter(lm.start)),
                         {a: exact(jitter(lm.trans[a])) for a in lm.alphabet})


def unigram_lm(lm):
    """Order-0 reduction: stationary-ish letter frequencies = start dist."""
    start = dict(lm.start)
    trans = {a: dict(lm.start) for a in lm.alphabet}
    return LanguageModel(lm.alphabet, start, trans)

# ------------------------------------------------------------------- cipher

DEFAULT_CODEWORDS = ("1", "12", "2", "23", "3")
# one feature at a time (5 elements, 120 keys) so exact censuses stay fast;
# the full 6-element combination is used only in the small exact census.
NULL_MEANINGS = ("a", "b", "c", "d", "")        # one null element
DIGRAPH_MEANINGS = ("a", "b", "c", "d", "ab")   # one digraph element
HOMOPHONE_MEANINGS = ("a", "a", "b", "c", "d")  # two elements for a
DEFAULT_MEANINGS = NULL_MEANINGS
FULL_CODEWORDS = ("1", "12", "2", "23", "3", "31")
FULL_MEANINGS = ("a", "b", "c", "d", "", "ab")  # null + digraph, 720 keys
LETTER_MEANINGS = ("a", "b", "c", "d")          # 4 elements, 1-1


def distinct_keys(meanings):
    """All distinct assignments (tuples) of the meaning multiset to elements."""
    return sorted(set(itertools.permutations(meanings)))


def parses(ciphertext, codewords):
    """All segmentations of ciphertext into codewords.

    Returns list of tuples of element indices.  DP enumeration; the count
    grows like a Fibonacci-style recurrence when codewords overlap.
    """
    n = len(ciphertext)
    memo = {n: [()]}

    def rec(i):
        if i in memo:
            return memo[i]
        out = []
        for e, cw in enumerate(codewords):
            if ciphertext.startswith(cw, i):
                for rest in rec(i + len(cw)):
                    out.append((e,) + rest)
        memo[i] = out
        return out

    return rec(0)


def parse_count(ciphertext, codewords):
    """Number of parses by DP counting (no enumeration)."""
    n = len(ciphertext)
    dp = [0] * (n + 1)
    dp[n] = 1
    for i in range(n - 1, -1, -1):
        dp[i] = sum(dp[i + len(cw)] for cw in codewords
                    if ciphertext.startswith(cw, i))
    return dp[0]


def decode(parse, key):
    return "".join(key[e] for e in parse)


ENC_NULL = Fraction(1, 10)      # weight per null element occurrence
ENC_DIGRAPH = Fraction(4, 5)    # weight per digraph element occurrence


def encoding_weight(parse, key, enc_null=ENC_NULL, enc_digraph=ENC_DIGRAPH):
    """P(encoding choices | plaintext, key), lab version: each null element
    occurrence weighs ENC_NULL, each digraph occurrence ENC_DIGRAPH, and an
    occurrence of a meaning shared by h homophone elements weighs 1/h.
    Omitting this factor makes the evidence favour keys that assign the
    null/digraph meanings to the most frequent elements."""
    counts = Counter(key)
    w = Fraction(1)
    for e in parse:
        meaning = key[e]
        w /= counts[meaning]
        if meaning == "":
            w *= enc_null
        elif len(meaning) == 2:
            w *= enc_digraph
    return w


def encode(plaintext, key, codewords, rng, p_null=0.0, p_digraph=0.8):
    """Encode with the true key.  Returns (ciphertext, true_parse).

    Digraph elements are used greedily with prob. p_digraph when the next
    two letters match; homophone elements are chosen uniformly; null
    elements are inserted between letters with prob. p_null.
    """
    by_meaning = {}
    for e, meaning in enumerate(key):
        by_meaning.setdefault(meaning, []).append(e)
    nulls = by_meaning.get("", [])
    parse = []
    i = 0
    while i < len(plaintext):
        if nulls and parse and rng.random() < p_null:
            parse.append(rng.choice(nulls))
            continue
        two = plaintext[i:i + 2]
        if len(two) == 2 and two in by_meaning and rng.random() < p_digraph:
            parse.append(rng.choice(by_meaning[two]))
            i += 2
        else:
            parse.append(rng.choice(by_meaning[plaintext[i]]))
            i += 1
    if nulls and rng.random() < p_null:
        parse.append(rng.choice(nulls))
    return "".join(codewords[e] for e in parse), tuple(parse)

# ------------------------------------------------------------- exact posterior

def key_weights(ciphertext, codewords, meanings, lm, parse_list=None):
    """Exact Fraction weight of every key: sum over parses of LM(decoded).

    Uniform prior over distinct keys.  Returns dict key -> Fraction.
    """
    if parse_list is None:
        parse_list = parses(ciphertext, codewords)
    weights = {}
    for key in distinct_keys(meanings):
        w = Fraction(0)
        for parse in parse_list:
            w += encoding_weight(parse, key) * lm.prob(decode(parse, key))
        weights[key] = w
    return weights


def posterior(ciphertext, codewords, meanings, lm, parse_list=None):
    """Exact posterior over keys as dict key -> Fraction (sums to 1)."""
    weights = key_weights(ciphertext, codewords, meanings, lm, parse_list)
    total = sum(weights.values())
    if total == 0:
        raise ValueError("ciphertext has no parse / zero evidence")
    return {k: w / total for k, w in weights.items()}


def map_key(post):
    return max(post.items(), key=lambda kv: kv[1])[0]


def key_accuracy(est, true):
    return sum(1 for a, b in zip(est, true) if a == b) / len(true)


def best_parse_plaintext(ciphertext, codewords, key, lm):
    """Viterbi decode under a fixed key: max-LM plaintext over all parses.

    DP over (position, last plaintext letter); ties broken by first found.
    """
    n = len(ciphertext)
    # dp[pos][last] = (logprob, plaintext); last = "" for start
    dp = [dict() for _ in range(n + 1)]
    dp[0][""] = (0.0, "")
    for i in range(n):
        for last, (lp, text) in dp[i].items():
            for e, cw in enumerate(codewords):
                if not ciphertext.startswith(cw, i):
                    continue
                chunk = key[e]
                lp = lp + math.log(float(encoding_weight((e,), key)))
                if chunk == "":
                    nlp, nlast = lp, last
                elif last == "":
                    nlp = lp + lm.logprob(chunk)
                    nlast = chunk[-1]
                else:
                    nlp = lp + math.log(float(lm.trans[last][chunk[0]]))
                    nlp += sum(math.log(float(lm.trans[a][b]))
                               for a, b in zip(chunk, chunk[1:]))
                    nlast = chunk[-1]
                j = i + len(cw)
                if nlast not in dp[j] or nlp > dp[j][nlast][0]:
                    dp[j][nlast] = (nlp, text + chunk)
    if not dp[n]:
        raise ValueError("ciphertext has no parse")
    return max(dp[n].values(), key=lambda t: t[0])[1]


def letter_accuracy(est, true):
    """1 - Levenshtein(est, true) / max(len) : shift-tolerant similarity."""
    if not true:
        return 1.0 if not est else 0.0
    prev = list(range(len(est) + 1))
    for i, ct in enumerate(true, 1):
        cur = [i]
        for j, ce in enumerate(est, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ct != ce)))
        prev = cur
    return 1.0 - prev[-1] / max(len(est), len(true))

# ------------------------------------------------------------ DP evidence

def _matches(ciphertext, codewords):
    """matches[i] = list of (element, next_position) starting at i."""
    return [[(e, i + len(cw)) for e, cw in enumerate(codewords)
             if ciphertext.startswith(cw, i)]
            for i in range(len(ciphertext))]


def _element_factors(key, lm, enc_null=0.1, enc_digraph=0.8):
    """factors[e][state] = (next_state, log factor).

    State is the last plaintext letter, or "" before any letter.  The factor
    is the LM probability of the element's chunk given that state.
    """
    states = [""] + list(lm.alphabet)
    factors = []
    for e, chunk in enumerate(key):
        enc = math.log(float(encoding_weight((e,), key, enc_null, enc_digraph)))
        row = {}
        for st in states:
            if chunk == "":
                row[st] = (st, enc)
            elif st == "":
                # start of text: start prob + internal transitions, no EOS
                # yet (EOS is added once at the end of the DP) and no
                # (1-end) factor for the first letter
                lp = math.log(float(lm.start[chunk[0]]))
                lp += sum(math.log(float(1 - lm.end_prob))
                          + math.log(float(lm.trans[a][b]))
                          for a, b in zip(chunk, chunk[1:]))
                row[st] = (chunk[-1], enc + lp)
            else:
                lp = math.log(float(1 - lm.end_prob))
                lp += math.log(float(lm.trans[st][chunk[0]]))
                lp += sum(math.log(float(1 - lm.end_prob))
                          + math.log(float(lm.trans[a][b]))
                          for a, b in zip(chunk, chunk[1:]))
                row[st] = (chunk[-1], enc + lp)
        factors.append(row)
    return factors


def _logaddexp(a, b):
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a))


def key_logweight_dp(ciphertext, codewords, key, lm, matches=None,
                     enc_null=0.1, enc_digraph=0.8):
    """Log of sum over parses of LM(decoded), by forward DP (no enumeration).

    DP state: (position in ciphertext, last plaintext letter or start).
    """
    n = len(ciphertext)
    if matches is None:
        matches = _matches(ciphertext, codewords)
    factors = _element_factors(key, lm, enc_null, enc_digraph)
    dp = [dict() for _ in range(n + 1)]
    dp[0][""] = 0.0
    for i in range(n):
        if not dp[i]:
            continue
        for e, j in matches[i]:
            row = factors[e]
            for st, lp in dp[i].items():
                nst, lf = row[st]
                dp[j][nst] = _logaddexp(dp[j].get(nst, -math.inf), lp + lf)
    total = -math.inf
    for lp in dp[n].values():
        total = _logaddexp(total, lp + math.log(float(lm.end_prob)))
    return total


def key_logweights(ciphertext, codewords, meanings, lm, parse_list=None,
                   enc_null=0.1, enc_digraph=0.8):
    """Float log weight of every key.  With parse_list given (oracle
    segmentation), weights sum over those parses only."""
    if parse_list is not None:
        out = {}
        for key in distinct_keys(meanings):
            terms = [lm.logprob(decode(p, key))
                     + math.log(float(encoding_weight(p, key, enc_null, enc_digraph)))
                     for p in parse_list]
            mx = max(terms)
            out[key] = mx + math.log(sum(math.exp(t - mx) for t in terms))
        return out
    matches = _matches(ciphertext, codewords)
    return {key: key_logweight_dp(ciphertext, codewords, key, lm, matches,
                                  enc_null, enc_digraph)
            for key in distinct_keys(meanings)}


def posterior_float(ciphertext, codewords, meanings, lm, parse_list=None,
                    enc_null=0.1, enc_digraph=0.8):
    lw = key_logweights(ciphertext, codewords, meanings, lm, parse_list,
                        enc_null, enc_digraph)
    mx = max(lw.values())
    w = {k: math.exp(v - mx) for k, v in lw.items()}
    s = sum(w.values())
    return {k: v / s for k, v in w.items()}


def key_weight_exact_dp(ciphertext, codewords, key, lm):
    """Exact Fraction evidence of one key by forward DP; cross-checks the
    parse-enumeration version on short ciphertexts."""
    n = len(ciphertext)
    matches = _matches(ciphertext, codewords)
    dp = [dict() for _ in range(n + 1)]
    dp[0][""] = Fraction(1)
    for i in range(n):
        for e, j in matches[i]:
            chunk = key[e]
            for st, p in dp[i].items():
                enc = encoding_weight((e,), key)
                if chunk == "":
                    nst, f = st, enc
                elif st == "":
                    f = enc * lm.start[chunk[0]]
                    for a, b in zip(chunk, chunk[1:]):
                        f *= (1 - lm.end_prob) * lm.trans[a][b]
                    nst = chunk[-1]
                else:
                    f = enc * (1 - lm.end_prob) * lm.trans[st][chunk[0]]
                    for a, b in zip(chunk, chunk[1:]):
                        f *= (1 - lm.end_prob) * lm.trans[a][b]
                    nst = chunk[-1]
                dp[j][nst] = dp[j].get(nst, Fraction(0)) + p * f
    return sum(dp[n].values(), Fraction(0)) * lm.end_prob


# ------------------------------------------------------------------------ EM

def em_decipher(ciphertext, codewords, meanings, lm, rng, alpha=1.0,
                iters=60, restarts=8, enc_null=0.1, enc_digraph=0.8):
    """Regularized EM over soft key assignments.

    theta[e][meaning] is a soft assignment; the E-step computes the exact
    posterior over keys weighted by prod_e theta[e][key[e]] times the parse
    evidence, the M-step sets theta proportional to expected counts plus
    (alpha - 1) pseudo-counts (Dirichlet regularization; alpha > 1 pulls
    toward uniform, alpha < 1 sharpens).  Returns (best_key, best_loglik,
    theta) for the restart with the highest final observed log-likelihood
    (logsumexp over keys of key logweight + log prior term).
    """
    keys = distinct_keys(meanings)
    lw = key_logweights(ciphertext, codewords, meanings, lm,
                        enc_null=enc_null, enc_digraph=enc_digraph)
    m = len(codewords)
    uniq = sorted(set(meanings))
    best = None
    for _ in range(restarts):
        theta = []
        for e in range(m):
            row = {mu: rng.random() + 0.05 for mu in uniq}
            s = sum(row.values())
            theta.append({mu: v / s for mu, v in row.items()})
        loglik = None
        for _it in range(iters):
            # E-step
            logw = {}
            for key in keys:
                logw[key] = lw[key] + sum(math.log(theta[e][key[e]])
                                          for e in range(m))
            mx = max(logw.values())
            loglik = mx + math.log(sum(math.exp(v - mx)
                                       for v in logw.values()))
            post = {k: math.exp(v - loglik) for k, v in logw.items()}
            # M-step with Dirichlet(alpha) pseudo-counts
            new_theta = []
            for e in range(m):
                row = {mu: max(alpha - 1.0, 0.0) + 1e-12 for mu in uniq}
                for key, p in post.items():
                    row[key[e]] += p
                s = sum(row.values())
                new_theta.append({mu: v / s for mu, v in row.items()})
            delta = max(abs(new_theta[e][mu] - theta[e][mu])
                        for e in range(m) for mu in uniq)
            theta = new_theta
            if delta < 1e-10:
                break
        # hard key: best posterior key under final theta
        logw = {key: lw[key] + sum(math.log(theta[e][key[e]])
                                   for e in range(m)) for key in keys}
        hard = max(logw.items(), key=lambda kv: kv[1])[0]
        if best is None or loglik > best[1]:
            best = (hard, loglik, theta)
    return best

# ------------------------------------------------------------------ census

def synthetic_trial(rng, lm, codewords, meanings, length, p_null=0.0,
                    p_digraph=0.8, lm_infer=None, model_meanings=None,
                    oracle_segmented=False, enc_null=None):
    """One synthetic cipher + exact-posterior recovery.  Returns dict."""
    true_key = tuple(rng.choice(distinct_keys(meanings)))
    plaintext = lm.sample(rng, length)
    ciphertext, true_parse = encode(plaintext, true_key, codewords, rng,
                                    p_null=p_null, p_digraph=p_digraph)
    infer_lm = lm_infer or lm
    model = model_meanings or meanings
    parse_list = [true_parse] if oracle_segmented else None
    if enc_null is None:
        enc_null = max(p_null, 0.01)
    post = posterior_float(ciphertext, codewords, model, infer_lm,
                           parse_list=parse_list, enc_null=enc_null)
    est = map_key(post)
    # posterior mass on the true key (0 if the model excludes it)
    mass_true = post.get(true_key, 0.0)
    decoded = best_parse_plaintext(ciphertext, codewords, est, infer_lm)
    return {
        "plaintext": plaintext,
        "ciphertext": ciphertext,
        "true_key": true_key,
        "est_key": est,
        "key_acc": key_accuracy(est, true_key),
        "exact_key": est == true_key,
        "mass_true": mass_true,
        "decoded": decoded,
        "letter_acc": letter_accuracy(decoded, plaintext),
        "n_parses": parse_count(ciphertext, codewords),
    }
