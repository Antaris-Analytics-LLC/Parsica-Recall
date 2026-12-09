# Parsica Recall

A deterministic benchmark for the memory of AI agents. It asks one question: when an agent needs a memory, does the memory system put the right record in front of it?

Recall scores retrieval only. The judge never calls a model. The window it scores is set by the size of the store, not by the system being tested. Every number can be re-derived from the per-question records a run writes.

- Version: `1.0.0b5`, a beta. Recall stays in beta until it has been adequately used or peer reviewed.
- Spec: `recall/1.0`, in [docs/spec.md](https://github.com/Antaris-Analytics-LLC/Parsica-Recall/blob/main/docs/spec.md). Where the spec and the code disagree, the spec wins.
- Current question set: `v11`, interim, over a public synthetic pool of 10,000 records. Interim means the set fails one of its own release gates, `GATE_CATEGORY_MINIMUMS`: a category needs 25 questions to be reported alone, and three hold fewer (knowledge_update 11, correction_handling 7, recency_preference 15). v11 is frozen, so the fix is the next question set, `v12`, over a larger pool with more planted changes. The schema has 13 categories.
- License: MIT.

## Why it exists

Benchmark numbers are easy to move. Pick a friendlier k, a smaller pool, a kinder judge model or a stronger answer model, and the same system looks better. Recall is built so that none of those choices belong to the system under test:

1. **The judge never calls a model.** The headline is an id match: a question scores when a record its answer key names is in the window. Two string checks, a normalized phrase match and a token overlap, print beside it as diagnostics and never headline a result. Two people running the same inputs get the same bytes.
2. **k and N are set by the benchmark.** The window comes from the size of the pool, so every system at the same size is judged on the same window, and the chance line is printed beside every number.
3. **Every result can be re-derived.** A run writes each question's full window, with ids, ranks and scores, and a manifest with the hashes of everything that went in.

Recall publishes no system's numbers, its maintainers' own included. The only numbers in this repository are calibration: plain BM25 and an oracle, so a reader knows where the floor and the ceiling sit.

## Quick start

Python 3.11 or later. Standard library only.

```bash
pip install parsica-recall

# Plain BM25 on the current question set, run twice and checked for determinism
parsica-recall run --adapter bm25 --verify

# The ceiling (reads the question file, which no real system may do)
parsica-recall run --adapter oracle --verify
```

From a clone, with nothing installed, `python -m parsica_recall run --adapter bm25 --verify` does the same.

A run prints a report and writes `results/<qset>_<adapter>.json` in the folder you ran it from, plus two CSVs beside it: the recall curve, and the per-category and per-difficulty breakdowns. The last line of the report is the one-line result:

```
recall/1.0 track=none band=L N=10000 k=15 window=20 qset=v11@2e5b2c03 writer=anthropic/claude-opus-5-5 gold@15=87.58 skill@15=87.56 hard@15=65.38 gold@1=59.66 gold@5=82.36 gold@10=85.89 gold@20=88.5 mrr@20=0.69 version=48.48 chance@15=0.1449 floor@15=87.58 ceiling5=516 adapter=bm25@1.0 verified=yes standard=no
```

`writer=` names the model that wrote the question set, and `floor@15=` is plain BM25 on the same pool and the same questions, run by the harness in the same invocation (for plain BM25 itself it equals the score). `hard@15=` is the same gold tier counted only on the questions of paraphrase_recall, cross_session and vocabulary_gap, the three categories where matching a question's words is not enough: 208 of v11's 652 answerable questions. On v11 it is where the line leaves room above plain BM25: 65.38, against 87.58 on the whole set.

`parsica-recall` with no arguments lists every command, and `parsica-recall <command> --help` prints its options.

## Run it on your memory system

There are three ways in, and all three end in the same scorer. [docs/adapting.md](https://github.com/Antaris-Analytics-LLC/Parsica-Recall/blob/main/docs/adapting.md) is the full guide.

**1. A results file, with no code from this repository.** For a system in any language, or a hosted service.

```bash
parsica-recall export-task --out ~/recall-task     # the queries (ids and text only), the corpus, the window
# load corpus.jsonl into your system, run every query, write one JSON line per query:
#   {"qid": "q_0001", "hits": [{"id": "3f9a1c0e7b2d4a61", "score": 12.5}, ...]}
parsica-recall score ~/recall-task/results.jsonl
```

A scored file says `verified=no`, because the harness did not run the system itself. The score is exact all the same: it follows from the file, and the file's hash is in the result.

**2. A Python adapter.** One class with five methods. The harness runs the system itself, so the run can be verified and timed.

```python
from parsica_recall.adapters import BaseMemoryAdapter

class MyAdapter(BaseMemoryAdapter):
    def setup(self, workspace, mode="file"):
        self.store = MyStore(workspace)            # a fresh, empty directory in file mode

    def ingest(self, record):
        # record = {"id": ..., "text": ..., and maybe "kind", "ts", "source", "meta"}
        self.store.add(record["id"], record["text"])

    def save(self):
        self.store.flush()

    def search(self, query, limit):
        # best first; return (id, text, score) tuples
        return [(h.id, h.text, h.score) for h in self.store.search(query, top_k=limit)]

    def teardown(self):
        self.store.close()

    def version(self):
        return {"version": "0.1", "engine_class": "hybrid", "models": ["my-embedder"], "network": False}
```

```bash
parsica-recall run --adapter custom --custom-adapter my_module.MyAdapter --verify --passes order,query
```

**3. Live mode.** For a store that already holds its records, measured as it stands, read only. See [Live mode](#live-mode).

The six adapters that ship here (`empty`, `random`, `echo`, `bm25`, `bm25stop`, `oracle`) are reference adapters: yardsticks, not memory systems. No adapter for any product ships with Recall.

## Build a benchmark from your own memories

The public set measures a system on a shared pool. The question that usually matters more is how a system does on your memories. `generate-questions` writes a question set from any store's export, in the doc2query style: it reads records and writes the questions an agent would later ask about them, with the gold records pinned by id. [docs/doc2query.md](https://github.com/Antaris-Analytics-LLC/Parsica-Recall/blob/main/docs/doc2query.md) is the guide, end to end.

```bash
pip install "parsica-recall[generate]"     # adds the anthropic SDK, needed only for a live generation run

parsica-recall generate-questions --corpus ~/exports/my-store/corpus.jsonl --out ~/recall-sets/my-store-v1 \
    --seed 7 --store-ids --estimate          # what it is likely to cost; no call is made
parsica-recall generate-questions --corpus ~/exports/my-store/corpus.jsonl --out ~/recall-sets/my-store-v1 \
    --seed 7 --store-ids --max-cost 10       # a live run needs a spending limit
```

The model can come from any of these, with your own key:

| Provider | Flags | Install |
| --- | --- | --- |
| Anthropic | none (the default) | `pip install "parsica-recall[generate]"` |
| OpenAI | `--provider openai` | `pip install "parsica-recall[openai]"` |
| Google (the Gemini API) | `--provider google` | `pip install "parsica-recall[google]"` |
| Azure (your Azure resource) | `--provider azure --base-url URL --model DEPLOYMENT` | `pip install "parsica-recall[openai]"` |
| Amazon Bedrock (Claude) | `--provider bedrock --aws-region REGION` | `pip install "parsica-recall[bedrock]"` |
| Any endpoint that speaks OpenAI's chat format, a local model included | `--provider openai --base-url URL --model NAME` | `pip install "parsica-recall[openai]"` |

[docs/doc2query.md](https://github.com/Antaris-Analytics-LLC/Parsica-Recall/blob/main/docs/doc2query.md) covers each one: keys, default models, prices, and running on a model on your own machine.

**Questions in the owner's own voice.** A memory store usually has an owner, and the questions that matter are the ones that person would send their assistant later. With `--people FILE --owner --forms --form-scheme 3 --prompts prompts/v7`, every question is written as the owner's own message, in a seeded shape (plain, casual, a request, a fragment, thinking aloud, now and then a long message) and a seeded form (open, how, when, a choice between two, two parts). `--common-answers owner` keeps a question whose answer is also found in other owners' records and scores it by record id alone. [docs/generation.md](https://github.com/Antaris-Analytics-LLC/Parsica-Recall/blob/main/docs/generation.md) section 6 has the details.

Three things to know before you run it:

- **It is the one step that uses a model.** Scoring never does. A set records which provider and model wrote it.
- **It sends some of your records to that provider.** The frozen prompt and the text of the sampled records go out, never more than half the store, under the provider's own terms (the guide says what each one's terms say; on Google, use a key from a project with billing turned on). A record with the shape of a credential or of personal data (keys, tokens, email addresses, phone numbers, street addresses, card numbers) is never sent. That screen reads shapes, not meaning: a personal fact written in plain words can be sent. A model on your own machine keeps everything on it.
- **A set built from your store restates your memories.** Keep the set, its folder and its results out of public places. `--redact` makes results you can share.

**A set you build is its own exam.** Its questions come from the model that wrote them, so two sets written by two models are two exams, even over the same records. Every result names its set by hash and its writer, and prints plain BM25 on the same set beside the score. Compare a number only with numbers from the same set. Public numbers come from the frozen public set, which nobody regenerates.

## How scoring works

**Records and ids.** The corpus is a JSONL file of records. A record's id is the first 16 hex characters of the SHA-256 of its normalized text, so the same text gets the same id in any store. Normalization is one function (`recall_common.normalize`) shared by the runner, the linter and the generator: Unicode NFKC, lowercase, strip everything that is not a letter, digit or space, collapse whitespace.

**Gold tier (the headline).** Every question lists `gold_ids`, the records that count as a correct retrieval. A question scores at k when a gold record sits in the top k of the window. Questions whose answer lives in several records list them all.

**The hard set.** `hard@k` is the gold tier at the headline k over three categories, fixed by name: paraphrase_recall and vocabulary_gap, whose questions are worded away from their records, and cross_session, which scores only when every one of a question's gold records is in the window. It prints on the result line right after `skill@k`, and the results file holds it at every k with its chance, its skill and plain BM25 on the same questions. The categories are never picked from a system's scores. A set with no question in them prints `hard@k=n/a`.

**What the id match does not see.** It credits a system only when it returns the record it was given, or that record's id. A store that rewrites, merges or summarizes its memories and cannot carry the id through is scored as if it lost the record, even when what it returned holds the answer. The two string tiers are where that shows: on v11 the same plain BM25 run scores 87.58 by id, 73.77 by phrase and 92.33 by token overlap at k = 15. The rule is deterministic. It is not neutral toward how a system stores its memories.

**Version tier.** For a question about a fact that changed, `must_rank_first` names the current record. The version tier asks whether the first gold record in the window is a current one. It counts an item only when every one of its gold records carries a `ts`, because without one nothing in the pool tells any system which record is current. The harness never invents a timestamp.

**Diagnostics.** Two string tiers stay in the output and are never the headline: exact (a returned record contains the answer as whole tokens) and family (60% token overlap with a gold record).

**Bands.** The window and the reported k come from the pool size N, so every system at the same N is judged the same way:

| Pool size N | Band | k reported | Headline k | Window |
| --- | --- | --- | --- | --- |
| under 100 | none | 1 | 1 | 5 (small pool, no standard report) |
| 100 to 999 | S | 1, 5, 10 | 5 | 10 |
| 1,000 to 9,999 | M | 1, 5, 10, 15 | 10 | 15 |
| 10,000 to 49,999 | L | 1, 5, 10, 15, 20 | 15 | 20 |
| 50,000 and up | XL | 1, 5, 10, 15, 20, 25 | 20 | 25 |

**Chance and skill.** Beside every recall figure the runner prints the chance a random retriever would score, using each question's own number of gold records (hypergeometric, 1 minus C(N-G, k) / C(N, k)), and skill = (recall - chance) / (1 - chance). A k is valid while mean chance is at or under 5%.

**Abstention.** Abstention questions have no gold. They are scored only when a system returns scores and declares a threshold: the question abstains correctly when the top score is under the threshold or the window is empty. Otherwise abstention is reported as not available and left out of every aggregate.

**Also in every results file:** per-category and per-difficulty tables, latency (p50, p95, max), calibration (AUROC of score against gold) when scores exist, how much of the window repeats an earlier hit, and every question's full window with ids, scores and ranks.

**Private sets with store ids.** A set built from a live store may keep the store's own stable ids: run and lint with `--store-ids`. The ids are then taken as given, the manifest records `id_scheme: store`, and the result is never a standard result. Public sets always use content ids.

## Verification and the manifest

Every results file carries a manifest: the harness version, its git commit and the SHA-256 of its own source files, the SHA-256 of the question file and the corpus, the adapter and its `version()`, the runtime, the band and window, and a hash of the per-question records with timing removed. `--verify` runs the whole benchmark twice in one invocation and compares those hashes. Equal means `verified=yes`. Unequal means `verified=unstable`, with the differing questions listed and the headline reported as a mean with its spread.

A result is a standard result only on a standard track, with a question set whose gates all pass, verified, with both extra passes run. The standard tracks are not built yet, so every result today prints `standard=no`, with the reasons.

**Checking a line.** `recall_common.check_result_line` reads a one-line result against spec section 6 and returns every way it falls short: a missing field, a field out of order, a band, k or window that does not follow from N, a value of the wrong form. The tests hold every result line in this repository to it: the ones in this README, in the docs and in each set's `reference.json`. They also check each `reference.json` line against its own record and its set's manifest. On every change, continuous integration runs the oracle and plain BM25 again and fails unless the lines and scores they give are the ones in that file. `parsica-recall reference --check data/v11` is the same check on your own machine. The check reads the form of a line. Whether its numbers are true is what a run shows.

### Comparing two results

```bash
parsica-recall compare before.json after.json
```

Two results are comparable only when they ran the same question set, on the same pool, under the same harness. Anything else is refused: the tool names what differs and exits 2. When the results match it prints the headline deltas, the per-question diff on the gold tier (won, lost, moved up, moved down, by question id), and a one-line summary:

```
compare recall/1.0 qset=v11@2e5b2c03 pool=file@cea80a56 N=10000 band=L k=15 a=bm25@1.0 b=bm25stop@1.0 gold@15=87.58->88.19(+0.61) skill@15=87.56->88.17 won=9 lost=5 up=65 down=50 same=523
```

A harness is pinned by its commit in a checkout, and by the hash of its source files in an installed copy, which has no commit. A result from a tree with uncommitted changes is not pinned and is refused; `--allow-unpinned` turns that into a printed note for local work and appends `unpinned=yes` to the summary line. The diff needs only ids and ranks, so redacted results compare the same way.

## Extra passes

Two cheap passes, optional in a local run and required for a standard result (spec section 7). Turn them on with `--passes order,query`. Each runs once, on a fresh adapter after the base run, so the base run's records do not change.

- **order** (file mode): the corpus is ingested a second time in a fixed shuffled order. It reports the share of answerable questions whose gold rank changed. An engine whose ranking does not depend on ingest order scores zero.
- **query** (file and live mode): every answerable question is searched in two deterministic variants. `casefold_nopunct` is the shared normalizer; `no_stopwords` is the question with a fixed list of stopwords taken out. It reports how often the gold rank agrees with the original.

On v11, plain BM25 changes none of 652 answerable questions on the order pass. On the query pass it agrees with itself on 89.11% of questions with `casefold_nopunct` and 81.44% with `no_stopwords`.

## Live mode

Live mode runs Recall against a store that already holds its records, through its real retrieval path. Nothing is ingested and nothing is written to the store.

```bash
parsica-recall run --live --adapter custom --custom-adapter my_store.MyStoreAdapter \
    --questions ~/recall-sets/my-store-v1/questions.json --verify --redact
```

- `setup(workspace, "live")` opens the store read only, and `ingest` is never called.
- `list_ids()` is the pool. N, the band, the window and the chance line all come from it, and the runner refuses a question set whose gold ids are not all in it. Without `list_ids()` the run still prints recall, labeled pool size unknown, and is never a standard result.
- The sorted id list is hashed at the start and the end of every run. If the hashes differ, records were added or removed during the run, and the result is marked `pool=changed` and `verified=no`. Run on a quiet store or a snapshot.
- Gold drift is reported, not punished: a gold record whose returned text no longer matches its `gold_hashes` entry still scores by id, and the run reports `drifted_gold_count`.
- The version tier reads the store's own timestamps through the optional `record_ts(ids)`. The same timestamps give the age breakdown: the gold hit rate by the age of each gold record.
- Results go to `recall_live_<adapter>.json` next to the question file, and the runner refuses to write live results anywhere under the folder the harness sits in, because they hold store content. `--redact` replaces every returned record text with its hash and drops the question, answer and alternate fields. Share only redacted results.
- A live result says `track=live`. It is compared with a track result only on skill, with N stated.

[docs/live_http_adapter.md](https://github.com/Antaris-Analytics-LLC/Parsica-Recall/blob/main/docs/live_http_adapter.md) is a complete read-only adapter for a store behind HTTP.

## The question set: v11

v11 is the first set written by the generation protocol (spec section 9) on the public pool: `generate-questions` over pool v1's 10,000 records, a model writing the questions, the lint deciding what freezes, no item edited by hand. Its frozen items were split by seed into two halves of 727 questions each. The public half is in `data/v11/`. The sealed half is not published.

`data/v11/` holds:

| File | What it is |
| --- | --- |
| `corpus.jsonl` | A byte copy of pool v1's 10,000 records, the pool the set was linted against |
| `questions.json` | 727 questions (652 answerable, 75 abstention) with `gold_ids`, `must_rank_first` and `gold_hashes` |
| `manifest.json` | File hashes, counts, the model's token counts and cost, the sampler and generation record, the lint result, the status, and the SHA-256 of the sealed half's `questions.json` |
| `lint_report.json` | The full lint report, with the word-overlap measurement for the set, each category and each question |
| `reference.json` | The oracle and BM25 result lines, each with its scores at every k, on the hard set and per category |
| `generation/prompts/` | The prompt files as sent, one per category |

How it was built, on October 22, 2026: targets of 150 per category, `claude-opus-5-5` as the writer, 2,431 calls, $38.02 by the call log. The lint found 0 items with an error, and the oracle scores 100.

Questions per category in the public half. The sealed half holds the other half of each, give or take one item:

| Category | Questions | Note |
| --- | --- | --- |
| direct_recall_user | 75 | |
| direct_recall_agent | 75 | |
| entity_attribution | 75 | |
| temporal_awareness | 60 | |
| paraphrase_recall | 75 | |
| cross_session | 58 | |
| long_horizon | 75 | |
| vocabulary_gap | 75 | |
| knowledge_update | 11 | under 25, not reported alone |
| correction_handling | 7 | under 25, not reported alone |
| implicit_preference | 51 | |
| abstention | 75 | |
| recency_preference | 15 | under 25, not reported alone |
| all | 727 | 232 with every gold record in the first 1,000 records |

**Status: interim.** One gate fails, `GATE_CATEGORY_MINIMUMS`, on the three thin categories. They count in every total and are not reported alone. A larger pool with more planted changes is what fills them.

**A known soft spot.** The pool file is ingested in file order, and its first 1,000 records come first. 232 of the 727 questions have all their gold there, so a system that favors what it ingested first has a small edge until track mode shuffles the order. The order pass shows whether a system depends on ingest order.

### Calibration on v11

Two reference adapters on the public half (N = 10,000, band L, window 20, headline k = 15), each run twice with identical records. They are calibration, not a leaderboard: they show where the floor and the ceiling sit.

| Adapter | gold@1 | gold@5 | gold@10 | gold@15 | skill@15 | hard@15 | MRR@20 | version |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bm25 | 59.66 | 82.36 | 85.89 | 87.58 | 87.56 | 65.38 | 0.690 | 48.48 |
| oracle | 91.10 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 0.956 | 100.0 |

Chance at k = 15 is 0.14%. The oracle is 100 from k = 5 on, the check that the set and the scorer agree; its gold@1 is under 100 because an item with more than one gold record cannot be complete at k = 1. Plain BM25 at 87.58 gold@15 is the floor a system has to clear to be interesting on this set. Both lines are in `data/v11/reference.json`, and `parsica-recall reference --check data/v11` runs the two adapters again and compares what they give with that file.

**How much room the floor leaves.** Plain BM25 scores 97 to 100 at k = 15 in seven of the twelve answerable categories. Of the 81 questions it misses there, 72 are in vocabulary_gap (46.7), paraphrase_recall (76.0) and cross_session (75.9). Those three are the hard set: plain BM25 scores 65.38 on their 208 questions and 97.97 on the other 444. At k = 1 there is more room: 59.66 against a ceiling of 91.10. At the headline k most of this set cannot tell a strong system from plain BM25, so read `hard@15`, the per-category table and gold@1 beside the headline.

**Why the floor is that high.** Most of v11's questions repeat the words of the records that answer them. The lint measures it: for each answerable question, the share of its distinct words, stopwords left out, that also appear in its gold records. On v11 the mean share is 52%, and 340 of the 652 answerable questions have more than half of their words in their gold. By category, beside plain BM25:

| Category | Questions | Mean share of a question's words found in its gold | Questions over half | BM25 gold@15 |
| --- | --- | --- | --- | --- |
| correction_handling | 7 | 78.3% | 6 | 100.0 |
| knowledge_update | 11 | 73.8% | 11 | 100.0 |
| temporal_awareness | 60 | 71.3% | 52 | 100.0 |
| cross_session | 58 | 71.2% | 50 | 75.86 |
| entity_attribution | 75 | 66.3% | 59 | 100.0 |
| long_horizon | 75 | 58.5% | 45 | 97.33 |
| direct_recall_agent | 75 | 58.2% | 53 | 94.67 |
| direct_recall_user | 75 | 55.4% | 41 | 98.67 |
| implicit_preference | 51 | 44.4% | 16 | 100.0 |
| recency_preference | 15 | 41.9% | 4 | 86.67 |
| paraphrase_recall | 75 | 27.2% | 2 | 76.0 |
| vocabulary_gap | 75 | 18.0% | 1 | 46.67 |

Where a question repeats its record's words, keyword search finds the record, and the set has little left to tell a system that matches meaning from one that matches words. cross_session is the exception: its questions share as many words as any, and it stays hard because every one of its gold records has to be in the window. The numbers are in `data/v11/lint_report.json` under `overlap`. They are measured and nothing is gated on them: v11 is frozen, and no question is dropped or reworded. A limit on overlap, and prompts that word a question the way its owner would instead of the way the record did, belong to `v12`, the next question set.

### The sealed half

A sealed half exists: 727 questions over the same pool, split from the same build by seed. It is never published. The public manifest commits to it by hash, so when it is used, anyone holding the public half can check that it is the half that was committed to:

```
sha256 of the sealed questions.json: df4a9b7c596eeb5569355546e7e29681e458dc3cafddea95608d420cc11096b4
```

No sealed scoring is offered yet.

## The public pool

Pool v1 (`data/pool-v1/`) is a synthetic agent-memory store under MIT: 10,000 records. Eight invented people each live 6 to 18 months of sessions with their own AI agent, and the pool is the records an agent-memory store would keep from those sessions. Every person in it is invented. The design is in [docs/pool.md](https://github.com/Antaris-Analytics-LLC/Parsica-Recall/blob/main/docs/pool.md), the persona files are in [scenarios/](https://github.com/Antaris-Analytics-LLC/Parsica-Recall/tree/main/scenarios), and the frozen prompts are in [prompts/pool/](https://github.com/Antaris-Analytics-LLC/Parsica-Recall/tree/main/prompts/pool).

Every record has `id` (its content id), `text`, `kind` (`user`, `agent` or `entry`), `ts` and `source` (a session id). The first 1,000 records, the core, carry planted material for every category: version chains, corrections, preference changes, threads across sessions and long-horizon facts.

The pool was written by `claude-sonnet-5-5` in 1,090 calls, and every record was screened: credential and personal-data shapes, records too short to be gold, duplicates and near copies. A failing record was dropped, never edited. `data/pool-v1/generation/` holds the plan, where each record came from, every dropped record with its reason, and the prompt and persona files used. The two raw call logs of the build (the model's replies before screening) are not published; the pool's manifest keeps their SHA-256.

`parsica-recall generate-pool` writes a pool of your own from persona files, and `parsica-recall show-pool` prints one for reading.

## Lint and gates

```bash
parsica-recall lint --output lint_report.json
```

The linter judges each answer key against the whole pool, not just its own question. Error rules include: gold records present and unchanged, no record outside the gold set contains the answer, the answer is not in the question, no key starts or ends on a function word, no alternate matches more than 1% of the pool, gold records of at least 6 tokens, multi-record categories with at least two gold records, and no credential or personal-data shapes anywhere in the records or questions. A lint report says where such a shape sits and what kind it is, and never repeats the text.

Every release gate is code with a pass or a fail. Whether a question set may back a standard result comes from its gates and its manifest.

The report also carries one measurement that no rule and no gate reads: `overlap`, how much of each question's wording is already in its gold records. [The question set: v11](#the-question-set-v11) has the table.

Two commands keep a frozen set's reports in step with the harness without touching its questions: `parsica-recall relint` writes a set's lint report and gate results again under the current lint, and `parsica-recall reference` runs the oracle and plain BM25 on it again and rewrites `reference.json` (with `--check` it compares and writes nothing).

## What is not in this release

- **Standard tracks** (1k, 10k, 30k, 50k). The pool's first 10,000 records are here; a larger pool and the runner's track mode come later. Until then every result prints `standard=no`.
- **Sealed scoring.** The sealed half exists and is committed to by hash. Nobody is scoring against it yet.
- **A limit on word overlap.** The lint measures how much of a question's wording is in its gold records and gates nothing on it. A gate, and questions written under it, come with `v12`, the next question set.
- **Fullstack mode**, where an answer model reads the window. It is on the roadmap, and spec section 11 fixes its rules. When it is built it will also record what the answer model spends: its input and output tokens.
- **Token efficiency.** The size of what a system returns for each question, counted in tokens with no model, so it stays deterministic. It is on the beta roadmap. Whether it is scored or only reported, and which tokenizer counts, are not decided.
- **Other providers for the pool generator.** The question builder runs on Anthropic, OpenAI, Google or an endpoint of your own; `generate-pool` runs on Anthropic only.

## Files

- `parsica_recall/`: the harness. `run_benchmark.py` (the runner), `results_file.py` (the no-code path), `compare_results.py`, `adapters.py` (the adapter contract), `reference_adapters.py`, `recall_common.py` (the normalizer, record ids, bands, the chance model and the result-line check, shared by everything), `lint_validator.py`, `relint_set.py` (the lint and the reference runs again on a frozen set), `generate_questions.py`, `generate_pool.py`, `export_planted_pairs.py`, `show_questions.py`, `show_pool.py`, and `cli.py` (the `parsica-recall` command)
- `parsica_recall_lint_spec.json`: the lint's rules and gates
- `data/v11/`: the current question set, public half
- `data/pool-v1/`: the public pool and its generation record
- `prompts/`: the question builder's frozen prompts, one per category; `prompts/v7/`: the same, written for the owner's own voice (`--people --owner --forms`); `prompts/pool/`: the pool generator's
- `scenarios/`: the pool's persona files
- `docs/spec.md`: the Recall 1.0 specification
- `docs/adapting.md`: running Recall on any memory system
- `docs/doc2query.md`: building a question set from your own store
- `docs/generation.md` and `docs/pool.md`: the design of the two generators
- `docs/live_http_adapter.md`: a read-only HTTP adapter for live mode
- `tests/`: `python -m unittest discover -s tests`
- `tools/check_dist.py` and `tools/dist_files.txt`: the check a built package has to pass before it is uploaded, against a list of every file it may hold

## Thanks

- [adamdotenv](https://x.com/adamdotenv), for the feedback on v11 that 1.0.0b5 answers: `hard@k` on the result line, the check of every committed result line, the word overlap measurement, and the reason for interim written beside the word.

## License and contact

MIT. Copyright (c) 2026 Antaris Analytics LLC. See [LICENSE](https://github.com/Antaris-Analytics-LLC/Parsica-Recall/blob/main/LICENSE).

Questions and reports: Info@Parsica.ai, or an issue on this repository.
