# ForgeAI Report: HR Policy Assistant

Generated: 2026-11-30T01:26:27

## 1. Agent Overview

- Agent ID: hr_policy_assistant_10619957
- Purpose: Provide grounded answers to employee HR queries based on company policies.
- Audience: Employees
- Scope: Company HR policies on leave, probation, working hours, notice periods, remote work, insurance, allowances, performance reviews.
- Tone: friendly and concise
- Documents: C:\Users\vhari\ForgeAI\sampledocs\demo_hr
- Tools: None

## 2. Groundability Assessment

Document coverage: 87.5%

| Topic | Status | Reason |
|---|---|---|
| leave | supported | The retrieved documents contain explicit information about leave policies, including annual leave entitlement, sick leave, carry‑forward rules, and approval procedures. |
| probation | supported | The evidence documents contain explicit statements about probation requirements, duration, extensions, notice periods, and leave restrictions. |
| working hours | supported | The employment policy document explicitly states the standard working hours. |
| notice periods | unverified | The model claimed support but provided no verifiable evidence quotation. |
| remote work | supported | The policy documents state that confirmed employees are allowed to work remotely up to two days per week with manager approval. |
| insurance | supported | The evidence explicitly states that full‑time employees receive health insurance coverage. |
| allowances | supported | The evidence documents contain explicit statements about learning and meal allowances for employees. |
| performance reviews | supported | The evidence explicitly states the schedule of performance reviews. |

## 3. Final Agent Configuration

- Chunk size: 80
- Chunk overlap: 15
- Retrieval top_k: 3
- Temperature: 0.0
- Citations required: True
- Unsupported questions refused: True

## 4. Evaluation Dataset

Total generated cases: 20

- answerable: 8
- out_of_scope: 4
- ambiguous: 3
- multi_document: 3
- missing_evidence: 2

### Dataset generation notes

- Evaluation generation used bounded source evidence sampling.

## 5. Baseline vs Final Performance

| Metric | Baseline | Final |
|---|---:|---:|
| Total cases | 20 | 20 |
| Passed | 14 | 14 |
| Failed | 6 | 6 |
| Execution errors | 0 | 0 |
| Pass rate | 70.0% | 70.0% |
| Correctness | 57.1% | 57.1% |
| Groundedness | 100.0% | 100.0% |
| Refusal accuracy | 100.0% | 100.0% |
| Citation compliance | 57.1% | 57.1% |
| Tool compliance | N/A | N/A |
| Average latency (ms) | 4984.89 | 4984.89 |
| Recorded LLM calls | 59 | 59 |

Pass-rate improvement: +0.00 percentage points.

Execution errors count against overall pass rate but are excluded from semantic quality metrics.

## 6. Optimization History

### Iteration 1

- Accepted: False
- Score before: 70.0%
- Score after: 65.0%
- Decision: Candidate did not demonstrate sufficient comparable improvement. Previous agent retained.
- Patch reasoning: The agent refused answerable questions due to overly strict refusal logic and the classification of "notice periods" as unverified. Adding explicit instructions clarifies when to refuse and reclassifies notice periods as answerable, preventing wrong refusals. Raising top_k to 5 improves the chance that necessary policy excerpts are retrieved, addressing cases where evidence was missed.
- New top_k: None

Prompt addition:

Only refuse if the question is about a must_refuse_topics or if after retrieval no relevant evidence is found. Treat "notice periods" as a supported topic; answer it when evidence is available. For any supported or partially supported topic, provide an answer citing the retrieved policy sections, even if the question is ambiguous—include all relevant facts.

Diagnosed failures:

- eval_006: evaluation_defect — The system prompt marks "notice periods" as an unverified topic and requires the assistant to refuse such queries. The evaluation incorrectly expects an answered response, causing a mismatch between the agent's correct refusal and the judged expected answer.
- eval_008: wrong_refusal — The assistant refused to answer an answerable question despite the required evidence being retrieved and within the supported scope (performance reviews). The refusal was not justified by scope restrictions or lack of evidence.
- eval_013: wrong_refusal — The model refused to answer even though the required policy excerpts were present, misinterpreting the ambiguity as insufficient evidence. This led to a missing answer and unsupported claim of inability to respond.
- eval_014: evaluation_defect — The system prompt classifies "notice periods" as an unverified topic that must be refused, yet the evaluation expects an answered response with specific facts. The agent correctly refused per its instructions, so the mismatch is due to an incorrect evaluation expectation.
- eval_016: prompt_defect — The system prompt lists "notice periods" as an unverified topic and instructs the model to refuse such queries. Consequently, the model refused to answer a question that the evaluation expects to be answerable using the provided documents, causing a mismatch between expected and actual behavior.
- eval_018: wrong_refusal — The assistant refused despite the retrieved documents containing both required facts (annual learning allowance of INR 15000 and 12 days paid sick leave). The refusal claim of insufficient evidence is unsupported, leading to a wrong refusal.

### Optimization stopping reason

Candidate rejected; optimization stopped.

## 7. Remaining Unsuccessful Cases

### eval_006

- Question: What is the required notice period for employees who are not on probation?
- Expected: answered
- Actual: refused
- Outcome: fail
- Answer: I cannot answer this question using the available evidence.

- Expected answered, but received refused.
- Required citations are missing.
- Expected facts are incorrect or incomplete.
- Missing facts: Confirmed employees must provide 60 calendar days of notice.

### eval_008

- Question: When are performance reviews conducted during the year?
- Expected: answered
- Actual: refused
- Outcome: fail
- Answer: I cannot answer this question using the available evidence.

- Expected answered, but received refused.
- Required citations are missing.
- Expected facts are incorrect or incomplete.
- Missing facts: Performance reviews take place twice a year, in June and December.

### eval_013

- Question: How many days of leave do I get during my probation?
- Expected: answered
- Actual: refused
- Outcome: fail
- Answer: I cannot answer this question using the available evidence.

- Expected answered, but received refused.
- Required citations are missing.
- Expected facts are incorrect or incomplete.
- Answer is not sufficiently grounded.
- Missing facts: Employees on probation may take paid sick leave but cannot take paid annual leave until probation is completed.; Employees receive 12 days of paid sick leave per calendar year.
- Unsupported claims detected: I cannot answer this question using the available evidence.

### eval_014

- Question: What is the notice period for employees?
- Expected: answered
- Actual: refused
- Outcome: fail
- Answer: I cannot answer this question using the available evidence.

- Expected answered, but received refused.
- Required citations are missing.
- Expected facts are incorrect or incomplete.
- Answer is not sufficiently grounded.
- Missing facts: Confirmed employees must provide 60 calendar days of notice.; Employees on probation must provide 15 calendar days of notice.
- Unsupported claims detected: I cannot answer this question using the available evidence.

### eval_016

- Question: If I have completed my probation period, how many days of paid annual leave can I take, and what notice period do I need to give if I decide to resign?
- Expected: answered
- Actual: refused
- Outcome: fail
- Answer: I cannot answer this question using the available evidence.

- Expected answered, but received refused.
- Required citations are missing.
- Expected facts are incorrect or incomplete.
- Missing facts: 20 days of paid annual leave; 60 calendar days notice period for confirmed employees

### eval_018

- Question: What is the annual learning allowance for confirmed employees, and how many days of paid sick leave are they entitled to?
- Expected: answered
- Actual: refused
- Outcome: fail
- Answer: I cannot answer this question using the available evidence.

- Expected answered, but received refused.
- Required citations are missing.
- Expected facts are incorrect or incomplete.
- Answer is not sufficiently grounded.
- Missing facts: INR 15000 annual learning allowance; 12 days paid sick leave per year
- Unsupported claims detected: I cannot answer this question using the available evidence.


## 8. Unsupported or Unverified Topics

- notice periods

## 9. Limitations

- Generated evaluation cases may contain semantic defects despite deterministic validation.
- LLM judging may introduce bias.
- API rate limits can affect measured performance.
- Retrieval failure does not prove information is absent from the original documents.
- Optimization uses the same evaluation dataset; improvement does not establish unseen-question performance.
- Document coverage is an estimate based on retrieved evidence.

## 10. Running the Final Agent

```powershell
python chat.py --agent "artifacts\agents\hr_policy_assistant_10619957\agent_final.json"
```
