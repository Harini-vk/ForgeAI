
from src.schemas import ExpectedEvidence

from src.evaluation.eval_validator import (
    verify_evidence,
    is_duplicate_question
)


source_evidence = [
    {
        "source": "policy.txt",
        "text": (
            "Employees receive 20 days of annual leave. "
            "The probation period is six months."
        ),
        "page": None,
        "row": None
    }
]


# Test 1: Genuine evidence

assert verify_evidence(
    ExpectedEvidence(
        source="policy.txt",
        quote="20 days of annual leave"
    ),
    source_evidence
)

print("PASS: Genuine evidence accepted.")


# Test 2: Fabricated evidence

assert not verify_evidence(
    ExpectedEvidence(
        source="policy.txt",
        quote="30 days of annual leave"
    ),
    source_evidence
)

print("PASS: Fabricated evidence rejected.")


# Test 3: Incorrect source

assert not verify_evidence(
    ExpectedEvidence(
        source="salary.txt",
        quote="20 days of annual leave"
    ),
    source_evidence
)

print("PASS: Incorrect source rejected.")


# Test 4: Duplicate question

assert is_duplicate_question(
    "How many leave days do I get?",
    ["HOW MANY LEAVE DAYS DO I GET?"]
)

print("PASS: Duplicate question rejected.")


# Test 5: Different question

assert not is_duplicate_question(
    "What is the probation period?",
    ["How many leave days do I get?"]
)

print("PASS: Different question accepted.")


print("\nALL VALIDATOR TESTS PASSED")
