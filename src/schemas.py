from typing import Any
from typing import Literal

from pydantic import BaseModel, Field, ConfigDict, model_validator


ToolName = Literal[
    "calculator",
    "csv_lookup",
    "weather",
    "current_date"
]


class AgentPreview(BaseModel):

    name: str = Field(min_length=1)
    purpose: str = Field(min_length=1)
    tools: list[ToolName]


class RetrievalConfig(BaseModel):

    model_config = ConfigDict(extra="forbid")

    chunk_size: int = Field(default=80, ge=20, le=500)

    overlap: int = Field(default=15, ge=0)

    top_k: int = Field(default=3, ge=1, le=10)

    @model_validator(mode="after")
    def validate_overlap(self):

        if self.overlap >= self.chunk_size:
            raise ValueError(
                "Overlap must be smaller than chunk size."
            )

        return self


class KnowledgeBaseConfig(BaseModel):

    model_config = ConfigDict(extra="forbid")

    document_dir: str = Field(min_length=1)

    collection_name: str = Field(
        min_length=3,
        max_length=63,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]*[a-zA-Z0-9]$"
    )


class GenerationConfig(BaseModel):

    model_config = ConfigDict(extra="forbid")

    temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0
    )

    max_tokens: int = Field(
        default=2048,
        ge=128,
        le=4096
    )


class OutputContract(BaseModel):

    model_config = ConfigDict(extra="forbid")

    require_citations: bool = True

    refuse_unsupported: bool = True

    refusal_message: str = Field(
        default=(
            "I cannot answer this question "
            "using the available evidence."
        ),
        min_length=1
    )


class AgentDefinition(BaseModel):

    model_config = ConfigDict(extra="forbid")

    agent_id: str = Field(
        min_length=3,
        max_length=63,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]*[a-zA-Z0-9]$"
    )

    name: str = Field(min_length=1)

    purpose: str = Field(min_length=1)

    system_prompt: str = Field(min_length=1)

    knowledge_base: KnowledgeBaseConfig

    retrieval: RetrievalConfig = Field(
        default_factory=RetrievalConfig
    )

    tools: list[ToolName] = Field(
        default_factory=list
    )

    output_contract: OutputContract = Field(
        default_factory=OutputContract
    )

    generation: GenerationConfig = Field(
        default_factory=GenerationConfig
    )


class EvidenceDecision(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    status: Literal[
        "answerable",
        "needs_tools",
        "unsupported"
    ]

    reason: str = Field(min_length=1)



class GroundednessDecision(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    grounded: bool

    unsupported_claims: list[str] = Field(
        default_factory=list
    )

    reason: str = Field(min_length=1)


class AgentRunResult(BaseModel):

    agent_id: str

    question: str

    answer: str

    status: Literal[
        "answered",
        "refused",
        "error"
    ]

    failure_stage: Literal[
        "retrieval",
        "evidence_check",
        "prompt_builder",
        "generation",
        "citation_validation",
        "groundedness_check"
    ] | None = None

    reason: str | None = None

    evidence_decision: EvidenceDecision | None = None

    groundedness_decision: GroundednessDecision | None = None

    retrieved_chunks: list[dict[str, Any]] = Field(
        default_factory=list
    )

    citations: list[dict[str, Any]] = Field(
        default_factory=list
    )

    tool_history: list[dict[str, Any]] = Field(
        default_factory=list
    )

    raw_answer: str | None = None

    llm_calls: int = 0

    latency_ms: float = 0.0

class ClarifyingQuestion(BaseModel):

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)

    reason: str = Field(min_length=1)

class IntakeDecision(BaseModel):

    model_config = ConfigDict(extra="forbid")

    questions: list[ClarifyingQuestion] = Field(
        default_factory=list,
        max_length=5
    )


class AgentRequirements(BaseModel):

    model_config = ConfigDict(extra="forbid")

    brief: str = Field(min_length=1)

    name: str = Field(min_length=1)

    purpose: str = Field(min_length=1)

    scope: str = Field(min_length=1)

    audience: str = Field(min_length=1)

    tone: str = Field(min_length=1)

    document_dir: str = Field(min_length=1)

    must_answer_topics: list[str] = Field(
        min_length=1
    )

    must_refuse_topics: list[str] = Field(
        default_factory=list
    )

    required_capabilities: list[str] = Field(
        default_factory=list
    )

    constraints: list[str] = Field(
        default_factory=list
    )

    assumptions: list[str] = Field(
        default_factory=list
    )

#for groundability while agent(RAG) creation

class GroundabilityAssessment(BaseModel):

    model_config = ConfigDict(extra="forbid")

    topic: str = Field(min_length=1)

    status: Literal[
        "supported",
        "partially_supported",
        "unverified"
    ]

    reason: str = Field(min_length=1)

    evidence: list[str] = Field(
        default_factory=list
    )


class GroundabilityReport(BaseModel):

    model_config = ConfigDict(extra="forbid")

    assessments: list[GroundabilityAssessment]

    supported_topics: list[str]

    partially_supported_topics: list[str]

    unverified_topics: list[str]

    coverage_score: float = Field(
        ge=0.0,
        le=1.0
    )

    ready_for_generation: bool

#generator schema

class AgentDesign(BaseModel):

    model_config = ConfigDict(extra="forbid")

    system_prompt: str = Field(min_length=1)

    retrieval: RetrievalConfig

    tools: list[ToolName] = Field(
        default_factory=list
    )

    design_reason: str = Field(min_length=1)

# ==========================================
# PHASE 5 - EVALUATION SCHEMAS
# ==========================================


EvalCategory = Literal[
    "answerable",
    "out_of_scope",
    "ambiguous",
    "multi_document",
    "missing_evidence",
    "tool_dependent"
]


ExpectedStatus = Literal[
    "answered",
    "refused"
]

class ExpectedEvidence(BaseModel):

    model_config = ConfigDict(extra="forbid")

    source: str = Field(min_length=1)

    quote: str = Field(min_length=1)

    page: int | None = Field(
        default=None,
        ge=1
    )

    row: int | None = Field(
        default=None,
        ge=1
    )


class EvalCase(BaseModel):

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)

    category: EvalCategory

    question: str = Field(min_length=1)

    expected_status: ExpectedStatus

    expected_facts: list[str] = Field(
        default_factory=list
    )

    expected_evidence: list[ExpectedEvidence] = Field(
        default_factory=list
    )

    required_tools: list[ToolName] = Field(
        default_factory=list
    )

    reason: str = Field(min_length=1)

class EvalSet(BaseModel):

    model_config = ConfigDict(extra="forbid")

    agent_id: str = Field(min_length=1)

    cases: list[EvalCase] = Field(
        min_length=20
    )

    generation_notes: list[str] = Field(
        default_factory=list
    )


class SemanticJudgment(BaseModel):

    model_config = ConfigDict(extra="forbid")

    correct: bool | None

    grounded: bool | None

    refusal_correct: bool | None

    missing_facts: list[str] = Field(
        default_factory=list
    )

    unsupported_claims: list[str] = Field(
        default_factory=list
    )

    reason: str = Field(min_length=1)


class JudgeResult(BaseModel):

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)

    category: EvalCategory

    question: str

    expected_status: ExpectedStatus

    actual_status: Literal[
        "answered",
        "refused",
        "error"
    ]

    actual_answer: str

    status_correct: bool

    citations_valid: bool | None = None

    source_coverage: bool | None = None

    tools_correct: bool | None = None

    semantic_judgment: SemanticJudgment | None = None

    outcome: Literal[
        "pass",
        "fail",
        "error"
    ]

    failure_reasons: list[str] = Field(
        default_factory=list
    )

    error_stage: str | None = None

    latency_ms: float = Field(
        default=0.0,
        ge=0
    )

    llm_calls: int = Field(
        default=0,
        ge=0
    )


class Scorecard(BaseModel):

    model_config = ConfigDict(extra="forbid")

    agent_id: str

    iteration: int = Field(
        default=0,
        ge=0,
        le=3
    )

    total_cases: int = Field(ge=0)

    passed_cases: int = Field(ge=0)

    failed_cases: int = Field(ge=0)

    error_cases: int = Field(ge=0)

    pass_rate: float = Field(
        ge=0.0,
        le=1.0
    )

    correctness_rate: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0
    )

    groundedness_rate: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0
    )

    refusal_accuracy: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0
    )

    citation_compliance: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0
    )

    tool_compliance: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0
    )

    average_latency_ms: float = Field(
        default=0.0,
        ge=0
    )

    total_llm_calls: int = Field(
        default=0,
        ge=0
    )

    results: list[JudgeResult] = Field(
        default_factory=list
    )
# PHASE 6 - CRITIC AND OPTIMIZER
FailureType = Literal[
    "retrieval_miss",
    "prompt_defect",
    "hallucination",
    "wrong_refusal",
    "execution_error",
    "evaluation_defect"
]


class FailureAnalysis(BaseModel):

    model_config = ConfigDict(extra="forbid")

    case_id: str

    failure_type: FailureType

    reason: str

    suggested_fix: str


class OptimizationPatch(BaseModel):

    model_config = ConfigDict(extra="forbid")

    prompt_addition: str | None = None

    top_k: int | None = Field(
        default=None,
        ge=1,
        le=10
    )

    reason: str


class IterationLog(BaseModel):

    model_config = ConfigDict(extra="forbid")

    iteration: int = Field(ge=1, le=3)

    failures: list[FailureAnalysis]

    patch: OptimizationPatch

    score_before: float

    score_after: float

    accepted: bool

    reason: str
