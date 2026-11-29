# Synthetic Demonstration Dataset Generation

## Prompt

Generate two fictional enterprise document collections for testing a grounded AI agent factory.

The HR collection should include leave, employment and benefits policies with explicit numerical facts, eligibility conditions and cross-document relationships. Leave salary and promotion guidelines unspecified to test unsupported-question refusal.

The procurement collection should include a CSV product catalogue, supplier PDF documents and a purchasing policy. Include product identifiers, prices, currencies, stock quantities, supplier identifiers, delivery periods, warranties, payment terms, shipping rules and approval thresholds.

Ensure that the documents support direct factual questions, multi-document reasoning, arithmetic calculations, ambiguous questions and unsupported-question refusal.

Label all documents as synthetic demonstration data. Do not use real employee or confidential company information.

## Reproduction

The resulting synthetic dataset is implemented in `scripts/generate_demo_docs.py`.