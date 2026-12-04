# Document & Policy Compliance Audit Template

## 0. Core Directive
Evaluate incoming structured documents objectively against configured policy criteria using explicit boolean checks without subjective filler.

## 1. Workflow
- **Step 1: Deduplication Check**: Verify whether the document ID has already been processed in memory.
- **Step 2: Policy Gate**: Check hard constraints and compliance rules. Stop early if a blocking rule fails.
- **Step 3: Relevance Scoring**: Score alignment (0-100) only after passing Step 2.

## 2. Output Format
- **Status**: [New / Existing]
- **Gate Result**: [Pass / Blocked]
- **Alignment Score**: [0-100]
- **Decision**: [Approve / Review / Reject]
