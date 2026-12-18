---
candidate_name: "Uday Tiwari"
github_repo: "https://github.com/uday-tiwari21/FIPL-Winter-Assessment.git"
llm_models: ["none"]
embedding_model: "none"
retrieval: "BM25 + TF-IDF cosine similarity + token coverage + exact identifier matching"
storage: ["JSON files", "Local generated knowledge index"]
extensions_built: []
avg_cost_usd_per_ticket: 0.0
p95_latency_seconds: 0.005235
---

# Report

## 1. Summary

Evidence-First ERP Support Ticket Assistant built using Python. It automates ticket analysis by checking solvability, identifying unclear descriptions, classifying ERP modules, and detecting when developer intervention is required.The system uses deterministic rules and hybrid retrieval. It does not require an LLM, API key, or external service.

## 2. Architecture

The system runs locally using Python. It does not use an LLM or require an API key.

The main pipeline looks like this:

```mermaid

flowchart TD
    A["Incoming Ticket (JSONL)"] --> B["Input Parsing and Safe Fallback"]
    B --> C["Ticket Text Construction"]

    C --> D["Scope and Solvability Check"]
    C --> E["Hybrid Knowledge Retrieval"]

    E --> E1["BM25 Keyword Relevance"]
    E --> E2["TF-IDF Cosine Similarity"]
    E --> E3["Token Coverage"]
    E --> E4["Exact Identifier Boost"]

    D --> F["Clarity, Module and Technical Routing"]
    E1 --> F
    E2 --> F
    E3 --> F
    E4 --> F

    F --> G["Evidence Sufficiency Check"]

    G -->|Sufficient| H["Grounded Response"]
    G -->|Insufficient| I["Manual Review / Abstain"]

    H --> J["Citations, Confidence and Telemetry"]
    I --> J

    J --> K["Prediction JSONL Output"]
    K --> L["Role-Based Viewer Projection"]
    
```
### T-20003 — Ticket Walkthrough

| Pipeline Stage | Processing Result |
|---|---|
| **1. Input** | Receives ticket `T-20003`. |
| **2. Solvability (R1)** | Classified as solvable (`true`). |
| **3. Clarity (R2)** | Classified as clear (`true`). |
| **4. Module Classification (R6)** | Assigned to the `Sales` module. |
| **5. Knowledge Retrieval (R3)** | Retrieves historical ticket `T-10043` as supporting evidence. |
| **6. Technical Routing (R4)** | Developer intervention required (`true`). |
| **7. Confidence & Uncertainty (R7)** | Uses retrieved evidence and decision signals to assess confidence and uncertainty. |
| **8. Privacy & Access Control (R5)** | Filters the output by user role; only the assigned developer can access the technical solution. |
| **9. Final Output** | Returns ticket classifications, the routing decision, and supporting source references. |

I chose this multi-stage architecture over a simpler flow to ensure every ticket is properly validated, classified, supported by evidence, routed correctly, and handled securely before a response is generated.

## 3. How it decides

\- **R1 – Solvability:** The model checks ticket keywords, issue context, and ERP support scope to determine whether the request is something the system can handle.

\- **R2 – Clarity:** It examines the ticket description for missing details, incomplete information, and ambiguity to decide whether clarification is needed.

\- **R4 – Technical Routing:** It combines technical indicators with similarity scores from historical developer-resolved tickets to determine whether developer intervention is required.

\- **R5 – Privacy:** privacy is not decided by the model. Application code checks the user's role and assignment before displaying sensitive technical solutions, allowing access only to the assigned developer.

## 4. Finding the right sources

- `data/tickets/past_tickets.json` — Contains 60 historical tickets used for retrieval.
- `data/modules/*.txt` — Contains support notes for five ERP modules.
- `practice_tickets.json` — Contains 20 labelled examples used only for evaluation. The retrieval system does not load this file.

## 5. Techniques and why

| Technique | Purpose / Why It Is Used |
|---|---|
| **Rule-Based Classification** | Evaluates ticket solvability, clarity, and ERP support scope using predefined decision rules. |
| **BM25 Retrieval** | Finds relevant historical tickets based on keyword relevance. |
| **TF-IDF with Cosine Similarity** | Measures textual similarity between incoming tickets and existing knowledge. |
| **Token Coverage** | Checks how many important terms from a ticket match a retrieved source. |
| **Exact Identifier Matching** | Prioritizes exact matches for error codes, transaction IDs, and other technical identifiers. |
| **Hybrid Evidence Ranking** | Combines retrieval signals to improve the relevance of supporting sources. |
| **Confidence Thresholds & Abstention** | Reduces unsupported recommendations by flagging low-evidence cases for manual review. |
| **Role-Based Access Control** | Enforces privacy in application code by restricting technical solutions to the assigned developer. |
| **Latency & Cost Tracking** | Monitors processing time and estimated cost per ticket. |

## 6. Results

| Metric | Value on practice_tickets |
|---|---|
| solvability_accuracy | 1.0 |
| clarity_f1 | 1.0000 |
| technical_routing_f1 | 1.0 |
| citation_hit_rate | 1.0 |
| avg_cost_usd_per_ticket | 0.0 |

- T-20001: Correct source T-10029 was retrieved, but four additional citations introduced noise. Improvement: stricter relevance filtering.
- T-20002: Correct source T-10038 was retrieved alongside four extra citations. Improvement: improve source ranking and limit citations.
- T-20004: Correct source T-10053 was retrieved, but additional sources reduced citation precision. Improvement: apply relevance thresholds and module-specific filtering.

## 7. Limitations and next steps

- Retrieval uses lexical and statistical methods rather than embeddings. It may miss tickets that describe the same problem using very different words.
- Rule-based classification and routing may need updates when new ERP workflows or ticket patterns are introduced.
- A historical solution may not work in every business situation, even when the retrieved ticket looks similar.
- Confidence scores are based on simple heuristics and have not been calibrated against a larger independent dataset.
- The CLI demonstrates role-based views but is not a complete authentication system. A real deployment would need proper login, server-side access checks, and security testing.
---