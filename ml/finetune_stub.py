"""
Optional extension: fine-tune a text-pair model for resume↔job matching.

For the class proof-of-concept, the app uses Sentence-BERT embeddings (no training required).
If you want to include fine-tuning in your final deliverable, this file is a starting point.

Suggested directions:
  - Collect/construct (resume_text, job_text, label) pairs.
  - Use sentence-transformers with CosineSimilarityLoss or MultipleNegativesRankingLoss.
  - Evaluate with retrieval metrics or correlation vs human labels.
"""

if __name__ == "__main__":
    raise SystemExit(
        "This is a stub. For the demo, run the backend and frontend; no training step needed."
    )

