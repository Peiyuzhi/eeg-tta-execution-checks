"""Subject-disjoint outer and inner LOSO manifest construction."""

from __future__ import annotations


def build_nested_loso_manifest(
    subjects: tuple[int, ...], target_subject: int
) -> dict[str, object]:
    """Build outer LOSO and source-only inner pseudo-target folds."""
    unique_subjects = tuple(sorted(set(subjects)))
    if len(unique_subjects) != len(subjects):
        raise ValueError("subjects must be unique")
    if target_subject not in unique_subjects:
        raise ValueError("target_subject is not in subjects")
    if len(unique_subjects) < 3:
        raise ValueError("nested LOSO needs at least three subjects")

    source_subjects = tuple(subject for subject in unique_subjects if subject != target_subject)
    inner_folds = [
        {
            "pseudo_target": pseudo_target,
            "train_subjects": [
                subject for subject in source_subjects if subject != pseudo_target
            ],
        }
        for pseudo_target in source_subjects
    ]
    return {
        "dataset": "BNCI2014-001",
        "outer_target": target_subject,
        "source_subjects": list(source_subjects),
        "inner_folds": inner_folds,
        "target_label_usage": "evaluator_only",
    }

