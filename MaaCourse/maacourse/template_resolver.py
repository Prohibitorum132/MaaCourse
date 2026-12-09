"""Rule resolution shared by TemplateLab and runtime discovery (v1 + v2 blueprints).

Anchors reference an earlier rule/element, so a resource cannot introduce cycles.
Offsets use fractions of the screenshot size, relative to each detected anchor's origin.
Missing anchors yield no candidates; they never fall back to absolute clicks.
"""

from .rule_engine import RuleEngine


def resolve_rules(recognizer, frame, lines, layout, *, snapshot=None, package=None):
    hits = RuleEngine.evaluate_blueprint(
        layout,
        frame,
        lines=lines,
        snapshot=snapshot,
        recognizer=recognizer,
        package=package,
    )
    yield from RuleEngine.to_preview_elements(hits)
