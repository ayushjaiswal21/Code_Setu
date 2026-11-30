"""Assert-based check for backend.summarizer's directionality safety net
(see training/DIRECTIONALITY_FIX_DESIGN.md) -- uses the actual flagged example
from eval/llm_judge_results.jsonl where the model said "remove" on a net-additive
diff, without needing to load the real model."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.summarizer import _net_diff_direction, ADD_VERBS, REMOVE_VERBS

VUE_TRANSITIONS_DIFF = """diff --git a/src/vue-transitions/index.js b/src/vue-transitions/index.js
--- a/src/vue-transitions/index.js
+++ b/src/vue-transitions/index.js
@@ -19,16 +19,18 @@ export default {
-    if (!transitions[context.props.name]) {
+    const config = transitions[context.props.name]
+    if (!config) {
+        css: false,
-      on: transitions[context.props.name]
+      on: config
"""

net = _net_diff_direction(VUE_TRANSITIONS_DIFF)
assert net > 0, f"expected net-additive diff, got net={net}"

bad_summary = "fix(vue-transitions): remove css property from props (#<I>)"
assert REMOVE_VERBS.search(bad_summary) and not ADD_VERBS.search(bad_summary), (
    "expected the known-backward summary to match REMOVE_VERBS only"
)

good_summary = "add css: false to transition props"
assert ADD_VERBS.search(good_summary), "expected a correct summary to match ADD_VERBS"

print("directionality checks passed")
