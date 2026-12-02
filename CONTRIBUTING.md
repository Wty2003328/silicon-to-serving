# Contributing to the notebook

Readers should be able to follow a technique from the baseline problem to a prediction they can check. Write the detailed explanation in the chapter closest to the mechanism. In surveys, indexes, and interview answers, give enough context to orient the reader and link to the detailed explanation.

## Write a walkthrough

1. **Establish the baseline.** Name the workload, resource, or invariant that drives the design. Explain what the existing approach does and where it spends time, memory, or bandwidth.
2. **Trace the method.** Identify inputs, state, decisions, and outputs. Walk one request, tensor, instruction, or training update through the steps. Include dimensions, units, and the relevant implementation version where they affect the result.
3. **Work an example.** Give readers concrete inputs and an answer they can recompute. When it helps, ask them to change one input and predict the result. For code, state the prerequisites and run the example. For a deployment choice, state the conditions under which the choice reverses.
4. **Ground the claims.** Cite the primary paper section, vendor specification, or versioned code next to the claim. Attribute benchmark figures and name the baseline, workload, hardware, precision, metric, and comparison constraint. Label toy inputs and derived estimates. State which architecture details the public evidence establishes.

The [serving walkthroughs](Index.md#learn-serving-by-walking-through-the-methods) show several ways to use this structure. For a hardware example, distinguish exposed resources from modeled physical resources and sustained bandwidth from interface peak. For software, use a tagged release or commit for implementation behavior. For a paper, follow its algorithm and check whether the shipping implementation makes different choices.

## Review a change

- Recompute the examples and follow their links as a reader would. Check edge cases that change the conclusion, such as a partially filled tile, an exhausted cache budget, or a slower handoff.
- Search across the whole vault for the same term, metric, and number. Update drill-downs, comparison tables, diagrams, and interview answers that repeat a corrected claim.
- Make index entries point readers to the walkthrough. Date the specific review and scope any currency claim to the material you checked.
- Run `python scripts/check_notebook_links.py` from the repo root. This checks local Markdown destinations and heading anchors. Source fidelity, benchmark attribution, and teaching depth are part of the content review.
