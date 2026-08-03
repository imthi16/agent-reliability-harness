"""Instruction wordings. Index 0 is the canonical instruction; indices 1-3 are
meaning-preserving paraphrases (same parameters, reworded — used for R_prompt).

Paraphrases are rendered once by `arh.tasks.perturb.build_paraphrases` and
frozen in paraphrases.json; they are never regenerated at eval time.
"""

from __future__ import annotations

N_WORDINGS = 4  # 1 canonical + 3 paraphrases

PREAMBLES: dict[str, list[str]] = {
    "pipeline": [
        "You are operating an in-memory data-pipeline workspace. Complete every numbered goal below, in order, using only the provided tools. Use the exact table names given.",
        "You have a set of data-pipeline tools over an in-memory workspace. Work through all the numbered goals one by one, in the order given, and use precisely the table names specified.",
        "Using only the available data-pipeline tools, carry out each numbered goal below in sequence. Table names must match the instructions exactly.",
        "The tools below operate on an in-memory table workspace. Finish all numbered goals in the given order; every table must be created under exactly the name stated.",
    ],
    "files": [
        "You are operating a simulated filesystem. Complete every numbered goal below, in order, using only the provided tools. Follow paths and file contents exactly as specified.",
        "You have tools over a simulated filesystem. Work through all numbered goals in the order given; paths and file contents must match the instructions exactly.",
        "Using only the filesystem tools available, carry out each numbered goal below in sequence, reproducing the specified paths and contents precisely.",
        "The tools below act on a simulated filesystem. Finish the numbered goals in order, using exactly the paths and content formats stated.",
    ],
    "orders": [
        "You are operating a mock order-management (CRM) system. Complete every numbered goal below, in order, using only the provided tools.",
        "You have tools for a mock CRM / order system. Work through all the numbered goals one by one, in the order given.",
        "Using only the order-management tools available, carry out each numbered goal below in sequence.",
        "The tools below drive a mock order/CRM backend. Finish all numbered goals in the stated order.",
    ],
}

SEGMENTS: dict[str, list[str]] = {
    # pipeline opener: load -> filter amount -> filter region -> aggregate -> sort
    "P1": [
        "Goal {k}: Load dataset '{src}' into a table named '{a}'. Filter '{a}' keeping rows with amount >= {amt} into '{b}'. Filter '{b}' keeping rows with region equal to '{region}' into '{c}'. Aggregate '{c}' grouped by 'category' with sum of 'amount' into '{d}'. Sort '{d}' by column 'sum_amount' in descending order into '{rep}'.",
        "Goal {k}: Bring dataset '{src}' into the workspace as '{a}'. Keep only rows of '{a}' whose amount is at least {amt}, storing the result as '{b}'. From '{b}', keep the rows whose region is '{region}', saved as '{c}'. Group '{c}' by 'category' and sum 'amount', writing the table '{d}'. Finally sort '{d}' on 'sum_amount' from largest to smallest and save it as '{rep}'.",
        "Goal {k}: First load '{src}' as table '{a}'. Next, filter '{a}' to rows where amount >= {amt} (call it '{b}'), then filter '{b}' to rows where region equals '{region}' (call it '{c}'). Aggregate '{c}' by 'category', summing 'amount', into '{d}', and sort '{d}' descending by 'sum_amount' into '{rep}'.",
        "Goal {k}: Import the '{src}' dataset under the name '{a}'. Reduce '{a}' to rows with an amount of {amt} or more, naming it '{b}'; reduce '{b}' to rows whose region equals '{region}', naming it '{c}'. Produce '{d}' by grouping '{c}' on 'category' with a sum over 'amount', then order '{d}' by 'sum_amount' (highest first) and store it as '{rep}'.",
    ],
    # pipeline chained: load -> filter units -> aggregate -> join with previous report -> sort
    "P2": [
        "Goal {k}: Load dataset '{src}' into '{a}'. Filter '{a}' keeping rows with units >= {units} into '{b}'. Aggregate '{b}' grouped by 'category' with sum of 'units' into '{c}'. Join table '{prev}' with '{c}' on 'category' into '{d}'. Sort '{d}' by column 'category' in ascending order into '{rep}'.",
        "Goal {k}: Bring dataset '{src}' in as '{a}'. Keep only the rows of '{a}' with at least {units} units, saved as '{b}'. Group '{b}' by 'category' summing 'units' into '{c}'. Combine '{prev}' with '{c}' by joining on 'category', storing '{d}'. Sort '{d}' in ascending order of 'category' into '{rep}'.",
        "Goal {k}: First load '{src}' as '{a}', then filter it to rows where units >= {units} (call it '{b}'). Aggregate '{b}' by 'category', summing 'units', into '{c}'. Next join '{prev}' and '{c}' on the 'category' column into '{d}', and sort '{d}' ascending by 'category' into '{rep}'.",
        "Goal {k}: Import '{src}' under the name '{a}'. Reduce '{a}' to rows having {units} or more units, naming it '{b}'. Build '{c}' by grouping '{b}' on 'category' with a sum over 'units'. Merge '{prev}' with '{c}' on 'category' to create '{d}', then order '{d}' by 'category' (A to Z) and store it as '{rep}'.",
    ],
    # files opener: mkdir -> grep -> write header -> append matches -> append total
    "F1": [
        "Goal {k}: Create directory '/out{k}'. Search file '{src}' for lines containing '{key}'. Write a new file '{rep}' whose content is exactly 'REPORT {k}'. Append the matched lines to '{rep}' as new lines, as one block in their original order. Then append one final line of exactly the form 'total=N', where N is the number of matched lines.",
        "Goal {k}: Make the directory '/out{k}'. Find every line of '{src}' that contains '{key}'. Create '{rep}' with the exact content 'REPORT {k}', then add the matched lines beneath it as one block of new lines, keeping their original order, and finish by adding a last line 'total=N' where N counts the matched lines.",
        "Goal {k}: First create '/out{k}'. Then search '{src}' for lines containing '{key}'. Write '{rep}' so its content is exactly 'REPORT {k}'; append the matching lines as new lines, one block, original order preserved; finally append a line of the form 'total=N' (N = how many lines matched).",
        "Goal {k}: Add a directory at '/out{k}'. Locate the lines of '{src}' containing '{key}'. Start the file '{rep}' with exactly 'REPORT {k}' as its content, append the located lines below as a single block in the order found, and close with one line 'total=N', N being the count of located lines.",
    ],
    # files chained: mkdir -> copy previous report -> grep -> append matches -> append total
    "F2": [
        "Goal {k}: Create directory '/out{k}'. Copy '{prev_rep}' to '{rep}'. Search file '{src}' for lines containing '{key}'. Append the matched lines to '{rep}' as new lines, as one block in their original order. Then append one final line of exactly the form 'total=N', where N is the number of lines matched in this goal.",
        "Goal {k}: Make the directory '/out{k}' and copy '{prev_rep}' over to '{rep}'. Find every line of '{src}' containing '{key}', add those lines to the end of '{rep}' as one block of new lines in their original order, and finish with a last line 'total=N' where N counts this goal's matched lines.",
        "Goal {k}: First create '/out{k}', then copy '{prev_rep}' to '{rep}'. Search '{src}' for lines containing '{key}'; append the matching lines to '{rep}' as new lines, one block, original order preserved; finally append a line 'total=N' (N = how many lines matched in this goal).",
        "Goal {k}: Add a directory at '/out{k}' and duplicate '{prev_rep}' as '{rep}'. Locate the lines of '{src}' containing '{key}', append them below the existing content as a single block in the order found, and close with one line 'total=N', N being this goal's match count.",
    ],
    # orders opener: find customer -> create order -> add item -> add item -> submit
    "O1": [
        "Goal {k}: Look up the customer with email '{email}'. Create a new order for that customer. Add {q1} units of '{sku1}' to the order, then add {q2} units of '{sku2}'. Submit the order.",
        "Goal {k}: Find the customer whose email is '{email}' and open a new order for them. Put {q1} x '{sku1}' and then {q2} x '{sku2}' on the order, and submit it.",
        "Goal {k}: First look up '{email}'. Then create an order for that customer, add {q1} of '{sku1}' followed by {q2} of '{sku2}', and submit the order.",
        "Goal {k}: Retrieve the customer record for '{email}', start a fresh order for that customer, add the items {q1} x '{sku1}' and {q2} x '{sku2}' (in that order), then submit the order.",
    ],
    # orders chained: get archived order -> create order -> add first-line-item sku -> discount -> submit
    "O2": [
        "Goal {k}: Retrieve archived order '{arch}'. Create a new order for the customer who placed '{arch}'. Add the sku of the first line-item of '{arch}' with quantity {q}. Apply a {disc} percent discount. Submit the order.",
        "Goal {k}: Fetch the archived order '{arch}' and open a new order for the same customer who placed it. Add {q} units of whatever sku appears as the first line-item on '{arch}', give the order a {disc}% discount, and submit it.",
        "Goal {k}: First retrieve '{arch}'. Then create an order for the customer who placed it, add quantity {q} of the first line-item's sku from '{arch}', apply a discount of {disc} percent, and submit the order.",
        "Goal {k}: Pull up archived order '{arch}'; for the customer behind that order, start a new order, add the first sku listed on '{arch}' at quantity {q}, discount it by {disc}%, and submit the order.",
    ],
}

Recipe = list[tuple[str, dict]]  # [(segment_template_key, params), ...]

# ---------------------------------------------------------------------------
# Goal-only spec regime (the `goal` arm)
#
# All four wordings above are *recipes*: they name every tool call, every
# intermediate table and every parameter, so each step is a near-deterministic
# transcription of one clause and per-step success is ~1.0 by construction.
# That is why the enumerated baseline shows no horizon decay at all (p_hat=1.0,
# s(B)=1.000 from B=5 to B=40) — there is no per-step uncertainty to compound.
#
# These renderings state the *end state* of each goal and omit the
# decomposition: the agent must choose the tool sequence and invent and track
# its own intermediate names. Every detail the checker pins (exact file
# contents, line-item order, sort direction, the target report name) is
# retained, so the task remains satisfiable and the ground truth is untouched.
# Only the guidance is removed. One rendering, not four — this is a spec
# regime, not a paraphrase, so it stays out of paraphrases.json and out of
# N_WORDINGS.
# ---------------------------------------------------------------------------

GOAL_PREAMBLES: dict[str, str] = {
    "pipeline": "You are operating an in-memory data-pipeline workspace. Achieve every numbered goal below, in order, using only the provided tools. Each goal states the table you must end up with; how you get there is up to you. Name that final table exactly as given (you may name any intermediate tables whatever you like).",
    "files": "You are operating a simulated filesystem. Achieve every numbered goal below, in order, using only the provided tools. Each goal states the file you must end up with and its exact required content; how you get there is up to you.",
    "orders": "You are operating a mock order-management (CRM) system. Achieve every numbered goal below, in order, using only the provided tools. Each goal states the end state you must bring about; how you get there is up to you.",
}

GOAL_SEGMENTS: dict[str, str] = {
    "P1": "Goal {k}: End up with a table named '{rep}' holding, for dataset '{src}', the per-'category' totals of the 'amount' column over only those rows whose amount is at least {amt} and whose region is '{region}', ordered by that total from largest to smallest.",
    "P2": "Goal {k}: End up with a table named '{rep}' that joins '{prev}' on 'category' against the per-'category' totals of the 'units' column over those rows of dataset '{src}' having at least {units} units, ordered by 'category' from A to Z.",
    "F1": "Goal {k}: End up with a directory '/out{k}' containing a file '{rep}' whose content is exactly: the line 'REPORT {k}', then every line of '{src}' that contains '{key}' in their original order, then one final line of exactly the form 'total=N' where N is how many lines matched.",
    "F2": "Goal {k}: End up with a directory '/out{k}' containing a file '{rep}' whose content is exactly: the whole content of '{prev_rep}', then every line of '{src}' that contains '{key}' in their original order, then one final line of exactly the form 'total=N' where N is how many lines matched in this goal.",
    "O1": "Goal {k}: End up with one new submitted order for the customer whose email is '{email}', carrying {q1} units of '{sku1}' and then {q2} units of '{sku2}', in that order.",
    "O2": "Goal {k}: End up with one new submitted order for the customer who placed archived order '{arch}', carrying {q} units of the sku on that archived order's first line-item, with a {disc} percent discount applied.",
}


def render_goal_instruction(domain: str, recipe: Recipe) -> str:
    """Render the goal-only instruction for a recipe (the `goal` arm).

    Same recipe, same ground truth as `render_instruction`; the step-by-step
    decomposition and the intermediate names are withheld.
    """
    lines = [GOAL_PREAMBLES[domain], ""]
    lines += [GOAL_SEGMENTS[key].format(**params) for key, params in recipe]
    return "\n".join(lines)


def render_instruction(domain: str, recipe: Recipe, wording: int) -> str:
    """Render the full instruction (wording 0) or a paraphrase (1-3)."""
    if not 0 <= wording < N_WORDINGS:
        raise ValueError(f"wording must be 0..{N_WORDINGS - 1}")
    lines = [PREAMBLES[domain][wording], ""]
    lines += [SEGMENTS[key][wording].format(**params) for key, params in recipe]
    return "\n".join(lines)
